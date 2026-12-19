"""Runs `LLMEngine.step()` in a background thread and fans outputs out to asyncio streams.

Request handlers (asyncio) hand prompts to the engine thread through a locked inbox;
the engine thread pushes each `RequestOutput` back with `loop.call_soon_threadsafe`.
PyTorch releases the GIL inside kernels, so HTTP handling and the model overlap.

Give it an `EngineConfig` rather than a built engine where possible: the engine is then
built on the engine thread, so every PyTorch op runs on that one thread. On CPU this
matters. Each thread that runs PyTorch ops gets its own OpenMP thread team, and once
there are more OpenMP threads than cores, GNU OpenMP stops spin-waiting between
parallel regions. That made each decode step about 30% slower in our measurements.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
import uuid
from collections.abc import AsyncIterator, Callable

from minivllm.config import EngineConfig
from minivllm.engine import LLMEngine
from minivllm.sampling_params import SamplingParams
from minivllm.sequence import RequestOutput

log = logging.getLogger("minivllm")


class EngineDeadError(RuntimeError):
    pass


class AsyncLLMEngine:
    def __init__(self, engine: LLMEngine | EngineConfig, on_ready: Callable[[LLMEngine], None] | None = None):
        """`engine`: a built engine, or a config to build it on the engine thread. `on_ready(engine)`
        runs on the engine thread before serving starts (e.g. to load LoRA adapters)."""
        self.engine: LLMEngine | None = engine if isinstance(engine, LLMEngine) else None
        self._lock = threading.Lock()
        self._inbox: list[tuple[str, object, SamplingParams]] = []
        self._aborts: list[str] = []
        self._streams: dict[str, tuple[asyncio.AbstractEventLoop, asyncio.Queue]] = {}
        self._wakeup = threading.Event()
        self._stopped = False
        self.started_at = time.time()
        self._ready = threading.Event()
        self._init_error: BaseException | None = None
        self._thread = threading.Thread(target=self._run, args=(engine, on_ready), name="minivllm-engine", daemon=True)
        self._thread.start()
        self._ready.wait()
        if self._init_error is not None:
            raise self._init_error

    # ------------------------------------------------------------------ engine thread
    def _deliver(self, rid: str, item) -> None:
        entry = self._streams.get(rid)
        if entry is not None:
            loop, q = entry
            loop.call_soon_threadsafe(q.put_nowait, item)

    def _run(self, engine, on_ready) -> None:
        try:
            if self.engine is None:
                self.engine = LLMEngine(engine)
            if on_ready is not None:
                on_ready(self.engine)
        except BaseException as e:  # reported to the constructor
            self._init_error = e
            return
        finally:
            self._ready.set()
        eng = self.engine
        while not self._stopped:
            with self._lock:
                inbox, aborts = self._inbox, self._aborts
                self._inbox, self._aborts = [], []
            for rid in aborts:
                eng.abort_request(rid)
            for rid, prompt, params in inbox:
                try:
                    eng.add_request(prompt, params, rid)
                except Exception as e:  # bad request: report to that caller only
                    self._deliver(rid, e)
            if not eng.has_unfinished_requests():
                self._wakeup.wait(timeout=1.0)
                self._wakeup.clear()
                continue
            try:
                outputs = eng.step()
            except Exception as e:  # pragma: no cover - surfaced to every waiting client
                log.exception("engine step failed")
                for rid in list(self._streams):
                    self._deliver(rid, EngineDeadError(str(e)))
                    eng.abort_request(rid)
                continue
            for out in outputs:
                self._deliver(out.request_id, out)

    def shutdown(self) -> None:
        self._stopped = True
        self._wakeup.set()
        self._thread.join(timeout=5)

    # ------------------------------------------------------------------ asyncio side
    def abort(self, request_id: str) -> None:
        with self._lock:
            self._aborts.append(request_id)
        self._wakeup.set()

    async def generate(self, prompt, params: SamplingParams, request_id: str | None = None) -> AsyncIterator[RequestOutput]:
        rid = request_id or uuid.uuid4().hex
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()
        self._streams[rid] = (loop, q)
        with self._lock:
            self._inbox.append((rid, prompt, params))
        self._wakeup.set()
        finished = False
        try:
            while True:
                item = await q.get()
                if isinstance(item, Exception):
                    finished = True
                    raise item
                yield item
                if item.finished:
                    finished = True
                    return
        finally:
            self._streams.pop(rid, None)
            if not finished:  # client went away: free its KV blocks now
                self.abort(rid)

    def stats(self) -> dict:
        eng = self.engine
        bm = eng.block_manager
        s = dict(eng.stats)
        s.update(
            running=len(eng.scheduler.running),
            waiting=len(eng.scheduler.waiting),
            kv_cache_usage=bm.usage(),
            kv_blocks_total=bm.num_usable_blocks,
            kv_blocks_free=bm.num_free_blocks,
            prefix_cache_hit_rate=bm.prefix_hit_rate(),
            preemptions=eng.scheduler.num_preemptions,
            uptime_s=time.time() - self.started_at,
        )
        if s["spec_proposed"]:
            s["spec_acceptance_rate"] = s["spec_accepted"] / s["spec_proposed"]
        return s
