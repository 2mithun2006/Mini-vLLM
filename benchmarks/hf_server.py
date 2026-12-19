"""Baseline: an OpenAI-style /v1/completions server on plain HF `generate()`.

This is what serving looks like without an inference engine: one `generate()` call at a
time (requests queue up behind each other), a contiguous KV cache per request, tokens
streamed through a `BaseStreamer`. Only the subset of the API the benchmark uses is
implemented (token-id or text prompts, max_tokens, temperature, stream, ignore_eos).

One worker thread loads the model and runs every `generate()` call, the same threading
setup as the mini-vLLM server, so neither side pays for a second OpenMP thread pool on CPU.

    python benchmarks/hf_server.py --model Qwen/Qwen2.5-0.5B-Instruct --port 8002
"""

from __future__ import annotations

import argparse
import asyncio
import json
import queue
import threading
import time
import uuid

import torch
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.generation.streamers import BaseStreamer


class TokenStreamer(BaseStreamer):
    """Hands tokens from the generate() thread to the request's asyncio queue (no executor threads,
    so requests queued behind the lock can't starve the one that is generating)."""

    def __init__(self, loop: asyncio.AbstractEventLoop):
        self.loop = loop
        self.q: asyncio.Queue = asyncio.Queue()
        self.prompt_seen = False

    def put(self, value):
        if not self.prompt_seen:  # generate() first pushes the prompt
            self.prompt_seen = True
            return
        self.loop.call_soon_threadsafe(self.q.put_nowait, value.reshape(-1).tolist())

    def end(self):
        self.loop.call_soon_threadsafe(self.q.put_nowait, None)


def build(model_path: str, dtype: str, name: str) -> FastAPI:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dt = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[dtype]
    tok = AutoTokenizer.from_pretrained(model_path)
    jobs: queue.Queue = queue.Queue()  # served one at a time, first come first served
    ready = threading.Event()

    def worker():
        model = AutoModelForCausalLM.from_pretrained(model_path, dtype=dt).to(dev).eval()
        pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        ready.set()
        while True:
            ids, max_tokens, temperature, ignore_eos, streamer = jobs.get()
            try:
                with torch.inference_mode():
                    x = torch.tensor([ids], device=dev)
                    kw = dict(max_new_tokens=max_tokens, streamer=streamer, pad_token_id=pad, repetition_penalty=1.0,
                              top_k=None)
                    if ignore_eos:
                        kw["min_new_tokens"] = max_tokens
                    if temperature > 0:
                        kw.update(do_sample=True, temperature=temperature, top_p=1.0)
                    else:
                        kw.update(do_sample=False, temperature=None, top_p=None)
                    model.generate(x, attention_mask=torch.ones_like(x), **kw)
            except Exception:  # pragma: no cover - keep serving the next request
                streamer.end()

    threading.Thread(target=worker, name="hf-generate", daemon=True).start()
    ready.wait()
    app = FastAPI()

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": name, "object": "model"}]}

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.post("/v1/completions")
    async def completions(raw: Request):
        body = await raw.json()
        p = body["prompt"]
        ids = tok.encode(p) if isinstance(p, str) else list(p)
        max_tokens = int(body.get("max_tokens", 16))
        loop = asyncio.get_running_loop()
        streamer = TokenStreamer(loop)
        jobs.put((ids, max_tokens, float(body.get("temperature", 1.0)), bool(body.get("ignore_eos", False)), streamer))
        rid = f"cmpl-{uuid.uuid4().hex}"

        async def tokens():
            out: list[int] = []
            sent = ""
            while True:
                item = await streamer.q.get()
                if item is None:
                    return
                out.extend(item)
                text = tok.decode(out, skip_special_tokens=True)
                if text.endswith("\ufffd"):
                    continue
                delta, sent = text[len(sent):], text
                yield delta, len(out)

        if body.get("stream"):
            async def sse():
                n = 0
                async for delta, n in tokens():
                    yield f"data: {json.dumps({'id': rid, 'object': 'text_completion', 'model': name, 'choices': [{'index': 0, 'text': delta, 'finish_reason': None}]})}\n\n"
                yield f"data: {json.dumps({'id': rid, 'object': 'text_completion', 'model': name, 'choices': [{'index': 0, 'text': '', 'finish_reason': 'length'}]})}\n\n"
                yield f"data: {json.dumps({'id': rid, 'object': 'text_completion', 'model': name, 'choices': [], 'usage': {'prompt_tokens': len(ids), 'completion_tokens': n, 'total_tokens': len(ids) + n}})}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(sse(), media_type="text/event-stream")
        text, n = "", 0
        async for delta, n in tokens():
            text += delta
        return {"id": rid, "object": "text_completion", "created": int(time.time()), "model": name,
                "choices": [{"index": 0, "text": text, "finish_reason": "length"}],
                "usage": {"prompt_tokens": len(ids), "completion_tokens": n, "total_tokens": len(ids) + n}}

    return app


def main():
    import uvicorn

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--port", type=int, default=8002)
    ap.add_argument("--served-model-name", default="hf")
    args = ap.parse_args()
    from minivllm.config import resolve_model_path

    uvicorn.run(build(resolve_model_path(args.model), args.dtype, args.served_model_name), host="127.0.0.1", port=args.port,
                log_level="warning")


if __name__ == "__main__":
    main()
