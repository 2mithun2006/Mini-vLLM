"""OpenAI-compatible HTTP server with Server-Sent-Events streaming.

    python -m minivllm.entrypoints.api_server --model Qwen/Qwen2.5-0.5B-Instruct --port 8000

Endpoints: POST /v1/completions, POST /v1/chat/completions, GET /v1/models,
GET /health, GET /metrics (Prometheus text format). Works with the official `openai`
Python client (`base_url="http://localhost:8000/v1"`).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import time
import uuid
from dataclasses import fields

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse

from minivllm.config import EngineConfig
from minivllm.engine import LLMEngine
from minivllm.entrypoints.async_engine import AsyncLLMEngine
from minivllm.entrypoints.protocol import ChatCompletionRequest, CompletionRequest
from minivllm.sampling_params import SamplingParams

log = logging.getLogger("minivllm")


def _error(status: int, message: str, etype: str = "invalid_request_error") -> JSONResponse:
    return JSONResponse({"error": {"message": message, "type": etype, "code": status}}, status_code=status)


def _sse(obj) -> str:
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"


def build_app(async_engine: AsyncLLMEngine, served_model_name: str) -> FastAPI:
    app = FastAPI(title="mini-vLLM", version="0.1.0")
    engine = async_engine.engine
    tok = engine.tokenizer
    lora_names: dict[str, int] = {}
    if engine.runner.lora_manager is not None:
        lora_names = engine.runner.lora_manager.names

    def resolve_model(name: str | None) -> int | None | str:
        if name is None or name == served_model_name:
            return None
        if name in lora_names:
            return lora_names[name]
        return "unknown"

    def make_params(req, max_tokens: int | None, lora_id: int | None, logprobs: int | None, seed_offset: int) -> SamplingParams:
        stop = req.stop if isinstance(req.stop, list) else ([req.stop] if req.stop else [])
        return SamplingParams(
            max_tokens=max_tokens if max_tokens is not None else 1 << 30,
            temperature=req.temperature,
            top_p=req.top_p,
            top_k=req.top_k,
            min_p=req.min_p,
            seed=None if req.seed is None else req.seed + seed_offset,
            stop=stop,
            stop_token_ids=req.stop_token_ids or [],
            ignore_eos=req.ignore_eos,
            min_tokens=req.min_tokens,
            repetition_penalty=req.repetition_penalty,
            presence_penalty=req.presence_penalty,
            frequency_penalty=req.frequency_penalty,
            logprobs=logprobs,
            skip_special_tokens=req.skip_special_tokens,
            lora_id=lora_id,
        )

    async def run_choices(prompts: list, params_for, rid: str):
        """Yield (choice_index, RequestOutput) from all choices as they arrive."""
        q: asyncio.Queue = asyncio.Queue()
        n_per = params_for.n
        tasks = []

        async def pump(idx: int, prompt, params):
            try:
                async for out in async_engine.generate(prompt, params, f"{rid}-{idx}"):
                    await q.put((idx, out))
            except Exception as e:
                await q.put((idx, e))
            finally:
                await q.put((idx, None))

        for pi, prompt in enumerate(prompts):
            for j in range(n_per):
                idx = pi * n_per + j
                tasks.append(asyncio.create_task(pump(idx, prompt, params_for(idx))))
        remaining = len(tasks)
        try:
            while remaining:
                idx, item = await q.get()
                if item is None:
                    remaining -= 1
                    continue
                if isinstance(item, Exception):
                    raise item
                yield idx, item
        finally:
            for t in tasks:
                t.cancel()

    def check_len(ids: list[int]) -> str | None:
        if len(ids) >= engine.max_model_len:
            return f"prompt has {len(ids)} tokens, but max_model_len is {engine.max_model_len}"
        return None

    def token_str(t: int) -> str:
        return tok.convert_ids_to_tokens(t) if t is not None else ""

    # ------------------------------------------------------------------ routes
    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/v1/models")
    async def models():
        data = [{"id": served_model_name, "object": "model", "created": int(async_engine.started_at), "owned_by": "minivllm"}]
        for name in lora_names:
            data.append({"id": name, "object": "model", "created": int(async_engine.started_at), "owned_by": "minivllm", "parent": served_model_name})
        return {"object": "list", "data": data}

    @app.get("/metrics")
    async def metrics():
        s = async_engine.stats()
        lines = []
        for k, v in s.items():
            if isinstance(v, (int, float)):
                lines.append(f"minivllm_{k} {v}")
        return PlainTextResponse("\n".join(lines) + "\n")

    @app.post("/v1/completions")
    async def completions(req: CompletionRequest, raw: Request):
        lora_id = resolve_model(req.model)
        if lora_id == "unknown":
            return _error(404, f"The model `{req.model}` does not exist.", "NotFoundError")
        p = req.prompt
        if isinstance(p, str):
            prompts = [tok.encode(p)]
        elif p and isinstance(p[0], int):
            prompts = [list(p)]
        elif p and isinstance(p[0], str):
            prompts = [tok.encode(x) for x in p]
        else:
            prompts = [list(x) for x in p]
        for ids in prompts:
            if err := check_len(ids):
                return _error(400, err)
        rid = f"cmpl-{uuid.uuid4().hex}"
        created = int(time.time())
        lp_k = req.logprobs

        def params_for(idx: int):
            return make_params(req, req.max_tokens, lora_id, lp_k, idx)

        params_for.n = req.n  # type: ignore[attr-defined]
        n_prompt = sum(len(x) for x in prompts)

        def lp_block(out, start: int):
            if lp_k is None or out.outputs[0].logprobs is None:
                return None
            ents = out.outputs[0].logprobs[start:]
            return {
                "tokens": [token_str(e["token_id"]) for e in ents],
                "token_logprobs": [e["logprob"] for e in ents],
                "top_logprobs": [{token_str(i): v for i, v in e.get("top", [])} for e in ents],
                "text_offset": [],
            }

        if req.stream:
            include_usage = bool(req.stream_options and req.stream_options.include_usage)

            async def stream():
                completion_tokens = 0
                sent_lp = {}
                try:
                    async for idx, out in run_choices(prompts, params_for, rid):
                        c = out.outputs[0]
                        start = sent_lp.get(idx, 0)
                        lp = lp_block(out, start)
                        sent_lp[idx] = len(c.logprobs or [])
                        text = c.delta_text
                        if req.echo and out.metrics.get("num_output_tokens") == len(c.delta_token_ids):
                            text = tok.decode(out.prompt_token_ids) + text
                        if out.finished:
                            completion_tokens += len(c.token_ids)
                        if text or out.finished or lp:
                            yield _sse({
                                "id": rid, "object": "text_completion", "created": created, "model": req.model or served_model_name,
                                "choices": [{"index": idx, "text": text, "logprobs": lp, "finish_reason": c.finish_reason if out.finished else None}],
                            })
                    if include_usage:
                        yield _sse({
                            "id": rid, "object": "text_completion", "created": created, "model": req.model or served_model_name, "choices": [],
                            "usage": {"prompt_tokens": n_prompt, "completion_tokens": completion_tokens, "total_tokens": n_prompt + completion_tokens},
                        })
                    yield "data: [DONE]\n\n"
                except Exception as e:
                    yield _sse({"error": {"message": str(e), "type": "server_error"}})

            return StreamingResponse(stream(), media_type="text/event-stream")

        finals = {}
        try:
            async for idx, out in run_choices(prompts, params_for, rid):
                if out.finished:
                    finals[idx] = out
        except ValueError as e:
            return _error(400, str(e))
        choices, completion_tokens = [], 0
        for idx in sorted(finals):
            out = finals[idx]
            c = out.outputs[0]
            completion_tokens += len(c.token_ids)
            text = (tok.decode(out.prompt_token_ids) if req.echo else "") + c.text
            choices.append({"index": idx, "text": text, "logprobs": lp_block(out, 0), "finish_reason": c.finish_reason})
        return {
            "id": rid, "object": "text_completion", "created": created, "model": req.model or served_model_name, "choices": choices,
            "usage": {"prompt_tokens": n_prompt, "completion_tokens": completion_tokens, "total_tokens": n_prompt + completion_tokens},
        }

    @app.post("/v1/chat/completions")
    async def chat(req: ChatCompletionRequest, raw: Request):
        lora_id = resolve_model(req.model)
        if lora_id == "unknown":
            return _error(404, f"The model `{req.model}` does not exist.", "NotFoundError")
        msgs = []
        for m in req.messages:
            content = m.content
            if isinstance(content, list):  # [{"type": "text", "text": ...}, ...]
                content = "".join(part.get("text", "") for part in content if part.get("type") == "text")
            msgs.append({"role": m.role, "content": content or ""})
        try:
            text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        except Exception as e:
            return _error(400, f"could not apply chat template: {e}")
        ids = tok.encode(text, add_special_tokens=False)
        if err := check_len(ids):
            return _error(400, err)
        rid = f"chatcmpl-{uuid.uuid4().hex}"
        created = int(time.time())
        max_tokens = req.max_completion_tokens or req.max_tokens
        lp_k = (req.top_logprobs or 0) if req.logprobs else None

        def params_for(idx: int):
            return make_params(req, max_tokens, lora_id, lp_k, idx)

        params_for.n = req.n  # type: ignore[attr-defined]
        model_name = req.model or served_model_name

        def lp_content(out, start: int):
            if lp_k is None or out.outputs[0].logprobs is None:
                return None
            res = []
            for e in out.outputs[0].logprobs[start:]:
                s = tok.decode([e["token_id"]])
                res.append({
                    "token": s, "logprob": e["logprob"], "bytes": list(s.encode("utf-8")),
                    "top_logprobs": [{"token": tok.decode([i]), "logprob": v, "bytes": list(tok.decode([i]).encode("utf-8"))} for i, v in e.get("top", [])],
                })
            return {"content": res}

        if req.stream:
            include_usage = bool(req.stream_options and req.stream_options.include_usage)

            async def stream():
                completion_tokens = 0
                started = set()
                sent_lp = {}
                try:
                    for i in range(req.n):
                        started.add(i)
                        yield _sse({"id": rid, "object": "chat.completion.chunk", "created": created, "model": model_name,
                                    "choices": [{"index": i, "delta": {"role": "assistant", "content": ""}, "logprobs": None, "finish_reason": None}]})
                    async for idx, out in run_choices([ids], params_for, rid):
                        c = out.outputs[0]
                        lp = lp_content(out, sent_lp.get(idx, 0))
                        sent_lp[idx] = len(c.logprobs or [])
                        if c.delta_text or lp:
                            yield _sse({"id": rid, "object": "chat.completion.chunk", "created": created, "model": model_name,
                                        "choices": [{"index": idx, "delta": {"content": c.delta_text}, "logprobs": lp, "finish_reason": None}]})
                        if out.finished:
                            completion_tokens += len(c.token_ids)
                            yield _sse({"id": rid, "object": "chat.completion.chunk", "created": created, "model": model_name,
                                        "choices": [{"index": idx, "delta": {}, "logprobs": None, "finish_reason": c.finish_reason}]})
                    if include_usage:
                        yield _sse({"id": rid, "object": "chat.completion.chunk", "created": created, "model": model_name, "choices": [],
                                    "usage": {"prompt_tokens": len(ids), "completion_tokens": completion_tokens, "total_tokens": len(ids) + completion_tokens}})
                    yield "data: [DONE]\n\n"
                except Exception as e:
                    yield _sse({"error": {"message": str(e), "type": "server_error"}})

            return StreamingResponse(stream(), media_type="text/event-stream")

        finals = {}
        try:
            async for idx, out in run_choices([ids], params_for, rid):
                if out.finished:
                    finals[idx] = out
        except ValueError as e:
            return _error(400, str(e))
        choices, completion_tokens = [], 0
        for idx in sorted(finals):
            c = finals[idx].outputs[0]
            completion_tokens += len(c.token_ids)
            choices.append({"index": idx, "message": {"role": "assistant", "content": c.text},
                            "logprobs": lp_content(finals[idx], 0), "finish_reason": c.finish_reason})
        return {
            "id": rid, "object": "chat.completion", "created": created, "model": model_name, "choices": choices,
            "usage": {"prompt_tokens": len(ids), "completion_tokens": completion_tokens, "total_tokens": len(ids) + completion_tokens},
        }

    return app


def add_engine_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", required=True)
    for f in fields(EngineConfig):
        if f.name in ("model", "extra"):
            continue
        flag = "--" + f.name.replace("_", "-")
        default = f.default
        if isinstance(default, bool):
            parser.add_argument(flag, type=lambda s: s.lower() in ("1", "true", "yes", "on"), default=default)
        elif isinstance(default, int):
            parser.add_argument(flag, type=int, default=default)
        elif isinstance(default, float):
            parser.add_argument(flag, type=float, default=default)
        elif isinstance(default, tuple):
            parser.add_argument(flag, nargs="+", default=default)
        else:
            parser.add_argument(flag, default=default)


def engine_config_from_args(args) -> EngineConfig:
    kw = {f.name: getattr(args, f.name) for f in fields(EngineConfig) if f.name not in ("extra",) and hasattr(args, f.name)}
    if "lora_target_modules" in kw:
        kw["lora_target_modules"] = tuple(kw["lora_target_modules"])
    for k in ("num_kv_blocks", "max_model_len"):
        if kw.get(k) in ("None", "", None):
            kw[k] = None
        elif kw.get(k) is not None:
            kw[k] = int(kw[k])
    for k in ("quantization", "speculative_model", "tokenizer"):
        if kw.get(k) in ("None", "none", ""):
            kw[k] = None
    return EngineConfig(**kw)


def main(argv=None):
    import uvicorn

    parser = argparse.ArgumentParser(description="mini-vLLM OpenAI-compatible server")
    add_engine_args(parser)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--served-model-name", default=None)
    parser.add_argument("--lora-modules", nargs="*", default=[], help="name=path pairs of PEFT LoRA adapters")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = engine_config_from_args(args)
    if args.lora_modules:
        cfg.enable_lora = True
        cfg.max_loras = max(cfg.max_loras, len(args.lora_modules))

    def load_loras(engine: LLMEngine) -> None:
        for spec in args.lora_modules:
            lora_name, path = spec.split("=", 1)
            engine.load_lora(lora_name, path)

    # the engine is built and run on one thread (see async_engine.py for why)
    async_engine = AsyncLLMEngine(cfg, on_ready=load_loras)
    name = args.served_model_name or os.path.basename(os.path.normpath(args.model))
    app = build_app(async_engine, name)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
