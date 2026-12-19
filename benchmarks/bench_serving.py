"""Online serving benchmark against any OpenAI-compatible server (mini-vLLM, vLLM, the HF baseline).

Requests arrive as a Poisson process at --request-rate (req/s; "inf" = all at once) and
stream their tokens back over SSE. We record per request:
  TTFT  time to first token (queueing + prefill)
  TPOT  time per output token after the first ((e2e - ttft) / (n - 1))
  ITL   gaps between consecutive streamed chunks
and the aggregate output-token throughput.

    python benchmarks/bench_serving.py --base-url http://127.0.0.1:8000/v1 --model qwen \
        --label minivllm --request-rates 0.5 1 2 inf
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import sys
import time

import httpx

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from benchmarks.common import make_workload, percentile, save_result  # noqa: E402


async def one_request(client: httpx.AsyncClient, url: str, model: str, req, timeout: float) -> dict:
    body = {"model": model, "prompt": req.prompt_ids, "max_tokens": req.output_len, "temperature": 0.0,
            "stream": True, "ignore_eos": True, "stream_options": {"include_usage": True}}
    t0 = time.perf_counter()
    ttft = None
    chunk_times = []
    n_tokens = None
    err = None
    try:
        async with client.stream("POST", url, json=body, timeout=timeout) as resp:
            if resp.status_code != 200:
                err = f"HTTP {resp.status_code}: {(await resp.aread())[:200]!r}"
            else:
                async for line in resp.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    data = line[6:]
                    if data == "[DONE]":
                        break
                    obj = json.loads(data)
                    if obj.get("usage"):
                        n_tokens = obj["usage"]["completion_tokens"]
                    ch = obj.get("choices") or []
                    if ch and ch[0].get("text"):
                        now = time.perf_counter()
                        if ttft is None:
                            ttft = now - t0
                        chunk_times.append(now)
    except Exception as e:  # pragma: no cover - network errors are reported, not raised
        err = repr(e)
    e2e = time.perf_counter() - t0
    n = n_tokens if n_tokens is not None else len(chunk_times)
    itl = [b - a for a, b in zip(chunk_times, chunk_times[1:])]
    return {"ttft": ttft, "e2e": e2e, "n_out": n, "itl": itl, "error": err,
            "tpot": (e2e - ttft) / (n - 1) if ttft is not None and n > 1 else None}


async def run_rate(base_url: str, model: str, reqs, rate: float, timeout: float, max_concurrency: int | None) -> dict:
    url = base_url.rstrip("/") + "/completions"
    rng = random.Random(1)
    limits = httpx.Limits(max_connections=max_concurrency or 1000, max_keepalive_connections=max_concurrency or 1000)
    sem = asyncio.Semaphore(max_concurrency) if max_concurrency else None
    async with httpx.AsyncClient(limits=limits, timeout=timeout) as client:
        tasks = []
        t_start = time.perf_counter()

        async def guarded(r):
            if sem is None:
                return await one_request(client, url, model, r, timeout)
            async with sem:
                return await one_request(client, url, model, r, timeout)

        for r in reqs:
            tasks.append(asyncio.create_task(guarded(r)))
            if rate != float("inf"):
                await asyncio.sleep(rng.expovariate(rate))
        results = await asyncio.gather(*tasks)
        dur = time.perf_counter() - t_start
    ok = [x for x in results if x["error"] is None and x["ttft"] is not None]
    ttft = [x["ttft"] for x in ok]
    tpot = [x["tpot"] for x in ok if x["tpot"] is not None]
    itl = [v for x in ok for v in x["itl"]]
    e2e = [x["e2e"] for x in ok]
    out_tokens = sum(x["n_out"] for x in ok)
    summary = {
        "request_rate": rate if rate != float("inf") else "inf",
        "num_requests": len(reqs), "completed": len(ok), "errors": [x["error"] for x in results if x["error"]][:3],
        "duration_s": dur, "output_tok_s": out_tokens / dur, "request_s": len(ok) / dur,
        "ttft_mean": sum(ttft) / max(1, len(ttft)), "ttft_p50": percentile(ttft, 50), "ttft_p90": percentile(ttft, 90),
        "ttft_p99": percentile(ttft, 99),
        "tpot_mean": sum(tpot) / max(1, len(tpot)), "tpot_p50": percentile(tpot, 50), "tpot_p99": percentile(tpot, 99),
        "itl_p50": percentile(itl, 50), "itl_p99": percentile(itl, 99),
        "e2e_p50": percentile(e2e, 50), "e2e_p99": percentile(e2e, 99),
    }
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True, help="model name the server expects")
    ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--label", required=True)
    ap.add_argument("--num-requests", type=int, default=64)
    ap.add_argument("--input-len", type=int, nargs=2, default=[64, 512])
    ap.add_argument("--output-len", type=int, nargs=2, default=[16, 256])
    ap.add_argument("--request-rates", nargs="+", default=["1", "2", "4", "inf"])
    ap.add_argument("--max-concurrency", type=int, default=None)
    ap.add_argument("--timeout", type=float, default=3600)
    ap.add_argument("--max-duration", type=float, default=None,
                    help="per rate, cap the requests so the run lasts ~this many seconds at the arrival rate")
    args = ap.parse_args()
    from minivllm.config import resolve_model_path
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(resolve_model_path(args.tokenizer))
    reqs = make_workload(tok, args.num_requests, tuple(args.input_len), tuple(args.output_len), seed=0)
    rows = []
    for r in args.request_rates:
        rate = float(r)
        sub = reqs
        if args.max_duration and rate != float("inf"):
            sub = reqs[: max(8, min(len(reqs), int(rate * args.max_duration)))]
        s = asyncio.run(run_rate(args.base_url, args.model, sub, rate, args.timeout, args.max_concurrency))
        print(f"{args.label:10s} rate={r:>5s} n={s['completed']:3d}  {s['output_tok_s']:8.1f} tok/s  "
              f"TTFT p50 {s['ttft_p50']:.3f}s p99 {s['ttft_p99']:.3f}s  TPOT p50 {s['tpot_p50'] * 1000:.1f}ms", flush=True)
        rows.append(s)
    save_result(f"serving_{args.label}", {"label": args.label, "model": args.model, "input_len": args.input_len,
                                          "output_len": args.output_len, "rows": rows})


if __name__ == "__main__":
    main()
