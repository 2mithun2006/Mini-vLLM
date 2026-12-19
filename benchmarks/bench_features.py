"""Feature benchmarks: prefix caching, speculative decoding, quantization (memory, speed, quality).

    python benchmarks/bench_features.py prefix
    python benchmarks/bench_features.py spec --target Qwen/Qwen2.5-1.5B-Instruct --draft Qwen/Qwen2.5-0.5B-Instruct
    python benchmarks/bench_features.py quant
"""

from __future__ import annotations

import argparse
import gc
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from benchmarks.common import make_workload, save_result, sync  # noqa: E402
from minivllm import EngineConfig, LLMEngine, SamplingParams  # noqa: E402
from minivllm.config import resolve_model_path  # noqa: E402

CHAT_PROMPTS = [
    "Explain how virtual memory works in an operating system.",
    "Write a Python function that checks whether a string is a palindrome, with a docstring.",
    "What are the main causes of the French Revolution? Answer in a short paragraph.",
    "Give me a recipe for a simple tomato pasta.",
    "Summarize the plot of Romeo and Juliet in five sentences.",
    "Write a SQL query that returns the top 5 customers by total order value.",
    "Explain the difference between TCP and UDP.",
    "Describe how a transformer language model generates text, step by step.",
]


def _engine(model, **kw):
    base = dict(model=model, dtype=os.environ.get("BENCH_DTYPE", "bfloat16"))
    if not torch.cuda.is_available():
        base["kv_cache_memory_gb"] = 2.0
    base.update(kw)
    return LLMEngine(EngineConfig(**base))


def _run_one(eng, prompt_ids, max_tokens):
    """Submit one request, run it to completion, return (ttft, e2e, output tokens)."""
    sync()
    t0 = time.perf_counter()
    eng.add_request(prompt_ids, SamplingParams(max_tokens=max_tokens, temperature=0, ignore_eos=True))
    ttft = None
    n = 0
    while eng.has_unfinished_requests():
        for out in eng.step():
            if ttft is None:
                ttft = time.perf_counter() - t0
            if out.finished:
                n = len(out.outputs[0].token_ids)
    sync()
    return ttft, time.perf_counter() - t0, n


# ----------------------------------------------------------------------------- prefix caching
def bench_prefix(args):
    from transformers import AutoTokenizer

    model = resolve_model_path(args.model)
    tok = AutoTokenizer.from_pretrained(model)
    rows = []
    for prefix_len in args.prefix_lens:
        reqs = make_workload(tok, args.num_requests, (32, 32), (8, 8), seed=1, shared_prefix_len=prefix_len)
        for caching in (False, True):
            eng = _engine(model, enable_prefix_caching=caching)
            _run_one(eng, reqs[0].prompt_ids[:8], 2)  # warm-up
            ttfts = []
            for r in reqs:
                ttft, _, _ = _run_one(eng, r.prompt_ids, r.output_len)
                ttfts.append(ttft)
            # the first request always misses; report the steady state too
            rows.append({"prefix_len": prefix_len, "prefix_caching": caching, "ttft_mean": sum(ttfts) / len(ttfts),
                         "ttft_after_first": sum(ttfts[1:]) / max(1, len(ttfts) - 1),
                         "hit_rate": eng.block_manager.prefix_hit_rate()})
            print(f"prefix={prefix_len:5d} caching={caching!s:5s} TTFT(after first) {rows[-1]['ttft_after_first'] * 1000:8.1f} ms "
                  f"hit rate {rows[-1]['hit_rate']:.2f}", flush=True)
            del eng
            gc.collect()
    save_result("feature_prefix_caching", {"model": os.path.basename(model), "rows": rows})


# ----------------------------------------------------------------------------- speculative decoding
def bench_spec(args):
    from transformers import AutoTokenizer

    target, draft = resolve_model_path(args.target), resolve_model_path(args.draft)
    tok = AutoTokenizer.from_pretrained(target)
    prompts = [tok.encode(tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, tokenize=False),
                          add_special_tokens=False) for p in CHAT_PROMPTS[: args.num_prompts]]
    rows = []
    configs = [("target only", None, 0)] + [(f"draft k={k}", draft, k) for k in args.ks]
    for label, d, k in configs:
        eng = _engine(target, speculative_model=d, num_speculative_tokens=max(k, 1), max_num_seqs=args.batch_size)
        _run_one(eng, prompts[0][:8], 4)
        eng.stats["spec_proposed"] = eng.stats["spec_accepted"] = 0
        sync()
        t0 = time.perf_counter()
        for p in prompts:  # batch size B: submit B at a time
            eng.add_request(p, SamplingParams(max_tokens=args.max_tokens, temperature=0))
        n = 0
        while eng.has_unfinished_requests():
            for out in eng.step():
                if out.finished:
                    n += len(out.outputs[0].token_ids)
        sync()
        el = time.perf_counter() - t0
        st = eng.stats
        acc = st["spec_accepted"] / st["spec_proposed"] if st["spec_proposed"] else None
        rows.append({"label": label, "k": k, "tok_s": n / el, "tokens": n, "elapsed_s": el, "acceptance": acc,
                     "tokens_per_target_pass": (1 + acc * k) if acc is not None else 1.0})
        print(f"{label:12s} {n / el:7.1f} tok/s  acceptance {acc if acc is None else round(acc, 3)}", flush=True)
        del eng
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    save_result("feature_spec_decode", {"target": os.path.basename(target), "draft": os.path.basename(draft),
                                        "batch_size": args.batch_size, "max_tokens": args.max_tokens, "rows": rows})


# ----------------------------------------------------------------------------- quantization
def wikitext_ids(tok, max_tokens: int) -> list[int]:
    from huggingface_hub import hf_hub_download

    import pyarrow.parquet as pq

    f = hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet", repo_type="dataset")
    text = "".join(pq.read_table(f).column("text").to_pylist())
    return tok(text).input_ids[:max_tokens]


@torch.inference_mode()
def perplexity(eng, ids: list[int], window: int) -> float:
    from minivllm.model_runner import Segment

    runner = eng.runner
    nll, count = 0.0, 0
    blocks = list(range(1, window // eng.cfg.block_size + 2))
    for s in range(0, len(ids) - 1, window):
        chunk = ids[s : s + window + 1]
        if len(chunk) < 2:
            break
        logits = runner.execute([Segment(chunk[:-1], 0, blocks, num_logits=len(chunk) - 1)], use_graph=False)
        lp = torch.log_softmax(logits.float(), -1)
        tgt = torch.tensor(chunk[1:], device=lp.device)
        nll += -lp.gather(1, tgt[:, None]).sum().item()
        count += len(tgt)
    return math.exp(nll / count)


def bench_quant(args):
    from transformers import AutoTokenizer

    model = resolve_model_path(args.model)
    tok = AutoTokenizer.from_pretrained(model)
    ids = wikitext_ids(tok, args.eval_tokens)
    reqs = make_workload(tok, 16, (128, 128), (64, 64), seed=2)
    rows = []
    for q, gs in [(None, 0), ("int8", 0), ("int4", 128), ("int4", 64)]:
        kw = {"quantization": q}
        if gs:
            kw["quant_group_size"] = gs
        eng = _engine(model, max_num_seqs=16, **kw)
        ppl = perplexity(eng, ids, args.window)
        speeds = {}
        for B in (1, 16):
            _run_one(eng, reqs[0].prompt_ids[:8], 2)
            sync()
            t0 = time.perf_counter()
            for r in reqs[:B]:
                eng.add_request(r.prompt_ids, SamplingParams(max_tokens=r.output_len, temperature=0, ignore_eos=True))
            n = 0
            while eng.has_unfinished_requests():
                for out in eng.step():
                    if out.finished:
                        n += len(out.outputs[0].token_ids)
            sync()
            speeds[B] = n / (time.perf_counter() - t0)
        label = "bf16" if q is None else (q if q == "int8" else f"int4 g{gs}")
        if q is None and eng.dtype != torch.bfloat16:
            label = str(eng.dtype).split(".")[-1]
        rows.append({"label": label, "weights_bytes": eng.runner.weight_bytes(), "ppl": ppl, "tok_s_b1": speeds[1],
                     "tok_s_b16": speeds[16]})
        print(f"{label:9s} weights {rows[-1]['weights_bytes'] / 2**20:7.1f} MiB  wikitext ppl {ppl:7.3f}  "
              f"{speeds[1]:6.1f} tok/s @1  {speeds[16]:7.1f} tok/s @16", flush=True)
        del eng
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    save_result("feature_quantization", {"model": os.path.basename(model), "eval_tokens": len(ids), "window": args.window,
                                         "rows": rows})


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prefix")
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--prefix-lens", type=int, nargs="+", default=[256, 1024, 2048])
    p.add_argument("--num-requests", type=int, default=6)
    s = sub.add_parser("spec")
    s.add_argument("--target", default="Qwen/Qwen2.5-1.5B-Instruct")
    s.add_argument("--draft", default="Qwen/Qwen2.5-0.5B-Instruct")
    s.add_argument("--ks", type=int, nargs="+", default=[2, 4, 6])
    s.add_argument("--num-prompts", type=int, default=4)
    s.add_argument("--max-tokens", type=int, default=128)
    s.add_argument("--batch-size", type=int, default=1)
    q = sub.add_parser("quant")
    q.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    q.add_argument("--eval-tokens", type=int, default=16384)
    q.add_argument("--window", type=int, default=512)
    args = ap.parse_args()
    {"prefix": bench_prefix, "spec": bench_spec, "quant": bench_quant}[args.cmd](args)


if __name__ == "__main__":
    main()
