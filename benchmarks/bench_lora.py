"""Multi-LoRA serving: throughput when every request in a batch may use a different adapter.

Creates N synthetic PEFT adapters (random weights, the usual q_proj/v_proj targets) and
compares: all requests on the base model vs. requests spread round-robin over N adapters.

    python benchmarks/bench_lora.py --num-adapters 50 --targets q_proj v_proj
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
import tempfile
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from benchmarks.common import make_workload, save_result, sync  # noqa: E402


def make_adapters(base: str, out_dir: str, n: int, r: int, targets: list[str]) -> list[str]:
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float32)
    pm = get_peft_model(model, LoraConfig(r=r, lora_alpha=2 * r, target_modules=targets, init_lora_weights=False))
    paths = []
    for i in range(n):
        torch.manual_seed(i)
        with torch.no_grad():
            for name, p in pm.named_parameters():
                if "lora_" in name:
                    p.normal_(0, 0.02)
        d = os.path.join(out_dir, f"adapter_{i:03d}")
        pm.save_pretrained(d)
        paths.append(d)
    return paths


def run(eng, reqs, lora_ids):
    from minivllm import SamplingParams

    sync()
    t0 = time.perf_counter()
    for r, lid in zip(reqs, lora_ids):
        eng.add_request(r.prompt_ids, SamplingParams(max_tokens=r.output_len, temperature=0, ignore_eos=True, lora_id=lid))
    n = 0
    while eng.has_unfinished_requests():
        for out in eng.step():
            if out.finished:
                n += len(out.outputs[0].token_ids)
    sync()
    return n / (time.perf_counter() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--num-adapters", type=int, default=50)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--targets", nargs="+", default=["q_proj", "v_proj"])
    ap.add_argument("--num-requests", type=int, default=64)
    ap.add_argument("--max-num-seqs", type=int, default=64)
    ap.add_argument("--input-len", type=int, nargs=2, default=[64, 256])
    ap.add_argument("--output-len", type=int, nargs=2, default=[32, 128])
    args = ap.parse_args()
    from transformers import AutoTokenizer

    from minivllm import EngineConfig, LLMEngine
    from minivllm.config import resolve_model_path

    base = resolve_model_path(args.model)
    tok = AutoTokenizer.from_pretrained(base)
    reqs = make_workload(tok, args.num_requests, tuple(args.input_len), tuple(args.output_len), seed=3)
    with tempfile.TemporaryDirectory() as d:
        t0 = time.perf_counter()
        paths = make_adapters(base, d, args.num_adapters, args.rank, args.targets)
        print(f"created {len(paths)} adapters in {time.perf_counter() - t0:.1f}s")
        kw = dict(model=base, dtype=os.environ.get("BENCH_DTYPE", "bfloat16"), max_num_seqs=args.max_num_seqs,
                  enable_prefix_caching=False)
        if not torch.cuda.is_available():
            kw["kv_cache_memory_gb"] = 2.0
        rows = []
        eng = LLMEngine(EngineConfig(**kw))  # plain engine (CUDA graphs on GPU)
        run(eng, reqs[:2], [None, None])
        rows.append({"label": "base model, no LoRA support", "tok_s": run(eng, reqs, [None] * len(reqs))})
        del eng
        gc.collect()
        eng = LLMEngine(EngineConfig(enable_lora=True, max_loras=args.num_adapters, max_lora_rank=args.rank, **kw))
        t0 = time.perf_counter()
        slots = [eng.load_lora(f"a{i}", p) for i, p in enumerate(paths)]
        load_s = time.perf_counter() - t0
        run(eng, reqs[:2], [None, slots[0]])
        rows.append({"label": "LoRA engine, base requests", "tok_s": run(eng, reqs, [None] * len(reqs))})
        rows.append({"label": "1 adapter for all requests", "tok_s": run(eng, reqs, [slots[0]] * len(reqs))})
        rows.append({"label": f"{args.num_adapters} adapters, round-robin",
                     "tok_s": run(eng, reqs, [slots[i % len(slots)] for i in range(len(reqs))])})
    for r in rows:
        print(f"{r['label']:34s} {r['tok_s']:8.1f} tok/s")
    save_result("feature_lora", {"model": os.path.basename(base), "num_adapters": args.num_adapters, "rank": args.rank,
                                 "targets": args.targets, "adapter_load_s": load_s, "rows": rows})


if __name__ == "__main__":
    main()
