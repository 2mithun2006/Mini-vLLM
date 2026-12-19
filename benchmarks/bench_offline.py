"""Offline throughput: HF generate() (static batching) vs mini-vLLM vs vLLM.

Every system gets the same requests (random-token prompts, fixed output lengths via
ignore_eos) and the same cap on concurrent sequences. HF processes requests in static
batches: a batch runs until its longest request is done and prompts are left-padded,
which is exactly the waste continuous batching + paged KV removes. Only *useful* tokens
(each request's own output length) count towards throughput.

    python benchmarks/bench_offline.py --system minivllm --batch-sizes 1 8 32
    python benchmarks/bench_offline.py --system hf --batch-sizes 1 8 32
    python benchmarks/bench_offline.py --system vllm --batch-sizes 1 8 32   # GPU only
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from benchmarks.common import make_workload, save_result, sync  # noqa: E402


def kv_bytes_per_token(model_path: str, dtype: torch.dtype) -> int:
    from minivllm.config import ModelConfig

    return ModelConfig.from_pretrained(model_path).kv_bytes_per_token(dtype)


def run_hf(args, reqs, B, dtype):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(dev).eval()
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    per_tok = kv_bytes_per_token(args.model, dtype)
    with torch.inference_mode():  # warm-up
        model.generate(torch.tensor([reqs[0].prompt_ids[:16]], device=dev), max_new_tokens=2, do_sample=False)
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    sync()
    t0 = time.perf_counter()
    useful = prompt_tokens = 0
    peak_kv = 0
    computed_tokens = 0
    with torch.inference_mode():
        for i in range(0, len(reqs), B):
            batch = reqs[i : i + B]
            L = max(len(r.prompt_ids) for r in batch)
            ids = torch.full((len(batch), L), pad, dtype=torch.long)
            mask = torch.zeros((len(batch), L), dtype=torch.long)
            for j, r in enumerate(batch):  # left padding
                ids[j, L - len(r.prompt_ids):] = torch.tensor(r.prompt_ids)
                mask[j, L - len(r.prompt_ids):] = 1
            new = max(r.output_len for r in batch)
            model.generate(
                ids.to(dev), attention_mask=mask.to(dev), max_new_tokens=new, min_new_tokens=new, do_sample=False,
                repetition_penalty=1.0, temperature=None, top_p=None, top_k=None, pad_token_id=pad,
            )
            useful += sum(r.output_len for r in batch)
            prompt_tokens += sum(len(r.prompt_ids) for r in batch)
            computed_tokens += len(batch) * new
            peak_kv = max(peak_kv, len(batch) * (L + new) * per_tok)  # HF caches padding too
    sync()
    el = time.perf_counter() - t0
    res = {"elapsed_s": el, "output_tokens": useful, "prompt_tokens": prompt_tokens, "generated_tokens_incl_waste": computed_tokens,
           "kv_peak_bytes": peak_kv}
    if dev == "cuda":
        res["gpu_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    del model
    return res


def run_minivllm(args, reqs, B, dtype):
    from minivllm import EngineConfig, LLMEngine, SamplingParams

    kw = dict(model=args.model, dtype=args.dtype, max_num_seqs=B, max_num_batched_tokens=args.max_num_batched_tokens,
              enable_prefix_caching=False, quantization=args.quantization)
    if not torch.cuda.is_available():
        kw["kv_cache_memory_gb"] = args.cpu_kv_gb
    eng = LLMEngine(EngineConfig(**kw))
    per_block = eng.runner.kv_bytes_per_block()
    for r in reqs[:2]:  # warm-up
        eng.add_request(r.prompt_ids[:16], SamplingParams(max_tokens=2, ignore_eos=True))
    while eng.has_unfinished_requests():
        eng.step()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    sync()
    t0 = time.perf_counter()
    for r in reqs:
        eng.add_request(r.prompt_ids, SamplingParams(max_tokens=r.output_len, temperature=0, ignore_eos=True))
    peak_blocks = 0
    useful = 0
    while eng.has_unfinished_requests():
        for out in eng.step():
            if out.finished:
                useful += len(out.outputs[0].token_ids)
        peak_blocks = max(peak_blocks, eng.block_manager.num_usable_blocks - eng.block_manager.num_free_blocks)
    sync()
    el = time.perf_counter() - t0
    res = {"elapsed_s": el, "output_tokens": useful, "prompt_tokens": sum(len(r.prompt_ids) for r in reqs),
           "kv_peak_bytes": peak_blocks * per_block, "kv_pool_bytes": eng.runner.num_blocks * per_block,
           "weights_bytes": eng.runner.weight_bytes(), "preemptions": eng.scheduler.num_preemptions, "steps": eng.stats["steps"]}
    if torch.cuda.is_available():
        res["gpu_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    del eng
    return res


def run_vllm(args, reqs, B, dtype):
    from vllm import LLM, SamplingParams

    llm = LLM(model=args.model, dtype=args.dtype, max_num_seqs=B, gpu_memory_utilization=0.85, seed=0,
              enable_prefix_caching=False, max_model_len=4096)
    prompts = [{"prompt_token_ids": r.prompt_ids} for r in reqs]
    sps = [SamplingParams(max_tokens=r.output_len, temperature=0, ignore_eos=True) for r in reqs]
    llm.generate(prompts[:2], sps[:2], use_tqdm=False)
    t0 = time.perf_counter()
    outs = llm.generate(prompts, sps, use_tqdm=False)
    el = time.perf_counter() - t0
    useful = sum(len(o.outputs[0].token_ids) for o in outs)
    del llm
    return {"elapsed_s": el, "output_tokens": useful, "prompt_tokens": sum(len(r.prompt_ids) for r in reqs)}


def _vllm_subprocess(B: int) -> dict:
    import tempfile

    argv = sys.argv[1:]
    if "--batch-sizes" in argv:
        i = argv.index("--batch-sizes")
        j = i + 1
        while j < len(argv) and not argv[j].startswith("--"):
            j += 1
        argv = argv[:i] + argv[j:]
    argv += ["--batch-sizes", str(B)]
    with tempfile.NamedTemporaryFile(suffix=".json") as f:
        subprocess.run([sys.executable, os.path.abspath(__file__), *argv, "--row-out", f.name], check=True)
        with open(f.name) as fh:
            return json.load(fh)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", choices=["hf", "minivllm", "vllm"], required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--num-requests", type=int, default=64)
    ap.add_argument("--min-requests", type=int, default=16, help="requests used for batch sizes below num_requests/4")
    ap.add_argument("--input-len", type=int, nargs=2, default=[64, 512])
    ap.add_argument("--output-len", type=int, nargs=2, default=[16, 256])
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8, 32, 64])
    ap.add_argument("--max-num-batched-tokens", type=int, default=2048)
    ap.add_argument("--quantization", default=None)
    ap.add_argument("--cpu-kv-gb", type=float, default=2.0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--row-out", default=None, help=argparse.SUPPRESS)  # internal: one vLLM batch size per process
    args = ap.parse_args()
    from minivllm.config import resolve_model_path
    from transformers import AutoTokenizer

    args.model = resolve_model_path(args.model)
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[args.dtype]
    tok = AutoTokenizer.from_pretrained(args.model)
    all_reqs = make_workload(tok, args.num_requests, tuple(args.input_len), tuple(args.output_len), seed=0)
    runner = {"hf": run_hf, "minivllm": run_minivllm, "vllm": run_vllm}[args.system]
    rows, failed = [], []
    for B in args.batch_sizes:
        n = args.num_requests if B * 4 >= args.num_requests else max(args.min_requests, 4 * B)
        n = min(n, len(all_reqs))
        reqs = all_reqs[:n]
        try:
            if args.system == "vllm" and args.row_out is None:
                r = _vllm_subprocess(B)  # a fresh process per engine, so GPU memory is really released in between
            else:
                r = runner(args, reqs, B, dtype)
        except (torch.cuda.OutOfMemoryError, subprocess.CalledProcessError) as e:
            print(f"{args.system:9s} B={B:4d}  failed ({type(e).__name__}), skipped", flush=True)
            failed.append(B)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            continue
        if args.row_out:
            with open(args.row_out, "w") as f:
                json.dump(r, f)
            return
        r.update(batch_size=B, num_requests=n, output_tok_s=r["output_tokens"] / r["elapsed_s"],
                 total_tok_s=(r["output_tokens"] + r["prompt_tokens"]) / r["elapsed_s"])
        print(f"{args.system:9s} B={B:4d} n={n:4d}  {r['output_tok_s']:9.1f} out tok/s  {r['elapsed_s']:7.1f}s", flush=True)
        rows.append(r)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    name = f"offline_{args.system}" + (f"_{args.quantization}" if args.quantization else "") + (f"_{args.tag}" if args.tag else "")
    save_result(name, {"system": args.system, "model": os.path.basename(os.path.normpath(args.model)), "dtype": args.dtype,
                       "input_len": args.input_len, "output_len": args.output_len, "rows": rows, "failed_batch_sizes": failed})


if __name__ == "__main__":
    main()
