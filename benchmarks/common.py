"""Shared helpers for the benchmarks: workloads, system detection, result files."""

from __future__ import annotations

import json
import os
import platform
import random
import time
from dataclasses import asdict, dataclass

import torch

RESULTS_DIR = os.environ.get("MINIVLLM_RESULTS_DIR", os.path.join(os.path.dirname(__file__), "..", "results"))


@dataclass
class Request:
    prompt_ids: list[int]
    output_len: int


def make_workload(tokenizer, num_requests: int, input_len: tuple[int, int], output_len: tuple[int, int], seed: int = 0,
                  shared_prefix_len: int = 0) -> list[Request]:
    """Random-token prompts (like vLLM's `random` dataset) with lengths drawn uniformly from the ranges.

    Output lengths are enforced with ignore_eos so every system generates exactly the same number of tokens.
    """
    rng = random.Random(seed)
    vocab = tokenizer.vocab_size
    special = set(tokenizer.all_special_ids)
    prefix = [rng.randrange(1000, vocab - 1000) for _ in range(shared_prefix_len)]
    reqs = []
    for _ in range(num_requests):
        n_in = rng.randint(*input_len)
        ids = prefix + [t for t in (rng.randrange(1000, vocab - 1000) for _ in range(n_in)) if t not in special]
        reqs.append(Request(ids, rng.randint(*output_len)))
    return reqs


def device_info() -> dict:
    info = {"python": platform.python_version(), "torch": torch.__version__, "cpu": platform.processor() or platform.machine(),
            "threads": torch.get_num_threads()}
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info.update(gpu=p.name, gpu_mem_gb=round(p.total_memory / 2**30, 1))
    else:
        try:
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.startswith("model name"):
                        info["cpu"] = line.split(":", 1)[1].strip()
                        break
        except OSError:
            pass
    return info


def hardware_tag() -> str:
    return "gpu" if torch.cuda.is_available() else "cpu"


def save_result(name: str, data: dict) -> str:
    d = os.path.join(RESULTS_DIR, hardware_tag())
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"{name}.json")
    data = {"name": name, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "device": device_info(), **data}
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"[saved] {path}")
    return path


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def percentile(xs: list[float], q: float) -> float:
    if not xs:
        return float("nan")
    xs = sorted(xs)
    k = (len(xs) - 1) * q / 100
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def as_dicts(reqs: list[Request]) -> list[dict]:
    return [asdict(r) for r in reqs]
