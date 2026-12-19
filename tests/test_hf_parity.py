"""Logit parity against Hugging Face transformers: the core correctness guarantee.

Every test runs our from-scratch model on the paged KV cache and compares against the
HF reference implementation of the same checkpoint.
"""

import pytest
import torch

from conftest import LLAMA, PROMPTS, QWEN2, QWEN3, hf_greedy, hf_model, model_path
from helpers import PagedHarness
from minivllm import LLM, SamplingParams

ARCHS = [QWEN2, LLAMA, QWEN3]


def _check(mine: torch.Tensor, ref: torch.Tensor, tol, what: str):
    atol, min_agree = tol
    diff = (mine.float() - ref.float()).abs().max().item()
    agree = (mine.argmax(-1) == ref.argmax(-1)).float().mean().item()
    assert diff <= atol, f"{what}: max |logit diff| {diff:.3e} > {atol:.1e}"
    assert agree >= min_agree, f"{what}: top-1 agreement {agree:.3f} < {min_agree}"


@pytest.fixture(scope="module", params=ARCHS, ids=["qwen2", "llama", "qwen3"])
def arch(request, device, dtype):
    repo = request.param
    path = model_path(repo)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path)
    return repo, path, tok


@torch.inference_mode()
def test_batched_prefill_logits_match_hf(arch, device, dtype, tol):
    """All prompts in ONE flattened forward pass; every position's logits must match HF."""
    repo, path, tok = arch
    hf = hf_model(repo, dtype, device)
    h = PagedHarness(path, device, dtype)
    ids = [tok(p).input_ids for p in PROMPTS]
    out = h.step({i: x for i, x in enumerate(ids)})
    for i, x in enumerate(ids):
        ref = hf(torch.tensor([x], device=device)).logits[0]
        _check(out[i], ref, tol, f"{repo} prompt {i}")


@torch.inference_mode()
def test_paged_decode_logits_match_hf(arch, device, dtype, tol):
    """Prefill, then 12 batched decode steps through the paged cache (teacher-forced on HF's greedy path)."""
    repo, path, tok = arch
    hf = hf_model(repo, dtype, device)
    h = PagedHarness(path, device, dtype, block_size=8)  # small blocks => many block boundaries
    ids = [tok(p).input_ids for p in PROMPTS[:3]]
    steps = 12
    paths = [x + hf_greedy(hf, x, steps) for x in ids]
    h.step({i: x for i, x in enumerate(ids)}, {i: 1 for i in range(len(ids))})
    for s in range(steps):
        feeds = {i: [p[len(ids[i]) + s]] for i, p in enumerate(paths) if len(p) > len(ids[i]) + s}
        if not feeds:
            break
        out = h.step(feeds, {i: 1 for i in feeds})
        for i in feeds:
            n = len(ids[i]) + s + 1
            ref = hf(torch.tensor([paths[i][:n]], device=device)).logits[0, -1:]
            _check(out[i], ref, tol, f"{repo} seq {i} decode step {s}")


@torch.inference_mode()
def test_chunked_prefill_matches_full_prefill(arch, device, dtype, tol):
    """Feeding a prompt 5 tokens at a time (chunked prefill) must give the same logits."""
    repo, path, tok = arch
    hf = hf_model(repo, dtype, device)
    h = PagedHarness(path, device, dtype)
    x = tok(PROMPTS[3]).input_ids
    got = []
    for s in range(0, len(x), 5):
        got.append(h.step({0: x[s : s + 5]})[0])
    ref = hf(torch.tensor([x], device=device)).logits[0]
    _check(torch.cat(got), ref, tol, f"{repo} chunked prefill")


def test_greedy_generate_matches_hf_generate(arch, device, dtype):
    """End-to-end: continuous batching over several prompts reproduces HF's greedy tokens."""
    repo, path, tok = arch
    hf = hf_model(repo, dtype, device)
    llm = LLM(path, dtype=str(dtype).split(".")[-1], kv_cache_memory_gb=0.25, use_cuda_graph=False, device=str(device))
    outs = llm.generate(PROMPTS, SamplingParams(max_tokens=20, temperature=0))
    mismatches = 0
    for p, o in zip(PROMPTS, outs):
        ref = hf_greedy(hf, tok(p).input_ids, 20)
        mine = o.outputs[0].token_ids
        mismatches += mine[: len(ref)] != ref
    if dtype == torch.float32:
        assert mismatches == 0
    else:  # low-precision kernels may flip near-ties; demand most sequences agree
        assert mismatches <= 1


@pytest.mark.parametrize("backend", ["triton"])
@torch.inference_mode()
def test_triton_attention_backend_matches_hf(backend, device, dtype, tol):
    """The Triton paged-attention kernel (interpreted on CPU) inside the full model."""
    path = model_path(QWEN2)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path)
    hf = hf_model(QWEN2, dtype, device)
    h = PagedHarness(path, device, dtype, backend=backend)
    ids = [tok(p).input_ids for p in PROMPTS[:2]]
    out = h.step({i: x for i, x in enumerate(ids)})
    for i, x in enumerate(ids):
        _check(out[i], hf(torch.tensor([x], device=device)).logits[0], tol, f"triton prefill {i}")
    nxt = {i: [int(out[i][-1].argmax())] for i in range(len(ids))}
    out2 = h.step(nxt, {i: 1 for i in nxt})
    for i, x in enumerate(ids):
        ref = hf(torch.tensor([x + nxt[i]], device=device)).logits[0, -1:]
        _check(out2[i], ref, tol, f"triton decode {i}")
