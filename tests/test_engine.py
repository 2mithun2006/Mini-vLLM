"""End-to-end engine behaviour: batching invariance, prefix caching, preemption, stopping."""

import pytest
import torch

from conftest import QWEN2, model_path
from minivllm import LLM, SamplingParams

PROMPTS = [
    "The quick brown fox",
    "Once upon a time, in a land far away,",
    "import numpy as np\n",
    "Q: What is 12 * 12?\nA:",
    "The three laws of robotics are",
    "Translate to French: cheese ->",
]
GREEDY = SamplingParams(max_tokens=16, temperature=0, ignore_eos=True)


def _llm(dtype, device, **kw):
    kw.setdefault("kv_cache_memory_gb", 0.25)
    return LLM(model_path(QWEN2), dtype=str(dtype).split(".")[-1], device=str(device), use_cuda_graph=False, **kw)


@pytest.fixture(scope="module")
def reference_outputs(dtype, device):
    """Each prompt generated alone, one at a time: the ground truth for batching tests."""
    llm = _llm(dtype, device, enable_prefix_caching=False)
    return [llm.generate([p], GREEDY)[0].outputs[0].token_ids for p in PROMPTS]


def _tok(outs):
    return [o.outputs[0].token_ids for o in outs]


def test_batched_equals_sequential(reference_outputs, dtype, device):
    llm = _llm(dtype, device)
    assert _tok(llm.generate(PROMPTS, GREEDY)) == reference_outputs


def test_requests_joining_mid_flight(reference_outputs, dtype, device):
    """Continuous batching: requests added while others are decoding get identical results."""
    llm = _llm(dtype, device)
    eng = llm.engine
    done = {}
    eng.add_request(PROMPTS[0], GREEDY, "r0")
    pending = list(enumerate(PROMPTS))[1:]
    steps = 0
    while eng.has_unfinished_requests() or pending:
        if pending and steps % 3 == 0:
            i, p = pending.pop(0)
            eng.add_request(p, GREEDY, f"r{i}")
        for out in eng.step():
            if out.finished:
                done[out.request_id] = out.outputs[0].token_ids
        steps += 1
    assert [done[f"r{i}"] for i in range(len(PROMPTS))] == reference_outputs


def test_tiny_kv_cache_forces_preemption_without_changing_outputs(reference_outputs, dtype, device):
    llm = _llm(dtype, device, num_kv_blocks=12, block_size=4, max_model_len=40)  # 44 usable slots for 6 requests
    outs = llm.generate(PROMPTS, GREEDY)
    assert llm.engine.scheduler.num_preemptions > 0
    assert _tok(outs) == reference_outputs


def test_chunked_prefill_with_tiny_budget(reference_outputs, dtype, device):
    llm = _llm(dtype, device, max_num_batched_tokens=7)
    assert _tok(llm.generate(PROMPTS, GREEDY)) == reference_outputs


def test_prefix_caching_hits_and_is_exact(dtype, device):
    system = "You are a helpful assistant. Answer concisely and correctly. " * 4
    prompts = [system + q for q in ["What is 2+2?", "Name a color.", "What is the capital of Italy?"]]
    off = _llm(dtype, device, enable_prefix_caching=False)
    ref = _tok(off.generate(prompts, GREEDY))
    on = _llm(dtype, device, enable_prefix_caching=True)
    first = on.generate(prompts[:1], GREEDY)
    rest = on.generate(prompts[1:], GREEDY)
    assert _tok(first + rest) == ref
    assert all(o.metrics["num_cached_tokens"] >= 32 for o in rest)
    assert on.engine.block_manager.prefix_hit_rate() > 0.3


def test_stop_conditions(dtype, device):
    llm = _llm(dtype, device)
    o = llm.generate(["1, 2, 3, 4,"], SamplingParams(max_tokens=30, temperature=0, stop=[" 8"]))[0].outputs[0]
    assert o.finish_reason == "stop" and o.text.endswith("7,") and " 8" not in o.text
    o = llm.generate(["Hello"], SamplingParams(max_tokens=5, temperature=0, ignore_eos=True))[0].outputs[0]
    assert o.finish_reason == "length" and len(o.token_ids) == 5
    tok = llm.tokenizer
    stop_id = tok.encode(" 6")[0]
    o = llm.generate(["1, 2, 3, 4,"], SamplingParams(max_tokens=30, temperature=0, stop_token_ids=[stop_id]))[0].outputs[0]
    assert o.finish_reason == "stop" and o.token_ids[-1] == stop_id


def test_seeded_sampling_is_reproducible_and_batch_independent(dtype, device):
    llm = _llm(dtype, device)
    sp = SamplingParams(max_tokens=12, temperature=0.9, top_p=0.9, seed=1234)
    a = llm.generate(PROMPTS[:1], sp)[0].outputs[0].token_ids
    b = llm.generate(PROMPTS[:3], [sp, SamplingParams(max_tokens=8, temperature=1.0), sp])
    assert b[0].outputs[0].token_ids == a


def test_abort_releases_kv_blocks(dtype, device):
    llm = _llm(dtype, device)
    eng = llm.engine
    eng.add_request("Tell me a long story about dragons.", SamplingParams(max_tokens=200, ignore_eos=True), "x")
    for _ in range(3):
        eng.step()
    assert eng.block_manager.usage() > 0
    eng.abort_request("x")
    assert eng.block_manager.usage() == 0 and not eng.has_unfinished_requests()


def test_streaming_deltas_reassemble_the_text(dtype, device):
    llm = _llm(dtype, device)
    eng = llm.engine
    eng.add_request("Write a sentence with an emoji:", SamplingParams(max_tokens=24, temperature=0), "s")
    deltas, final = [], None
    while eng.has_unfinished_requests():
        for out in eng.step():
            deltas.append(out.outputs[0].delta_text)
            final = out
    assert "".join(deltas) == final.outputs[0].text
    assert final.outputs[0].text == llm.tokenizer.decode(final.outputs[0].token_ids, skip_special_tokens=True)


def test_rejects_too_long_prompt(dtype, device):
    llm = _llm(dtype, device, max_model_len=64)
    with pytest.raises(ValueError):
        llm.engine.add_request(list(range(100)), SamplingParams())
