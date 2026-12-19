"""Speculative decoding: exactness for greedy, distribution preservation for sampling."""

import torch

from conftest import QWEN2, QWEN3, model_path
from minivllm import LLM, SamplingParams
from minivllm.spec_decode import accept_tokens


def test_greedy_acceptance_rule():
    V = 5
    logits = torch.full((4, V), -10.0)
    for pos, tok in enumerate([1, 2, 3, 4]):
        logits[pos, tok] = 10.0  # target argmax at positions 0..3 = 1, 2, 3, 4
    g = SamplingParams(temperature=0)
    assert accept_tokens([1, 2, 3], logits, None, g) == [1, 2, 3, 4]  # all accepted + bonus
    assert accept_tokens([1, 0, 3], logits, None, g) == [1, 2]  # reject at 2nd, take target's token
    assert accept_tokens([0, 2, 3], logits, None, g) == [1]


def test_rejection_sampling_preserves_target_distribution():
    """Empirical distribution of the first emitted token must equal the target's p, for any draft q."""
    torch.manual_seed(0)
    V = 6
    p_logits = torch.randn(2, V)  # target logits at positions 0 and 1
    q = torch.softmax(torch.randn(V) * 2, -1)  # a deliberately different draft distribution
    params = SamplingParams(temperature=1.0)
    p = torch.softmax(p_logits[0], -1)
    n = 20000
    counts = torch.zeros(V)
    gen = torch.Generator().manual_seed(1)
    drafts = torch.multinomial(q, n, replacement=True, generator=gen).tolist()
    for d in drafts:
        out = accept_tokens([d], p_logits, q[None, :], params, gen)
        counts[out[0]] += 1
    freq = counts / n
    assert (freq - p).abs().max() < 0.015, (freq, p)


def _gen(path, draft, dtype, device):
    return LLM(path, dtype=str(dtype).split(".")[-1], device=str(device), kv_cache_memory_gb=0.25,
               use_cuda_graph=False, speculative_model=draft, num_speculative_tokens=4)


def test_greedy_spec_decode_equals_target_alone(dtype, device):
    """Exactness with a *different* model as the draft (so plenty of rejections happen)."""
    target = model_path(QWEN2)
    prompts = ["The capital of France is", "def add(a, b):", "Count: one, two, three,", "My favourite food is"]
    sp = SamplingParams(max_tokens=20, temperature=0, ignore_eos=True)
    ref = [o.outputs[0].token_ids for o in LLM(target, dtype=str(dtype).split(".")[-1], device=str(device),
                                                kv_cache_memory_gb=0.25, use_cuda_graph=False).generate(prompts, sp)]
    llm = _gen(target, model_path(QWEN3), dtype, device)
    outs = llm.generate(prompts, sp)
    st = llm.engine.stats
    assert st["spec_proposed"] > 0 and 0 < st["spec_accepted"] < st["spec_proposed"]
    mism = sum(o.outputs[0].token_ids != r for o, r in zip(outs, ref))
    assert mism == 0 if dtype == torch.float32 else mism <= 1


def test_self_speculation_accepts_everything(dtype, device):
    """Draft == target: every proposal must be accepted in fp32."""
    path = model_path(QWEN2)
    llm = _gen(path, path, dtype, device)
    llm.generate(["Once upon a time"], SamplingParams(max_tokens=17, temperature=0, ignore_eos=True))
    st = llm.engine.stats
    if dtype == torch.float32:
        assert st["spec_accepted"] == st["spec_proposed"] > 0
