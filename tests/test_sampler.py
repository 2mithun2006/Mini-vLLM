import math

import torch

from minivllm.sampler import Sampler, apply_penalties, process_logits
from minivllm.sampling_params import SamplingParams


def test_greedy_rows_use_argmax():
    s = Sampler()
    logits = torch.tensor([[0.1, 3.0, 0.2], [2.0, 0.0, 1.0]])
    toks, _ = s(logits, [SamplingParams(temperature=0)] * 2, [0, 1])
    assert toks.tolist() == [1, 0]


def test_top_k_and_top_p_masks():
    logits = torch.log(torch.tensor([[0.5, 0.3, 0.15, 0.05]]))
    lp = process_logits(logits, [SamplingParams(top_k=2)])
    assert torch.isinf(lp[0, 2:]).all() and torch.isfinite(lp[0, :2]).all()
    lp = process_logits(logits, [SamplingParams(top_p=0.7)])  # 0.5 + 0.3 >= 0.7 -> keep 2
    assert torch.isfinite(lp[0, :2]).all() and torch.isinf(lp[0, 2:]).all()
    lp = process_logits(logits, [SamplingParams(top_p=0.4)])  # always keeps the top token
    assert torch.isfinite(lp[0, 0]) and torch.isinf(lp[0, 1:]).all()
    lp = process_logits(logits, [SamplingParams(min_p=0.5)])  # keep p >= 0.25
    assert torch.isfinite(lp[0, :2]).all() and torch.isinf(lp[0, 2:]).all()


def test_temperature_scales_distribution():
    logits = torch.tensor([[1.0, 0.0]])
    p_hot = process_logits(logits, [SamplingParams(temperature=2.0)]).exp()[0, 0].item()
    p_cold = process_logits(logits, [SamplingParams(temperature=0.5)]).exp()[0, 0].item()
    assert abs(p_hot - 1 / (1 + math.exp(-0.5))) < 1e-6 and abs(p_cold - 1 / (1 + math.exp(-2))) < 1e-6


def test_exponential_race_samples_the_right_distribution():
    torch.manual_seed(0)
    probs = torch.tensor([0.6, 0.25, 0.1, 0.05])
    s = Sampler()
    n = 40000
    lp = probs.log().expand(n, 4).contiguous()
    toks = s.sample_from_logprobs(lp, [None] * n)
    freq = torch.bincount(toks, minlength=4).float() / n
    assert (freq - probs).abs().max() < 0.01


def test_penalties():
    logits = torch.tensor([[2.0, -1.0, 0.5]])
    out = apply_penalties(logits.clone(), [SamplingParams(repetition_penalty=2.0)], [[0, 1]])
    assert torch.allclose(out, torch.tensor([[1.0, -2.0, 0.5]]))
    out = apply_penalties(logits.clone(), [SamplingParams(frequency_penalty=0.5, presence_penalty=0.1)], [[2, 2]])
    assert torch.allclose(out, torch.tensor([[2.0, -1.0, 0.5 - 1.0 - 0.1]]))
