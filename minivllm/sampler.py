"""Batched sampling with per-request parameters.

`process_logits` applies penalties, temperature, top-k, top-p and min-p and returns
log-probabilities; the same function feeds speculative decoding so the draft and
target distributions are processed identically.
"""

from __future__ import annotations

import torch

from minivllm.sampling_params import SamplingParams


def apply_penalties(logits: torch.Tensor, params: list[SamplingParams], histories: list[list[int]]) -> torch.Tensor:
    for i, p in enumerate(params):
        if not p.needs_penalties or not histories[i]:
            continue
        ids = torch.tensor(histories[i], device=logits.device)
        uniq, counts = torch.unique(ids, return_counts=True)
        row = logits[i]
        if p.repetition_penalty != 1.0:
            vals = row[uniq]
            row[uniq] = torch.where(vals > 0, vals / p.repetition_penalty, vals * p.repetition_penalty)
        if p.frequency_penalty != 0.0:
            row[uniq] -= p.frequency_penalty * counts.to(row.dtype)
        if p.presence_penalty != 0.0:
            row[uniq] -= p.presence_penalty
    return logits


def process_logits(logits: torch.Tensor, params: list[SamplingParams]) -> torch.Tensor:
    """Temperature / top-k / top-p / min-p on float32 logits [N, V]. Returns log-probs [N, V].

    Rows with temperature 0 are left untouched (callers take argmax for them).
    """
    device = logits.device
    temps = torch.tensor([p.temperature if not p.greedy else 1.0 for p in params], device=device)
    logits = logits / temps[:, None]
    top_ks = [p.top_k for p in params]
    top_ps = [p.top_p for p in params]
    min_ps = [p.min_p for p in params]
    vocab = logits.shape[-1]
    if any(0 < k < vocab for k in top_ks):
        k = torch.tensor([k if 0 < k < vocab else vocab for k in top_ks], device=device)
        kth = torch.topk(logits, int(k.max()), dim=-1).values.gather(1, (k - 1)[:, None])
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if any(p < 1.0 for p in top_ps):
        p = torch.tensor(top_ps, device=device)
        sorted_logits, idx = torch.sort(logits, dim=-1, descending=True)
        probs = sorted_logits.softmax(-1)
        cum = probs.cumsum(-1)
        remove = (cum - probs) > p[:, None]  # keep the smallest set with mass >= p (always >= 1 token)
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        logits = torch.empty_like(logits).scatter_(1, idx, sorted_logits)
    if any(m > 0 for m in min_ps):
        m = torch.tensor(min_ps, device=device)
        probs = logits.softmax(-1)
        logits = logits.masked_fill(probs < m[:, None] * probs.amax(-1, keepdim=True), float("-inf"))
    return logits.log_softmax(-1)


def _exponential(shape, device, generator=None) -> torch.Tensor:
    return torch.empty(shape, device=device).exponential_(generator=generator)


class Sampler:
    def __init__(self, seed: int = 0):
        self.generators: dict[int, torch.Generator] = {}

    def generator_for(self, seq_id: int, seed: int | None, device) -> torch.Generator | None:
        if seed is None:
            return None
        g = self.generators.get(seq_id)
        if g is None:
            g = torch.Generator(device=device)
            g.manual_seed(seed)
            self.generators[seq_id] = g
        return g

    def release(self, seq_id: int) -> None:
        self.generators.pop(seq_id, None)

    def sample_from_logprobs(self, logprobs: torch.Tensor, gens: list[torch.Generator | None]) -> torch.Tensor:
        """Exponential-race sampling: argmax(p / E), E ~ Exp(1) <=> a categorical sample from p."""
        n, v = logprobs.shape
        probs = logprobs.exp()
        q = torch.empty_like(probs)
        if all(g is None for g in gens):
            q.exponential_()
        else:
            for i, g in enumerate(gens):
                q[i].exponential_(generator=g)
        return (probs / q).argmax(-1)

    def __call__(
        self,
        logits: torch.Tensor,
        params: list[SamplingParams],
        seq_ids: list[int],
        histories: list[list[int]] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """logits: float32 [N, V]. Returns (token ids [N], logprobs [N, V] or None)."""
        if histories is not None and any(p.needs_penalties for p in params):
            logits = apply_penalties(logits.clone(), params, histories)
        greedy = [p.greedy for p in params]
        need_lp = any(p.logprobs is not None for p in params)
        if all(greedy):
            toks = logits.argmax(-1)
            return toks, (logits.log_softmax(-1) if need_lp else None)
        logprobs = process_logits(logits, params)
        gens = [self.generator_for(sid, p.seed, logits.device) for sid, p in zip(seq_ids, params)]
        sampled = self.sample_from_logprobs(logprobs, gens)
        if any(greedy):
            g = torch.tensor(greedy, device=logits.device)
            sampled = torch.where(g, logits.argmax(-1), sampled)
        return sampled, (logprobs if need_lp else None)
