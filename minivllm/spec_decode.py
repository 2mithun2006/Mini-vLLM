"""Speculative decoding with a small draft model (Leviathan et al. 2023; Chen et al. 2023).

Per decode step and sequence with L tokens (the newest one not yet in the target KV cache):

1. The draft model catches up on tokens it has not seen, then proposes d_1..d_k
   autoregressively (k cheap forward passes; the first is batched with any prefill work).
2. The target model scores [t_L, d_1, ..., d_k] in ONE forward pass; position j gives the
   target distribution p_j for the token after it. In the flattened-batch format this is
   just a (k+1)-token segment, so it rides in the same batch as other sequences' prefill.
3. Accept d_j with probability min(1, p_j(d_j) / q_j(d_j)); at the first rejection sample a
   replacement from norm(max(0, p_j - q_j)); if all k are accepted sample a bonus token
   from p_k. This makes the output distribution exactly the target's. For greedy requests
   it reduces to "accept while d_j == argmax p_j".

KV bookkeeping: rejected positions are simply forgotten (num_computed_tokens is set to
the accepted length); their slots get overwritten by later tokens. Target and draft use
the same block ids in their own caches, so one block table serves both.
"""

from __future__ import annotations

import torch

from minivllm.model_runner import Segment
from minivllm.sampler import process_logits
from minivllm.sampling_params import SamplingParams


def _sample(probs: torch.Tensor, gen) -> int:
    q = torch.empty_like(probs).exponential_(generator=gen)
    return int((probs / q).argmax())


def accept_tokens(
    drafts: list[int],
    target_logits: torch.Tensor,
    draft_probs: torch.Tensor | None,
    params: SamplingParams,
    gen=None,
    greedy_targets: list[int] | None = None,
) -> list[int]:
    """Return the accepted draft prefix plus one target-sampled token (len 1..k+1)."""
    k = len(drafts)
    if params.greedy:
        tgt = greedy_targets if greedy_targets is not None else target_logits.argmax(-1).tolist()
        out = []
        for j in range(k):
            if drafts[j] != tgt[j]:
                out.append(tgt[j])
                return out
            out.append(drafts[j])
        out.append(tgt[k])
        return out
    p = process_logits(target_logits, [params] * (k + 1)).exp()  # [k+1, V]
    q = draft_probs
    idx = torch.arange(k, device=p.device)
    d = torch.tensor(drafts, device=p.device)
    p_d, q_d = p[idx, d], q[idx, d]
    u = torch.rand(k, device=p.device, generator=gen)
    ok = (u * q_d <= p_d).tolist()
    a = next((j for j, o in enumerate(ok) if not o), k)
    if a < k:
        resid = (p[a] - q[a]).clamp(min=0)
        total = resid.sum()
        x = _sample(resid / total if total > 0 else p[a], gen)
    else:
        x = _sample(p[k], gen)
    return drafts[:a] + [x]


def propose_and_verify(engine, sched):
    target, draft, sampler = engine.runner, engine.draft_runner, engine.sampler
    items = sched.scheduled
    spec_items = [it for it in items if it.num_spec > 0]
    drafts: dict[int, list[int]] = {it.seq.seq_id: [] for it in spec_items}
    qprobs: dict[int, list[torch.Tensor]] = {it.seq.seq_id: [] for it in spec_items}
    base_len = {it.seq.seq_id: it.seq.num_tokens for it in spec_items}

    def record(logits: torch.Tensor, owners):
        greedy_rows = logits.argmax(-1).tolist()
        for r, it in enumerate(owners):
            seq = it.seq
            if seq.params.greedy:
                drafts[seq.seq_id].append(greedy_rows[r])
            else:
                q = process_logits(logits[r : r + 1], [seq.params]).exp()[0]
                gen = sampler.generator_for(seq.seq_id, seq.params.seed, logits.device)
                drafts[seq.seq_id].append(_sample(q, gen))
                qprobs[seq.seq_id].append(q)

    # ---- draft step 1: catch up on everything the target will have seen after this step
    segs, owners = [], []
    for it in items:
        seq = it.seq
        upto = seq.num_computed_tokens + it.num_new_tokens
        start = seq.num_draft_computed
        want = 1 if it.num_spec > 0 else 0
        if upto > start:
            segs.append(Segment(seq.token_ids[start:upto], start, seq.block_table, want))
            if want:
                owners.append(it)
        elif want:  # cannot happen in steady state (the draft always lags by >= 1 token)
            raise RuntimeError("draft cache ahead of target")
        seq.num_draft_computed = upto
    if segs:
        logits = draft.execute(segs)
        if owners:
            record(logits, owners)

    # ---- draft steps 2..k (decode-only batches, CUDA-graph friendly)
    kmax = max((it.num_spec for it in spec_items), default=0)
    for j in range(2, kmax + 1):
        active = [it for it in spec_items if it.num_spec >= j]
        segs = [
            Segment([drafts[it.seq.seq_id][-1]], base_len[it.seq.seq_id] + j - 2, it.seq.block_table, 1) for it in active
        ]
        record(draft.execute(segs), active)

    # ---- one target pass: verification segments + ordinary prefill/decode segments
    tsegs = []
    for it in items:
        seq = it.seq
        start = seq.num_computed_tokens
        if it.num_spec > 0:
            toks = [seq.token_ids[-1]] + drafts[seq.seq_id]
            tsegs.append(Segment(toks, start, seq.block_table, len(toks)))
        else:
            completes = start + it.num_new_tokens == seq.num_tokens
            tsegs.append(Segment(seq.token_ids[start : start + it.num_new_tokens], start, seq.block_table, int(completes)))
    logits = target.execute(tsegs)
    greedy_all = logits.argmax(-1).tolist()

    new_tokens: dict[int, list[int]] = {}
    plain_rows, plain_seqs = [], []
    row = 0
    for it, seg in zip(items, tsegs):
        seq = it.seq
        n = seg.num_logits
        if it.num_spec > 0:
            sid = seq.seq_id
            q = torch.stack(qprobs[sid]) if qprobs[sid] else None
            gen = sampler.generator_for(sid, seq.params.seed, logits.device)
            acc = accept_tokens(drafts[sid], logits[row : row + n], q, seq.params, gen, greedy_all[row : row + n])
            a = len(acc) - 1
            L = base_len[sid]
            seq.num_computed_tokens = L + a
            seq.num_draft_computed = min(L + a, L + it.num_spec - 1)
            seq.num_spec_proposed += it.num_spec
            seq.num_spec_accepted += a
            engine.stats["spec_proposed"] += it.num_spec
            engine.stats["spec_accepted"] += a
            new_tokens[sid] = acc
        else:
            seq.num_computed_tokens += it.num_new_tokens
            if n:
                plain_rows.append(row)
                plain_seqs.append(seq)
        row += n
    if plain_seqs:
        rows = torch.tensor(plain_rows, device=logits.device)
        toks, _ = sampler(
            logits.index_select(0, rows),
            [s.params for s in plain_seqs],
            [s.seq_id for s in plain_seqs],
            [s.token_ids for s in plain_seqs],
        )
        for s, t in zip(plain_seqs, toks.tolist()):
            new_tokens[s.seq_id] = [t]
    return new_tokens, {}
