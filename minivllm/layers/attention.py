"""Paged attention over a block-structured KV cache.

Every forward pass works on a *flattened* batch: the new tokens of all scheduled
sequences are concatenated into one [T, ...] tensor (no padding). Sequence i owns
query rows [query_start_loc[i], query_start_loc[i+1]) and, after this step, has
`seq_lens[i]` tokens of context in the cache. Prefill, chunked prefill, decode and
speculative verification are all the same thing in this format: they differ only in
query length and in how much context is already cached.

KV cache layout per layer: k_cache, v_cache of shape [num_blocks, block_size, n_kv_heads, head_dim].
Block 0 is reserved as a scratch "null" block: padded tokens write there, and padded
block-table entries point there, so kernels never need -1 checks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class AttentionMetadata:
    slot_mapping: torch.Tensor  # [T] int64: cache slot (block * block_size + offset) of each new token
    query_start_loc: torch.Tensor  # [B+1] int32 on device
    seq_lens: torch.Tensor  # [B] int32 on device: context length after this step
    block_tables: torch.Tensor  # [B, max_blocks] int32 on device
    query_lens_cpu: list[int]
    seq_lens_cpu: list[int]
    block_tables_cpu: list[list[int]]
    block_size: int
    max_query_len: int
    max_seq_len: int
    # Triton tiling (filled by the model runner when the triton backend is used)
    tile_seq: torch.Tensor | None = None
    tile_qstart: torch.Tensor | None = None
    block_q: int = 1
    block_m: int = 16
    # Lazily built helpers for the torch backend, shared by all layers of one step.
    _torch_plan: dict | None = field(default=None, repr=False)

    @property
    def num_seqs(self) -> int:
        return len(self.seq_lens_cpu)


def write_kv_cache(k, v, k_cache, v_cache, slot_mapping):
    nkv, hd = k_cache.shape[2], k_cache.shape[3]
    k_cache.view(-1, nkv, hd).index_copy_(0, slot_mapping, k)
    v_cache.view(-1, nkv, hd).index_copy_(0, slot_mapping, v)


# --------------------------------------------------------------------------- torch backend
def _torch_plan(meta: AttentionMetadata, device) -> dict:
    """Group sequences into one batched decode call plus per-sequence prefill calls."""
    if meta._torch_plan is not None:
        return meta._torch_plan
    bs = meta.block_size
    qstart = [0]
    for q in meta.query_lens_cpu:
        qstart.append(qstart[-1] + q)
    dec = [i for i, q in enumerate(meta.query_lens_cpu) if q == 1]
    plan: dict = {"decode": None, "prefill": []}
    if dec:
        lmax = max(meta.seq_lens_cpu[i] for i in dec)
        slots = torch.zeros(len(dec), lmax, dtype=torch.long)
        valid = torch.zeros(len(dec), lmax, dtype=torch.bool)
        for r, i in enumerate(dec):
            L = meta.seq_lens_cpu[i]
            pos = torch.arange(L)
            bt = torch.tensor(meta.block_tables_cpu[i][: (L + bs - 1) // bs], dtype=torch.long)
            slots[r, :L] = bt[pos // bs] * bs + pos % bs
            valid[r, :L] = True
        plan["decode"] = {
            "token_idx": torch.tensor([qstart[i] for i in dec], dtype=torch.long, device=device),
            "slots": slots.to(device),
            "mask": valid.to(device)[:, None, None, :],  # [Bd, 1, 1, L]
        }
    for i, q in enumerate(meta.query_lens_cpu):
        if q == 1:
            continue
        L = meta.seq_lens_cpu[i]
        entry = {"start": qstart[i], "end": qstart[i + 1], "seq_len": L, "slots": None, "mask": None}
        if L > q:  # part of the context is already in the cache (prefix hit / chunked prefill / spec verify)
            pos = torch.arange(L)
            bt = torch.tensor(meta.block_tables_cpu[i][: (L + bs - 1) // bs], dtype=torch.long)
            entry["slots"] = (bt[pos // bs] * bs + pos % bs).to(device)
            qpos = torch.arange(L - q, L)
            entry["mask"] = (torch.arange(L)[None, :] <= qpos[:, None]).to(device)  # [q, L]
        plan["prefill"].append(entry)
    meta._torch_plan = plan
    return plan


def torch_paged_attention(q, k, v, k_cache, v_cache, meta: AttentionMetadata, scale: float):
    """Reference implementation on top of torch SDPA. q: [T, nh, hd]; k, v: [T, nkv, hd]."""
    T, nh, hd = q.shape
    nkv = k_cache.shape[2]
    out = torch.empty_like(q)
    plan = _torch_plan(meta, q.device)
    k_flat = k_cache.view(-1, nkv, hd)
    v_flat = v_cache.view(-1, nkv, hd)
    gqa = nh != nkv

    d = plan["decode"]
    if d is not None:
        qd = q.index_select(0, d["token_idx"]).unsqueeze(2)  # [Bd, nh, 1, hd]
        kd = k_flat[d["slots"]].transpose(1, 2)  # [Bd, nkv, L, hd]
        vd = v_flat[d["slots"]].transpose(1, 2)
        od = F.scaled_dot_product_attention(qd, kd, vd, attn_mask=d["mask"], scale=scale, enable_gqa=gqa)
        out.index_copy_(0, d["token_idx"], od.squeeze(2))

    for e in plan["prefill"]:
        s, t = e["start"], e["end"]
        qs = q[s:t].transpose(0, 1).unsqueeze(0)  # [1, nh, q, hd]
        if e["slots"] is None:  # fresh prefill: the new k/v are the whole context
            ks = k[s:t].transpose(0, 1).unsqueeze(0)
            vs = v[s:t].transpose(0, 1).unsqueeze(0)
            o = F.scaled_dot_product_attention(qs, ks, vs, is_causal=True, scale=scale, enable_gqa=gqa)
        else:
            ks = k_flat[e["slots"]].transpose(0, 1).unsqueeze(0)  # [1, nkv, L, hd]
            vs = v_flat[e["slots"]].transpose(0, 1).unsqueeze(0)
            o = F.scaled_dot_product_attention(qs, ks, vs, attn_mask=e["mask"], scale=scale, enable_gqa=gqa)
        out[s:t] = o.squeeze(0).transpose(0, 1)
    return out


# --------------------------------------------------------------------------- module
class PagedAttention(nn.Module):
    def __init__(self, num_heads: int, num_kv_heads: int, head_dim: int, backend: str = "torch"):
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.scale = 1.0 / math.sqrt(head_dim)
        self.backend = backend

    def forward(self, q, k, v, kv_cache, meta: AttentionMetadata):
        k_cache, v_cache = kv_cache
        write_kv_cache(k, v, k_cache, v_cache, meta.slot_mapping)
        if self.backend == "triton":
            from minivllm.kernels.paged_attention import paged_attention

            return paged_attention(q, k_cache, v_cache, meta, self.scale)
        return torch_paged_attention(q, k, v, k_cache, v_cache, meta, self.scale)
