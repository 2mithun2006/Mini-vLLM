"""Unified paged attention kernel in Triton (prefill, chunked prefill, decode, spec-verify).

Grid: (num_tiles, num_kv_heads). A tile is BLOCK_Q consecutive query tokens of one
sequence. Because of grouped-query attention, the GROUP query heads that share a KV
head are processed together: the tile's rows are (token, head-in-group) pairs, so one
K/V load from the paged cache is reused by BLOCK_Q * GROUP query rows. For decode
(1 token per sequence) that turns GROUP matrix-vector products into one small GEMM.

The kernel walks the sequence's KV positions in chunks of BLOCK_N, translating each
position to (physical block, offset) through the block table, and keeps a running
(online) softmax in fp32 like FlashAttention. Query token t of a sequence with
`seq_len` total tokens and `q_len` new tokens sits at absolute position
seq_len - q_len + t and attends to KV positions <= that position.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _paged_attn_kernel(
    Q, K_cache, V_cache, O,
    block_tables, seq_lens, query_start_loc, tile_seq, tile_qstart,
    scale,
    stride_qt, stride_qh,
    stride_kb, stride_ks, stride_kh,
    stride_vb, stride_vs, stride_vh,
    stride_ot, stride_oh,
    stride_bt,
    KV_BLOCK_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HEAD_DIM_P: tl.constexpr,
    GROUP: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    DOT_PRECISION: tl.constexpr,
):
    tile = tl.program_id(0)
    kv_head = tl.program_id(1)
    seq = tl.load(tile_seq + tile)
    q_tile_start = tl.load(tile_qstart + tile)
    q_start = tl.load(query_start_loc + seq)
    q_len = tl.load(query_start_loc + seq + 1) - q_start
    seq_len = tl.load(seq_lens + seq)
    ctx_start = seq_len - q_len

    offs_m = tl.arange(0, BLOCK_M)
    q_tok = q_tile_start + offs_m // GROUP
    q_head = kv_head * GROUP + offs_m % GROUP
    m_valid = (offs_m < BLOCK_Q * GROUP) & (q_tok < q_len)
    offs_d = tl.arange(0, HEAD_DIM_P)
    d_valid = offs_d < HEAD_DIM

    q_ptrs = Q + (q_start + q_tok)[:, None] * stride_qt + q_head[:, None] * stride_qh + offs_d[None, :]
    q = tl.load(q_ptrs, mask=m_valid[:, None] & d_valid[None, :], other=0.0)
    q_pos = ctx_start + q_tok

    last_tok = tl.minimum(q_tile_start + BLOCK_Q, q_len) - 1
    kv_end = ctx_start + last_tok + 1  # this tile never needs KV beyond here (causal)

    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM_P], tl.float32)
    offs_n = tl.arange(0, BLOCK_N)
    bt_row = block_tables + seq * stride_bt

    for start_n in range(0, kv_end, BLOCK_N):
        kv_pos = start_n + offs_n
        n_valid = kv_pos < kv_end
        blk = tl.load(bt_row + kv_pos // KV_BLOCK_SIZE, mask=n_valid, other=0).to(tl.int64)
        off = kv_pos % KV_BLOCK_SIZE
        k_ptrs = K_cache + blk[None, :] * stride_kb + off[None, :] * stride_ks + kv_head * stride_kh + offs_d[:, None]
        k = tl.load(k_ptrs, mask=n_valid[None, :] & d_valid[:, None], other=0.0)  # [D, N]
        s = tl.dot(q, k, input_precision=DOT_PRECISION) * scale  # [M, N] fp32
        keep = (kv_pos[None, :] <= q_pos[:, None]) & n_valid[None, :]
        s = tl.where(keep, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        p = tl.exp(s - m_safe[:, None])
        alpha = tl.exp(m_i - m_safe)
        l_i = l_i * alpha + tl.sum(p, 1)
        v_ptrs = V_cache + blk[:, None] * stride_vb + off[:, None] * stride_vs + kv_head * stride_vh + offs_d[None, :]
        v = tl.load(v_ptrs, mask=n_valid[:, None] & d_valid[None, :], other=0.0)  # [N, D]
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, input_precision=DOT_PRECISION)
        m_i = m_new

    l_safe = tl.where(l_i == 0.0, 1.0, l_i)
    acc = acc / l_safe[:, None]
    o_ptrs = O + (q_start + q_tok)[:, None] * stride_ot + q_head[:, None] * stride_oh + offs_d[None, :]
    tl.store(o_ptrs, acc.to(O.dtype.element_ty), mask=m_valid[:, None] & d_valid[None, :])


def dot_precision(dtype: torch.dtype) -> str:
    """float32 runs stay exact ("ieee"): Triton would otherwise use TF32 on Ampere and newer GPUs."""
    return "ieee" if dtype == torch.float32 else "tf32"


def paged_attention(q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, meta, scale: float) -> torch.Tensor:
    """q: [T, nh, hd] (may be a strided view); caches: [num_blocks, block_size, nkv, hd]."""
    T, nh, hd = q.shape
    nkv = k_cache.shape[2]
    group = nh // nkv
    out = torch.empty((T, nh, hd), dtype=q.dtype, device=q.device)
    assert q.stride(2) == 1 and k_cache.stride(3) == 1 and v_cache.stride(3) == 1
    num_tiles = meta.tile_seq.shape[0]
    block_m = meta.block_m
    block_q = meta.block_q
    block_n = 64 if block_m <= 64 else 32
    grid = (num_tiles, nkv)
    _paged_attn_kernel[grid](
        q, k_cache, v_cache, out,
        meta.block_tables, meta.seq_lens, meta.query_start_loc, meta.tile_seq, meta.tile_qstart,
        scale,
        q.stride(0), q.stride(1),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
        out.stride(0), out.stride(1),
        meta.block_tables.stride(0),
        KV_BLOCK_SIZE=k_cache.shape[1],
        HEAD_DIM=hd,
        HEAD_DIM_P=triton.next_power_of_2(hd),
        GROUP=group,
        BLOCK_Q=block_q,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        DOT_PRECISION=dot_precision(q.dtype),
        num_warps=4 if block_m <= 64 else 8,
        num_stages=2,
    )
    return out
