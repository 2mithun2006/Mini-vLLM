"""Triton kernels vs. PyTorch references (runs in the Triton interpreter on CPU)."""

import random

import pytest
import torch

from minivllm.layers.attention import AttentionMetadata, torch_paged_attention, write_kv_cache
from minivllm.layers.quant import dequantize_int4, dequantize_int8, quantize_int4, quantize_int8


def dense_reference(q, ks, vs, qlens, ctxs, scale):
    """Plain causal attention per sequence on contiguous K/V (no paging at all)."""
    outs, r = [], 0
    for i, (ql, c) in enumerate(zip(qlens, ctxs)):
        K, V = ks[i], vs[i]  # [L, nkv, hd]
        L = ql + c
        nh, nkv = q.shape[1], K.shape[1]
        Kr = K.repeat_interleave(nh // nkv, 1)
        Vr = V.repeat_interleave(nh // nkv, 1)
        s = torch.einsum("qhd,khd->hqk", q[r : r + ql].float(), Kr.float()) * scale
        qpos = torch.arange(c, L)[:, None]
        s = s.masked_fill(torch.arange(L)[None, :] > qpos, float("-inf"))
        outs.append(torch.einsum("hqk,khd->qhd", s.softmax(-1), Vr.float()))
        r += ql
    return torch.cat(outs)


def build(qlens, ctxs, nh, nkv, hd, bs, block_m, dtype, seed):
    rng = random.Random(seed)
    torch.manual_seed(seed)
    total_blocks = sum(-(-(q + c) // bs) for q, c in zip(qlens, ctxs)) + 4
    pool = list(range(1, total_blocks))
    rng.shuffle(pool)
    tables, ks, vs, slots = [], [], [], []
    kc = torch.zeros(total_blocks, bs, nkv, hd, dtype=dtype)
    vc = torch.zeros_like(kc)
    for q, c in zip(qlens, ctxs):
        nb = -(-(q + c) // bs)
        t = [pool.pop() for _ in range(nb)]
        tables.append(t)
        K = torch.randn(q + c, nkv, hd, dtype=dtype)
        V = torch.randn(q + c, nkv, hd, dtype=dtype)
        ks.append(K)
        vs.append(V)
        # the cached context is already in the cache; the new tokens get written by the kernel wrapper
        for p in range(c):
            kc[t[p // bs], p % bs] = K[p]
            vc[t[p // bs], p % bs] = V[p]
        slots += [t[p // bs] * bs + p % bs for p in range(c, c + q)]
    seq_lens = [q + c for q, c in zip(qlens, ctxs)]
    qsl = [0]
    for q in qlens:
        qsl.append(qsl[-1] + q)
    mb = max(len(t) for t in tables)
    meta = AttentionMetadata(
        slot_mapping=torch.tensor(slots), query_start_loc=torch.tensor(qsl, dtype=torch.int32),
        seq_lens=torch.tensor(seq_lens, dtype=torch.int32),
        block_tables=torch.tensor([t + [0] * (mb - len(t)) for t in tables], dtype=torch.int32),
        query_lens_cpu=qlens, seq_lens_cpu=seq_lens, block_tables_cpu=tables, block_size=bs,
        max_query_len=max(qlens), max_seq_len=max(seq_lens),
    )
    g = nh // nkv
    bq = max(1, block_m // g)
    ts, tq = [], []
    for i, q in enumerate(qlens):
        for s in range(0, q, bq):
            ts.append(i)
            tq.append(s)
    meta.tile_seq, meta.tile_qstart = torch.tensor(ts, dtype=torch.int32), torch.tensor(tq, dtype=torch.int32)
    meta.block_q, meta.block_m = bq, block_m
    q = torch.randn(sum(qlens), nh, hd, dtype=dtype)
    knew = torch.cat([K[c:] for K, c in zip(ks, ctxs)])
    vnew = torch.cat([V[c:] for V, c in zip(vs, ctxs)])
    write_kv_cache(knew, vnew, kc, vc, meta.slot_mapping)
    return q, knew, vnew, kc, vc, meta, ks, vs


CASES = [
    # (qlens, ctxs, nh, nkv, hd, block_size, block_m)
    ([1, 1, 1, 1], [5, 40, 17, 64], 14, 2, 64, 16, 16),  # pure decode, GQA 7:1 (Qwen2.5-0.5B)
    ([7, 33, 1], [0, 20, 64], 14, 2, 64, 16, 128),  # mixed prefill / chunked / decode
    ([5, 1, 12], [3, 0, 30], 9, 3, 64, 8, 128),  # SmolLM2 shapes, block size 8
    ([1, 2, 5], [100, 3, 0], 16, 8, 128, 16, 16),  # Qwen3 shapes, head_dim 128
    ([40], [50], 4, 4, 64, 32, 128),  # MHA, block size 32
    ([5, 5], [11, 0], 14, 2, 64, 16, 128),  # speculative verification-like segments
]


@pytest.mark.parametrize("case", CASES)
def test_torch_paged_attention_matches_dense(case):
    qlens, ctxs, nh, nkv, hd, bs, bm = case
    q, k, v, kc, vc, meta, ks, vs = build(qlens, ctxs, nh, nkv, hd, bs, bm, torch.float32, 0)
    out = torch_paged_attention(q, k, v, kc, vc, meta, hd**-0.5)
    ref = dense_reference(q, ks, vs, qlens, ctxs, hd**-0.5)
    torch.testing.assert_close(out, ref, atol=2e-5, rtol=1e-4)


@pytest.mark.parametrize("case", CASES)
def test_triton_paged_attention_matches_dense(case):
    from minivllm.kernels.paged_attention import paged_attention

    qlens, ctxs, nh, nkv, hd, bs, bm = case
    q, k, v, kc, vc, meta, ks, vs = build(qlens, ctxs, nh, nkv, hd, bs, bm, torch.float32, 1)
    out = paged_attention(q, kc, vc, meta, hd**-0.5)
    ref = dense_reference(q, ks, vs, qlens, ctxs, hd**-0.5)
    torch.testing.assert_close(out, ref, atol=2e-5, rtol=1e-4)


def test_triton_attention_accepts_strided_q():
    """q is a view into the fused QKV projection output, not a contiguous tensor."""
    from minivllm.kernels.paged_attention import paged_attention

    qlens, ctxs, nh, nkv, hd, bs, bm = CASES[1]
    q, k, v, kc, vc, meta, ks, vs = build(qlens, ctxs, nh, nkv, hd, bs, bm, torch.float32, 2)
    wide = torch.zeros(q.shape[0], (nh + 2 * nkv) * hd)
    wide[:, : nh * hd] = q.reshape(q.shape[0], -1)
    qv = wide[:, : nh * hd].view(q.shape[0], nh, hd)
    assert not qv.is_contiguous()
    torch.testing.assert_close(paged_attention(qv, kc, vc, meta, hd**-0.5), paged_attention(q, kc, vc, meta, hd**-0.5))


@pytest.mark.parametrize("M,N,K", [(1, 96, 256), (5, 130, 512), (40, 64, 384), (70, 200, 256)])
def test_w8a16_triton_matches_reference(M, N, K):
    from minivllm.kernels.quant_matmul import w8a16_matmul

    torch.manual_seed(M)
    x, w = torch.randn(M, K), torch.randn(N, K)
    q, s = quantize_int8(w)
    torch.testing.assert_close(w8a16_matmul(x, q, s), x @ dequantize_int8(q, s).T, atol=1e-3, rtol=1e-4)


@pytest.mark.parametrize("M,N,K,gs", [(1, 96, 256, 128), (5, 130, 512, 64), (40, 64, 384, 128), (70, 200, 256, 32)])
def test_w4a16_triton_matches_reference(M, N, K, gs):
    from minivllm.kernels.quant_matmul import w4a16_matmul

    torch.manual_seed(M)
    x, w = torch.randn(M, K), torch.randn(N, K)
    p, s, z = quantize_int4(w, gs)
    torch.testing.assert_close(w4a16_matmul(x, p, s, z, gs), x @ dequantize_int4(p, s, z, gs).T, atol=1e-3, rtol=1e-4)


@pytest.mark.parametrize("bounds,rank,R", [((), 8, 8), ((48, 64), 4, 8), ((40,), 16, 16)])
def test_lora_kernels_match_reference(bounds, rank, R):
    """Per-token multi-LoRA: rows use different adapters (or none), fused sub-projections split the output."""
    from minivllm.kernels.lora import lora_expand, lora_shrink

    torch.manual_seed(0)
    T, K, L, N = 11, 96, 3, 80
    nsub = len(bounds) + 1
    x = torch.randn(T, K)
    A = torch.randn(L, nsub * R, K) * 0.1
    B = torch.randn(L, N, R) * 0.1
    A.view(L, nsub, R, K)[:, :, rank:] = 0  # adapters with rank < R are zero-padded
    B[:, :, rank:] = 0
    y0 = torch.randn(T, N)
    rows = [0, 2, 3, 4, 7, 8, 10]  # rows 1, 5, 6, 9 are base-model rows and must not change
    slots = [2, 0, 0, 1, 2, 2, 1]
    tok = torch.tensor(rows, dtype=torch.int32)
    sl = torch.tensor(slots, dtype=torch.int32)
    v = lora_shrink(x, A, tok, sl)
    y = lora_expand(v, B, tok, sl, y0.clone(), R, bounds)
    ref = y0.clone()
    edges = [0, *bounds, N]
    for t, s in zip(rows, slots):
        for j in range(nsub):
            lo, hi = edges[j], edges[j + 1]
            ref[t, lo:hi] += B[s, lo:hi] @ (A[s, j * R : (j + 1) * R] @ x[t])
    torch.testing.assert_close(y, ref, atol=1e-4, rtol=1e-4)
