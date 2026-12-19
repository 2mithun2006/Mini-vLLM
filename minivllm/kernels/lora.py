"""Batched multi-LoRA kernels (BGMV-style): every token row may use a different adapter.

    shrink:  v[i, :]       = A[slot[i]] @ x[tok[i], :]                       A: [L, NR, K]  v: [n, NR] fp32
    expand:  y[tok[i], o] += sum_r B[slot[i], o, r] * v[i, sub(o) * R + r]   B: [L, N, R]

`tok` lists the rows of the flattened batch that use an adapter (base-model rows are not
touched at all) and `slot` their adapter ids, so the cost does not grow with the number of
distinct adapters in the batch: one launch per kernel per layer, whether the batch holds
1 adapter or 50. Fused layers (q/k/v, gate/up) keep one A for all their sub-projections
(NR = n_sub * R); `sub(o)` is the sub-projection that output column o belongs to, read from
the split boundaries b1 <= b2.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _shrink_kernel(X, A, TOK, SLOT, V, K, NR, stride_x, stride_al, stride_ar, stride_v,
                   BLOCK_R: tl.constexpr, BLOCK_K: tl.constexpr):
    i = tl.program_id(0)
    t = tl.load(TOK + i).to(tl.int64)
    s = tl.load(SLOT + i).to(tl.int64)
    rr = tl.arange(0, BLOCK_R)
    acc = tl.zeros([BLOCK_R], dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        kk = k0 + tl.arange(0, BLOCK_K)
        km = kk < K
        x = tl.load(X + t * stride_x + kk, mask=km, other=0.0).to(tl.float32)
        a = tl.load(A + s * stride_al + rr[:, None] * stride_ar + kk[None, :],
                    mask=(rr[:, None] < NR) & km[None, :], other=0.0).to(tl.float32)
        acc += tl.sum(a * x[None, :], axis=1)
    tl.store(V + i * stride_v + rr, acc, mask=rr < NR)


@triton.jit
def _expand_kernel(V, B, TOK, SLOT, Y, N, R, b1, b2, stride_v, stride_bl, stride_bn, stride_y,
                   BLOCK_N: tl.constexpr, BLOCK_R: tl.constexpr):
    i = tl.program_id(0)
    pn = tl.program_id(1)
    t = tl.load(TOK + i).to(tl.int64)
    s = tl.load(SLOT + i).to(tl.int64)
    nn = pn * BLOCK_N + tl.arange(0, BLOCK_N)
    rr = tl.arange(0, BLOCK_R)
    nm = nn < N
    m2 = nm[:, None] & (rr[None, :] < R)
    sub = (nn >= b1).to(tl.int32) + (nn >= b2).to(tl.int32)  # which sub-projection each column is in
    v = tl.load(V + i * stride_v + sub[:, None] * R + rr[None, :], mask=m2, other=0.0)
    b = tl.load(B + s * stride_bl + nn[:, None] * stride_bn + rr[None, :], mask=m2, other=0.0).to(tl.float32)
    delta = tl.sum(b * v, axis=1)
    yp = Y + t * stride_y + nn
    y = tl.load(yp, mask=nm, other=0.0)
    tl.store(yp, (y.to(tl.float32) + delta).to(y.dtype), mask=nm)


def lora_shrink(x: torch.Tensor, A: torch.Tensor, tok: torch.Tensor, slot: torch.Tensor) -> torch.Tensor:
    """x [T, K], A [L, NR, K], tok/slot int32 [n] -> v [n, NR] float32."""
    assert x.stride(1) == 1 and A.stride(2) == 1
    n = tok.numel()
    nr, k = A.shape[1], A.shape[2]
    v = torch.empty(n, nr, device=x.device, dtype=torch.float32)
    if n == 0:
        return v
    block_r = max(16, triton.next_power_of_2(nr))
    block_k = max(16, min(256, 8192 // block_r))
    _shrink_kernel[(n,)](x, A, tok, slot, v, k, nr, x.stride(0), A.stride(0), A.stride(1), v.stride(0),
                         BLOCK_R=block_r, BLOCK_K=block_k)
    return v


def lora_expand(v: torch.Tensor, B: torch.Tensor, tok: torch.Tensor, slot: torch.Tensor, y: torch.Tensor, rank: int,
                bounds: tuple[int, ...] = ()) -> torch.Tensor:
    """In place: y[tok[i], o] += B[slot[i], o, :rank] . v[i, sub(o)*rank : (sub(o)+1)*rank]. bounds: split starts."""
    assert y.stride(1) == 1 and B.stride(2) == 1 and v.stride(1) == 1
    n = tok.numel()
    if n == 0:
        return y
    N = B.shape[1]
    b1, b2 = (list(bounds) + [N, N])[:2]
    block_r = max(16, triton.next_power_of_2(rank))
    block_n = 64
    _expand_kernel[(n, triton.cdiv(N, block_n))](v, B, tok, slot, y, N, rank, b1, b2, v.stride(0), B.stride(0), B.stride(1),
                                                 y.stride(0), BLOCK_N=block_n, BLOCK_R=block_r)
    return y
