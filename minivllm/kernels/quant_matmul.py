"""Weight-only quantized GEMMs in Triton: Y[M, N] = X[M, K] @ dequant(W)^T.

The weight tile is dequantized in registers right before `tl.dot`, so the full
precision weight never exists in memory. Decoding is memory-bound, so reading 1 byte
(INT8) or 0.5 byte (INT4) per weight instead of 2 is where the speed-up comes from.

INT4 packing: byte j of a row holds k = 2j (low nibble) and k = 2j + 1 (high nibble).
Instead of interleaving the unpacked nibbles we split X into its even and odd columns
and do two dots: X[:, even] @ W_lo + X[:, odd] @ W_hi.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from minivllm.kernels.paged_attention import dot_precision


@triton.jit
def _w8a16_kernel(
    X, W, S, Y, M, N, K,
    stride_xm, stride_wn, stride_ym,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, DOT_PRECISION: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    m_mask = offs_m < M
    n_mask = offs_n < N
    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        kk = k0 + offs_k
        k_mask = kk < K
        x = tl.load(X + offs_m[:, None] * stride_xm + kk[None, :], mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        w = tl.load(W + offs_n[None, :] * stride_wn + kk[:, None], mask=n_mask[None, :] & k_mask[:, None], other=0)
        acc += tl.dot(x, w.to(x.dtype), input_precision=DOT_PRECISION)
    s = tl.load(S + offs_n, mask=n_mask, other=0.0)
    y = acc * s[None, :]
    tl.store(Y + offs_m[:, None] * stride_ym + offs_n[None, :], y.to(Y.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _w4a16_kernel(
    X, W, S, Z, Y, M, N, K,
    stride_xm, stride_wn, stride_sn, stride_ym,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, DOT_PRECISION: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_h = tl.arange(0, BLOCK_K // 2)
    m_mask = offs_m < M
    n_mask = offs_n < N
    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        kb = k0 // 2 + offs_h  # packed byte index
        kb_mask = kb < K // 2
        w = tl.load(W + offs_n[None, :] * stride_wn + kb[:, None], mask=n_mask[None, :] & kb_mask[:, None], other=0)
        g = k0 // GROUP_SIZE
        s = tl.load(S + offs_n * stride_sn + g, mask=n_mask, other=0.0)
        z = tl.load(Z + offs_n * stride_sn + g, mask=n_mask, other=0.0)
        lo = (w & 0xF).to(tl.float32)
        hi = ((w >> 4) & 0xF).to(tl.float32)
        x_even = tl.load(X + offs_m[:, None] * stride_xm + (2 * kb)[None, :], mask=m_mask[:, None] & kb_mask[None, :], other=0.0)
        x_odd = tl.load(X + offs_m[:, None] * stride_xm + (2 * kb + 1)[None, :], mask=m_mask[:, None] & kb_mask[None, :], other=0.0)
        w_lo = ((lo - z[None, :]) * s[None, :]).to(x_even.dtype)
        w_hi = ((hi - z[None, :]) * s[None, :]).to(x_even.dtype)
        acc += tl.dot(x_even, w_lo, input_precision=DOT_PRECISION)
        acc += tl.dot(x_odd, w_hi, input_precision=DOT_PRECISION)
    tl.store(Y + offs_m[:, None] * stride_ym + offs_n[None, :], acc.to(Y.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])


def _tiles(M: int):
    if M <= 16:
        return 16, 64
    if M <= 32:
        return 32, 64
    if M <= 64:
        return 64, 64
    return 64, 128


def w8a16_matmul(x: torch.Tensor, q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    M, K = x.shape
    N = q.shape[0]
    x = x.contiguous()
    y = torch.empty((M, N), dtype=x.dtype, device=x.device)
    bm, bn = _tiles(M)
    bk = 64 if M > 64 else 128
    grid = (triton.cdiv(M, bm), triton.cdiv(N, bn))
    _w8a16_kernel[grid](x, q, scale, y, M, N, K, x.stride(0), q.stride(0), y.stride(0), BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk,
                         DOT_PRECISION=dot_precision(x.dtype), num_warps=4)
    return y


def w4a16_matmul(x: torch.Tensor, packed: torch.Tensor, scale: torch.Tensor, zero: torch.Tensor, group_size: int) -> torch.Tensor:
    M, K = x.shape
    N = packed.shape[0]
    assert packed.shape[1] * 2 == K
    x = x.contiguous()
    y = torch.empty((M, N), dtype=x.dtype, device=x.device)
    bm, bn = _tiles(M)
    bk = min(group_size, 128 if M <= 64 else 64)
    assert group_size % bk == 0 and bk >= 32
    grid = (triton.cdiv(M, bm), triton.cdiv(N, bn))
    _w4a16_kernel[grid](
        x, packed, scale, zero, y, M, N, K,
        x.stride(0), packed.stride(0), scale.stride(0), y.stride(0),
        GROUP_SIZE=group_size, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, DOT_PRECISION=dot_precision(x.dtype), num_warps=4,
    )
    return y
