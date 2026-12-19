"""Weight-only quantization: INT8 per-output-channel and INT4 group-wise (round-to-nearest).

Storage formats (weight W has shape [N=out_features, K=in_features]):

* INT8  : q int8 [N, K] (symmetric, range [-127, 127]) and scale fp32 [N].
          W ~= q * scale[:, None]
* INT4  : packed uint8 [N, K/2] (low nibble = even k, high nibble = odd k),
          scale fp32 [N, K/g] and integer zero point zero fp32 [N, K/g] in [0, 15].
          W ~= (q - zero) * scale    (per group of g consecutive input channels)

Matmul back-ends:
* CUDA: our own Triton kernels (`minivllm.kernels.quant_matmul`), which dequantize
  tiles in registers and never materialize the full-precision weight.
* CPU : PyTorch's packed CPU kernels (`_weight_int8pack_mm`, `_weight_int4pack_mm_for_cpu`).
* Fallback: dequantize then F.linear (always correct, used as the reference in tests).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


# ----------------------------------------------------------------------------- INT8
def quantize_int8(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    w32 = w.float()
    scale = w32.abs().amax(dim=1).clamp(min=1e-8) / 127.0
    q = torch.round(w32 / scale[:, None]).clamp(-127, 127).to(torch.int8)
    return q, scale


def dequantize_int8(q: torch.Tensor, scale: torch.Tensor, dtype=torch.float32) -> torch.Tensor:
    return (q.float() * scale[:, None]).to(dtype)


# ----------------------------------------------------------------------------- INT4
def quantize_int4(w: torch.Tensor, group_size: int = 128):
    n, k = w.shape
    if k % group_size != 0:
        raise ValueError(f"in_features={k} is not divisible by group_size={group_size}")
    wg = w.float().reshape(n, k // group_size, group_size)
    wmin = wg.amin(-1, keepdim=True).clamp(max=0.0)
    wmax = wg.amax(-1, keepdim=True).clamp(min=0.0)
    scale = ((wmax - wmin) / 15.0).clamp(min=1e-8)
    zero = torch.round(-wmin / scale).clamp(0, 15)
    q = torch.round(wg / scale + zero).clamp(0, 15).to(torch.uint8).reshape(n, k)
    packed = (q[:, 0::2] | (q[:, 1::2] << 4)).contiguous()
    return packed, scale.reshape(n, -1).contiguous(), zero.reshape(n, -1).contiguous()


def unpack_int4(packed: torch.Tensor) -> torch.Tensor:
    n, k2 = packed.shape
    q = torch.empty(n, k2 * 2, dtype=torch.uint8, device=packed.device)
    q[:, 0::2] = packed & 0xF
    q[:, 1::2] = packed >> 4
    return q


def dequantize_int4(packed, scale, zero, group_size, dtype=torch.float32) -> torch.Tensor:
    q = unpack_int4(packed).float()
    n, k = q.shape
    qg = q.reshape(n, k // group_size, group_size)
    w = (qg - zero[..., None]) * scale[..., None]
    return w.reshape(n, k).to(dtype)


# ----------------------------------------------------------------------------- modules
class QuantizedWeight:
    """Holds a quantized weight and dispatches the matmul to the best available kernel.

    backend: "triton" (CUDA, our kernels), "cpu" (PyTorch packed CPU kernels) or
    "reference" (dequantize + F.linear).
    """

    def __init__(self, weight: torch.Tensor, fmt: str, group_size: int = 128, backend: str = "auto"):
        self.fmt = fmt
        self.out_features, self.in_features = weight.shape
        self.device = weight.device
        if backend == "auto":
            backend = "triton" if weight.device.type == "cuda" else "cpu"
        self.backend = backend
        self.zero = None
        self.group_size = group_size
        self._dtype_cache: dict = {}
        if fmt == "int8":
            self.q, self.scale = quantize_int8(weight)
        elif fmt == "int4":
            gs = group_size
            while self.in_features % gs != 0:  # fall back to a smaller group if needed
                gs //= 2
            self.group_size = gs
            self.q, self.scale, self.zero = quantize_int4(weight, gs)
            if backend == "cpu":
                # torch's CPU int4 kernel computes W = (q - 8) * s + z with z in the float domain.
                # Ours is W = (q - zero) * s, so z = (8 - zero) * s. Keep only the CPU layout.
                q32 = unpack_int4(self.q).to(torch.int32)
                self.cpu_packed = torch._convert_weight_to_int4pack_for_cpu(q32, 2)
                self.cpu_sz = torch.stack(
                    [self.scale.t(), ((8.0 - self.zero) * self.scale).t()], dim=-1
                ).contiguous()
                self.q = self.scale = self.zero = None
        else:
            raise ValueError(f"unknown quantization format {fmt!r}")

    def nbytes(self) -> int:
        """Bytes held by this weight (for memory accounting)."""
        if self.q is None:
            return self.cpu_packed.numel() + self.cpu_sz.numel() * 4
        n = self.q.numel() * self.q.element_size() + self.scale.numel() * 4
        if self.zero is not None:
            n += self.zero.numel() * 4
        return n

    def dequantize(self, dtype=torch.float32) -> torch.Tensor:
        if self.fmt == "int8":
            return dequantize_int8(self.q, self.scale, dtype)
        if self.q is None:  # CPU layout: recover W exactly by multiplying with the identity
            eye = torch.eye(self.in_features, dtype=torch.float32)
            wt = torch._weight_int4pack_mm_for_cpu(eye, self.cpu_packed, self.group_size, self.cpu_sz)
            return wt.t().contiguous().to(dtype)
        return dequantize_int4(self.q, self.scale, self.zero, self.group_size, dtype)

    def embed(self, ids: torch.Tensor, dtype) -> torch.Tensor:
        """Row lookup (INT8 only): used when this weight doubles as an embedding table."""
        assert self.fmt == "int8"
        return self.q.index_select(0, ids).to(dtype) * self._for_dtype(self.scale, dtype).index_select(0, ids)[:, None]

    def _for_dtype(self, t: torch.Tensor, dtype) -> torch.Tensor:
        key = (id(t), dtype)
        if key not in self._dtype_cache:
            self._dtype_cache[key] = t.to(dtype)
        return self._dtype_cache[key]

    def matmul(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        x2 = x.reshape(-1, shape[-1]).contiguous()
        if self.backend == "triton":
            from minivllm.kernels.quant_matmul import w4a16_matmul, w8a16_matmul

            if self.fmt == "int8":
                y = w8a16_matmul(x2, self.q, self.scale)
            else:
                y = w4a16_matmul(x2, self.q, self.scale, self.zero, self.group_size)
        elif self.backend == "cpu":
            if self.fmt == "int8":
                y = torch._weight_int8pack_mm(x2, self.q, self._for_dtype(self.scale, x2.dtype))
            else:
                sz = self._for_dtype(self.cpu_sz, x2.dtype)
                y = torch._weight_int4pack_mm_for_cpu(x2, self.cpu_packed, self.group_size, sz)
        else:  # "reference"
            y = F.linear(x2, self.dequantize(x.dtype))
        return y.reshape(*shape[:-1], self.out_features)
