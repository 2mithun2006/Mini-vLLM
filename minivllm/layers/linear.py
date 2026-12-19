from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from minivllm.layers.quant import QuantizedWeight


class Linear(nn.Module):
    """y = x W^T + b, where W is either a dense tensor or a `QuantizedWeight`.

    `lora` (optional) is a `minivllm.layers.lora.LoRASlot`-like object with an
    `apply(x, y)` method that adds the per-token low-rank update in place.
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features), requires_grad=False)
        self.bias = nn.Parameter(torch.zeros(out_features), requires_grad=False) if bias else None
        self.qweight: QuantizedWeight | None = None
        self.lora = None

    def quantize_(self, fmt: str, group_size: int = 128, backend: str = "auto") -> None:
        self.qweight = QuantizedWeight(self.weight.data, fmt, group_size, backend)
        # Drop the dense weight so memory really goes down.
        self.weight = None  # type: ignore[assignment]

    def weight_nbytes(self) -> int:
        n = self.qweight.nbytes() if self.qweight is not None else self.weight.numel() * self.weight.element_size()
        if self.bias is not None:
            n += self.bias.numel() * self.bias.element_size()
        return n

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.qweight is None:
            y = F.linear(x, self.weight, self.bias)
        else:
            y = self.qweight.matmul(x)
            if self.bias is not None:
                y = y + self.bias
        if self.lora is not None:
            y = self.lora.apply(x, y)
        return y

    def extra_repr(self) -> str:
        q = f", quant={self.qweight.fmt}" if self.qweight is not None else ""
        return f"in={self.in_features}, out={self.out_features}, bias={self.bias is not None}{q}"
