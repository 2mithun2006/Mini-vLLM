"""A tiny harness to drive `ModelRunner` by hand with explicit block tables."""

from __future__ import annotations

import torch

from minivllm.config import EngineConfig, ModelConfig
from minivllm.model_runner import ModelRunner, Segment


class PagedHarness:
    def __init__(self, path: str, device, dtype, backend: str = "torch", num_blocks: int = 512, block_size: int = 16, quantization=None):
        cfg = EngineConfig(model=path, attention_backend=backend, use_cuda_graph=False, block_size=block_size,
                           quantization=quantization)
        self.mc = ModelConfig.from_pretrained(path)
        self.runner = ModelRunner(self.mc, cfg, device, dtype, max_model_len=2048)
        self.runner.allocate_kv_cache(num_blocks)
        self.block_size = block_size
        self.free = list(range(num_blocks - 1, 0, -1))  # block 0 is the null block
        # Hand out blocks in a scrambled order so tests prove we never assume contiguity.
        g = torch.Generator().manual_seed(0)
        perm = torch.randperm(len(self.free), generator=g).tolist()
        self.free = [self.free[i] for i in perm]
        self.tables: dict[int, list[int]] = {}
        self.lens: dict[int, int] = {}

    def _ensure(self, sid: int, n: int):
        t = self.tables.setdefault(sid, [])
        while len(t) * self.block_size < n:
            t.append(self.free.pop())

    def step(self, feeds: dict[int, list[int]], num_logits: dict[int, int] | None = None) -> dict[int, torch.Tensor]:
        """feeds: seq id -> new tokens. Returns seq id -> logits [num_logits, V] (float32)."""
        segs, order = [], []
        for sid, toks in feeds.items():
            start = self.lens.get(sid, 0)
            self._ensure(sid, start + len(toks))
            k = (num_logits or {}).get(sid, len(toks))
            segs.append(Segment(list(toks), start, self.tables[sid], k))
            order.append((sid, k))
            self.lens[sid] = start + len(toks)
        logits = self.runner.execute(segs, use_graph=False)
        out, r = {}, 0
        for sid, k in order:
            out[sid] = logits[r : r + k]
            r += k
        return out
