"""Turns a list of scheduled segments into one flattened forward pass.

A *segment* is "feed these tokens of one sequence, starting at this position, using
this block table, and give me logits for the last `num_logits` of them". Prefill
chunks, decodes, speculative verification and draft steps are all segments, which is
what lets one forward pass mix them freely (continuous batching).

On CUDA, decode-only batches are replayed from captured CUDA graphs (one per padded
batch size), which removes the per-kernel launch overhead that dominates small models.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import numpy as np
import torch

from minivllm.config import EngineConfig, ModelConfig
from minivllm.layers.attention import AttentionMetadata
from minivllm.models.loader import load_model

log = logging.getLogger("minivllm")


@dataclass
class Segment:
    token_ids: list[int]
    start_pos: int
    block_table: list[int]
    num_logits: int = 1  # logits for the last `num_logits` tokens (0 = none)
    lora_id: int | None = None


def _cdiv(a, b):
    return -(-a // b)


def _next_pow2(x: int) -> int:
    return 1 << (x - 1).bit_length()


class ModelRunner:
    def __init__(self, model_cfg: ModelConfig, cfg: EngineConfig, device: torch.device, dtype: torch.dtype, max_model_len: int):
        self.model_cfg = model_cfg
        self.cfg = cfg
        self.device = device
        self.dtype = dtype
        self.block_size = cfg.block_size
        self.max_model_len = max_model_len
        backend = cfg.attention_backend
        if backend == "auto":
            backend = "triton" if device.type == "cuda" else "torch"
        self.attn_backend = backend
        t0 = time.perf_counter()
        self.model = load_model(model_cfg, device, dtype, backend, max_positions=max_model_len + 64)
        if cfg.quantization:
            self.quantize(cfg.quantization, cfg.quant_group_size)
        self.load_time = time.perf_counter() - t0
        self.kv_caches: list[tuple[torch.Tensor, torch.Tensor]] = []
        self.num_blocks = 0
        self.graphs: dict[int, tuple] = {}
        self.lora_manager = None
        g = model_cfg.num_heads // model_cfg.num_kv_heads
        self.decode_block_m = max(16, _next_pow2(g))
        self.prefill_block_m = max(128, self.decode_block_m)

    # ------------------------------------------------------------------ setup
    def quantize(self, fmt: str, group_size: int) -> None:
        from minivllm.layers.linear import Linear

        backend = "triton" if self.device.type == "cuda" else "cpu"
        for name, mod in self.model.named_modules():
            if isinstance(mod, Linear) and name != "lm_head":
                mod.quantize_(fmt, group_size, backend)
        if self.cfg.extra.get("quantize_lm_head", True):
            self.model.quantize_embeddings_(backend)  # INT8 for the embedding / LM head in both modes
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def weight_bytes(self) -> int:
        from minivllm.layers.linear import Linear

        total = 0
        for mod in self.model.modules():
            if isinstance(mod, Linear):
                total += mod.weight_nbytes()
        for name, p in self.model.named_parameters():
            if "proj" not in name and not name.startswith("lm_head"):  # embeddings, norms
                total += p.numel() * p.element_size()
        if self.model.head_q is not None:
            total += self.model.head_q.nbytes()
        if self.model.embed_q is not None and self.model.embed_q is not self.model.head_q:
            total += self.model.embed_q.nbytes()
        return total

    def kv_bytes_per_block(self) -> int:
        return self.block_size * self.model_cfg.kv_bytes_per_token(self.dtype)

    @torch.inference_mode()
    def profile_peak_activation_bytes(self, num_tokens: int) -> int:
        """Run a dummy prefill of `num_tokens` tokens (one sequence per max_model_len chunk) and
        return the peak extra memory it needed (CUDA only)."""
        if self.device.type != "cuda":
            return 0
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        nb = _cdiv(min(num_tokens, self.max_model_len), self.block_size) + 1
        self.allocate_kv_cache(nb + 1)
        segs, left = [], num_tokens
        while left > 0:
            n = min(left, self.max_model_len)
            segs.append(Segment([0] * n, 0, list(range(1, _cdiv(n, self.block_size) + 1)), num_logits=1))
            left -= n
        self.execute(segs, use_graph=False)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - base
        self.kv_caches = []
        torch.cuda.empty_cache()
        return peak

    def allocate_kv_cache(self, num_blocks: int) -> None:
        c = self.model_cfg
        shape = (num_blocks, self.block_size, c.num_kv_heads, c.head_dim)
        self.kv_caches = [
            (torch.zeros(shape, dtype=self.dtype, device=self.device), torch.zeros(shape, dtype=self.dtype, device=self.device))
            for _ in range(c.num_layers)
        ]
        self.num_blocks = num_blocks

    # ------------------------------------------------------------------ batching
    def _build(self, segs: list[Segment]):
        bs = self.block_size
        qlens = [len(s.token_ids) for s in segs]
        seq_lens = [s.start_pos + q for s, q in zip(segs, qlens)]
        input_ids = np.fromiter((t for s in segs for t in s.token_ids), dtype=np.int64, count=sum(qlens))
        positions = np.concatenate([np.arange(s.start_pos, s.start_pos + q, dtype=np.int64) for s, q in zip(segs, qlens)])
        slot_parts = []
        for s, q in zip(segs, qlens):
            pos = np.arange(s.start_pos, s.start_pos + q)
            bt = np.asarray(s.block_table, dtype=np.int64)
            slot_parts.append(bt[pos // bs] * bs + pos % bs)
        slots = np.concatenate(slot_parts)
        qsl = np.zeros(len(segs) + 1, dtype=np.int64)
        np.cumsum(qlens, out=qsl[1:])
        max_blocks = max(_cdiv(L, bs) for L in seq_lens)
        bt = np.zeros((len(segs), max_blocks), dtype=np.int32)
        for i, s in enumerate(segs):
            n = min(len(s.block_table), max_blocks)
            bt[i, :n] = s.block_table[:n]
        logits_idx = np.concatenate(
            [np.arange(qsl[i + 1] - s.num_logits, qsl[i + 1]) for i, s in enumerate(segs) if s.num_logits > 0]
            or [np.zeros(0, dtype=np.int64)]
        )
        dev = self.device
        meta = AttentionMetadata(
            slot_mapping=torch.from_numpy(slots).to(dev, non_blocking=True),
            query_start_loc=torch.from_numpy(qsl.astype(np.int32)).to(dev, non_blocking=True),
            seq_lens=torch.tensor(seq_lens, dtype=torch.int32).to(dev, non_blocking=True),
            block_tables=torch.from_numpy(bt).to(dev, non_blocking=True),
            query_lens_cpu=qlens,
            seq_lens_cpu=seq_lens,
            block_tables_cpu=[s.block_table for s in segs],
            block_size=bs,
            max_query_len=max(qlens),
            max_seq_len=max(seq_lens),
        )
        if self.attn_backend == "triton":
            self._add_tiles(meta, qlens)
        return (
            torch.from_numpy(input_ids).to(dev, non_blocking=True),
            torch.from_numpy(positions).to(dev, non_blocking=True),
            meta,
            torch.from_numpy(logits_idx).to(dev, non_blocking=True),
        )

    def _add_tiles(self, meta: AttentionMetadata, qlens: list[int]) -> None:
        g = self.model_cfg.num_heads // self.model_cfg.num_kv_heads
        block_m = self.decode_block_m if meta.max_query_len == 1 else self.prefill_block_m
        block_q = max(1, block_m // g)
        tile_seq, tile_q = [], []
        for i, q in enumerate(qlens):
            for t in range(0, q, block_q):
                tile_seq.append(i)
                tile_q.append(t)
        meta.tile_seq = torch.tensor(tile_seq, dtype=torch.int32).to(self.device, non_blocking=True)
        meta.tile_qstart = torch.tensor(tile_q, dtype=torch.int32).to(self.device, non_blocking=True)
        meta.block_q = block_q
        meta.block_m = block_m

    # ------------------------------------------------------------------ execution
    @torch.inference_mode()
    def execute(self, segs: list[Segment], use_graph: bool = True) -> torch.Tensor:
        """Run one forward pass; returns float32 logits for the requested rows, in segment order."""
        decode_only = all(len(s.token_ids) == 1 and s.num_logits == 1 for s in segs)
        no_lora = all(s.lora_id is None for s in segs)
        if use_graph and decode_only and no_lora and self.graphs and len(segs) <= self.max_graph_bs:
            return self._replay_graph(segs)
        input_ids, positions, meta, logits_idx = self._build(segs)
        if self.lora_manager is not None:
            self.lora_manager.set_batch(segs, self.device)
        hidden = self.model(input_ids, positions, self.kv_caches, meta)
        if logits_idx.numel() == 0:
            return torch.empty(0, self.model_cfg.vocab_size, device=self.device)
        return self.model.compute_logits(hidden.index_select(0, logits_idx)).float()

    # ------------------------------------------------------------------ CUDA graphs
    @property
    def max_graph_bs(self) -> int:
        return max(self.graphs) if self.graphs else 0

    @torch.inference_mode()
    def capture_cuda_graphs(self) -> None:
        if self.device.type != "cuda" or self.attn_backend != "triton":
            return
        max_bs = min(self.cfg.cuda_graph_max_bs, self.cfg.max_num_seqs)
        sizes = [b for b in [1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 160, 192, 256, 320, 384, 512] if b <= max_bs]
        if max_bs not in sizes:
            sizes.append(max_bs)
        if self.lora_manager is not None:
            self.lora_manager.clear()  # graphs are captured without adapters and only replayed for base-model batches
        max_blocks = _cdiv(self.max_model_len, self.block_size)
        dev = self.device
        n = max(sizes)
        st = {
            "input_ids": torch.zeros(n, dtype=torch.long, device=dev),
            "positions": torch.zeros(n, dtype=torch.long, device=dev),
            "slots": torch.zeros(n, dtype=torch.long, device=dev),
            "seq_lens": torch.ones(n, dtype=torch.int32, device=dev),
            "block_tables": torch.zeros(n, max_blocks, dtype=torch.int32, device=dev),
            "qsl": torch.arange(n + 1, dtype=torch.int32, device=dev),
            "tile_seq": torch.arange(n, dtype=torch.int32, device=dev),
            "tile_q": torch.zeros(n, dtype=torch.int32, device=dev),
        }
        g = self.model_cfg.num_heads // self.model_cfg.num_kv_heads
        block_m = self.decode_block_m
        self._static = st
        pool = None
        t0 = time.perf_counter()
        for bs in sorted(sizes, reverse=True):
            meta = AttentionMetadata(
                slot_mapping=st["slots"][:bs],
                query_start_loc=st["qsl"][: bs + 1],
                seq_lens=st["seq_lens"][:bs],
                block_tables=st["block_tables"][:bs],
                query_lens_cpu=[1] * bs,
                seq_lens_cpu=[1] * bs,
                block_tables_cpu=[[0]] * bs,
                block_size=self.block_size,
                max_query_len=1,
                max_seq_len=self.max_model_len,
                tile_seq=st["tile_seq"][:bs],
                tile_qstart=st["tile_q"][:bs],
                block_q=max(1, block_m // g),
                block_m=block_m,
            )
            for _ in range(2):  # warm up (compiles Triton kernels)
                self.model(st["input_ids"][:bs], st["positions"][:bs], self.kv_caches, meta)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=pool):
                out = self.model(st["input_ids"][:bs], st["positions"][:bs], self.kv_caches, meta)
            pool = graph.pool()
            self.graphs[bs] = (graph, out)
        torch.cuda.synchronize()
        log.info("captured %d CUDA graphs (bs<=%d) in %.1fs", len(self.graphs), max(sizes), time.perf_counter() - t0)

    def _replay_graph(self, segs: list[Segment]) -> torch.Tensor:
        b = len(segs)
        bs = min(s for s in self.graphs if s >= b)
        st = self._static
        blk = self.block_size
        ids = [s.token_ids[0] for s in segs]
        pos = [s.start_pos for s in segs]
        slots = [s.block_table[p // blk] * blk + p % blk for s, p in zip(segs, pos)]
        lens = [p + 1 for p in pos]
        pad = bs - b
        st["input_ids"][:bs].copy_(torch.tensor(ids + [0] * pad), non_blocking=True)
        st["positions"][:bs].copy_(torch.tensor(pos + [0] * pad), non_blocking=True)
        st["slots"][:bs].copy_(torch.tensor(slots + [0] * pad), non_blocking=True)
        st["seq_lens"][:bs].copy_(torch.tensor(lens + [1] * pad, dtype=torch.int32), non_blocking=True)
        nblk = max(_cdiv(L, blk) for L in lens)
        bt = np.zeros((bs, nblk), dtype=np.int32)
        for i, s in enumerate(segs):
            row = s.block_table[:nblk]
            bt[i, : len(row)] = row
        st["block_tables"][:bs, :nblk].copy_(torch.from_numpy(bt), non_blocking=True)
        graph, out = self.graphs[bs]
        graph.replay()
        return self.model.compute_logits(out[:b]).float()
