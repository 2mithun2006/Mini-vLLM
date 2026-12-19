"""Serving many LoRA fine-tunes from one base model in the same batch.

Each request may name a LoRA adapter. Adapter weights live in per-layer stacks indexed
by a slot id, so one batch can mix base-model requests with requests for dozens of
different adapters. For a linear layer W with adapter (A, B, scaling s):

    y = x W^T + s * (x A^T) B^T

The base matmul runs once for the whole batch; only the low-rank update depends on
the adapter:

* GPU: two Triton kernels per layer ("shrink" x->x A^T and "expand" v->v B^T), where
  every token row reads its own adapter's weights by slot id (kernels/lora.py). Cost
  does not depend on how many different adapters are in the batch.
* CPU / reference: a loop over the adapters present in the batch, each doing
  gather -> shrink -> expand -> scatter-add on just its tokens.

Our model fuses q/k/v and gate/up, so a fused layer keeps one stacked A for all its
sub-projections ([n_sub * R, in], one shrink) and one B [out_total, R] whose rows for
each sub-projection only see that sub-projection's slice of the shrink output.

Stacks are allocated up front (max_loras x max_rank) for the target modules, before the
KV cache is sized, so loading adapters later never runs the GPU out of memory.
Adapters are standard PEFT checkpoints (adapter_config.json + adapter_model.safetensors).
"""

from __future__ import annotations

import json
import math
import os

import torch

# PEFT module name -> (our fused module, index of the sub-projection inside it)
SUBMODULES = {
    "q_proj": ("self_attn.qkv_proj", 0),
    "k_proj": ("self_attn.qkv_proj", 1),
    "v_proj": ("self_attn.qkv_proj", 2),
    "o_proj": ("self_attn.o_proj", 0),
    "gate_proj": ("mlp.gate_up_proj", 0),
    "up_proj": ("mlp.gate_up_proj", 1),
    "down_proj": ("mlp.down_proj", 0),
}
ALL_TARGETS = tuple(SUBMODULES)


class LoRALayer:
    """Attached to a `Linear` as `.lora`; holds the adapter stacks for that layer."""

    def __init__(self, manager: "LoRAManager", in_features: int, splits: list[tuple[int, int]], max_loras: int, rank: int,
                 device, dtype):
        self.manager = manager
        self.splits = splits  # output column ranges of the sub-projections
        self.bounds = tuple(lo for lo, _ in splits[1:])  # where sub-projections 1, 2 start
        self.rank = rank
        n_out = splits[-1][1]
        self.A = torch.zeros(max_loras, len(splits) * rank, in_features, device=device, dtype=dtype)
        self.B = torch.zeros(max_loras, n_out, rank, device=device, dtype=dtype)
        self.active = [[False] * len(splits) for _ in range(max_loras)]  # sub-projections each adapter targets

    def nbytes(self) -> int:
        return self.A.numel() * self.A.element_size() + self.B.numel() * self.B.element_size()

    def apply(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        m = self.manager
        if m.num_lora_tokens == 0:
            return y
        if m.backend == "triton":
            from minivllm.kernels.lora import lora_expand, lora_shrink

            v = lora_shrink(x, self.A, m.tok, m.slot)
            return lora_expand(v, self.B, m.tok, m.slot, y, self.rank, self.bounds)
        r = self.rank
        for slot, idx in m.groups:
            subs = self.active[slot]
            if not any(subs):
                continue
            xs = x if idx is None else x.index_select(0, idx)
            v = xs @ self.A[slot].t()  # shrink: [t, n_sub * r]
            for j, (lo, hi) in enumerate(self.splits):
                if not subs[j]:
                    continue
                part = v[:, j * r : (j + 1) * r] @ self.B[slot, lo:hi].t()  # expand: [t, hi - lo]
                if idx is None:
                    y[:, lo:hi] += part
                else:
                    y[:, lo:hi].index_add_(0, idx, part)  # scatter-add into this adapter's rows
        return y


class LoRAManager:
    def __init__(self, model, max_loras: int, max_rank: int, device, dtype, target_modules=ALL_TARGETS,
                 backend: str = "auto"):
        self.model = model
        self.max_loras = max_loras
        self.max_rank = max_rank
        self.device = torch.device(device)
        self.dtype = dtype
        self.backend = ("triton" if self.device.type == "cuda" else "torch") if backend == "auto" else backend
        unknown = set(target_modules) - set(SUBMODULES)
        if unknown:
            raise ValueError(f"unsupported LoRA target modules {sorted(unknown)}; supported: {list(SUBMODULES)}")
        self.target_modules = tuple(target_modules)
        self.names: dict[str, int] = {}  # adapter name -> slot
        self.layers: dict[str, LoRALayer] = {}  # "layers.{i}.{module}" -> LoRALayer
        cfg = model.cfg
        q, kv, inter = cfg.num_heads * cfg.head_dim, cfg.num_kv_heads * cfg.head_dim, cfg.intermediate_size
        splits = {
            "self_attn.qkv_proj": [(0, q), (q, q + kv), (q + kv, q + 2 * kv)],
            "self_attn.o_proj": [(0, cfg.hidden_size)],
            "mlp.gate_up_proj": [(0, inter), (inter, 2 * inter)],
            "mlp.down_proj": [(0, cfg.hidden_size)],
        }
        fused = sorted({SUBMODULES[t][0] for t in self.target_modules})
        for i in range(cfg.num_layers):
            for module in fused:
                key = f"layers.{i}.{module}"
                lin = model.get_submodule(key)
                lin.lora = self.layers[key] = LoRALayer(self, lin.in_features, splits[module], max_loras, max_rank,
                                                        self.device, dtype)
        self.clear()

    def nbytes(self) -> int:
        return sum(ll.nbytes() for ll in self.layers.values())

    # ------------------------------------------------------------------ loading
    def load_adapter(self, name: str, path: str) -> int:
        from safetensors.torch import load_file

        from minivllm.config import resolve_model_path

        if name in self.names:
            return self.names[name]
        if len(self.names) >= self.max_loras:
            raise RuntimeError(f"all {self.max_loras} LoRA slots are in use")
        path = resolve_model_path(path)
        with open(os.path.join(path, "adapter_config.json")) as f:
            acfg = json.load(f)
        r = int(acfg["r"])
        if r > self.max_rank:
            raise ValueError(f"adapter rank {r} > max_lora_rank {self.max_rank}")
        if acfg.get("rank_pattern") or acfg.get("alpha_pattern"):
            raise ValueError("per-module rank_pattern / alpha_pattern adapters are not supported")
        alpha = float(acfg.get("lora_alpha", r))
        scaling = alpha / math.sqrt(r) if acfg.get("use_rslora") else alpha / r
        f = os.path.join(path, "adapter_model.safetensors")
        tensors = load_file(f) if os.path.exists(f) else torch.load(os.path.join(path, "adapter_model.bin"), map_location="cpu")
        slot = len(self.names)
        R = self.max_rank
        found = 0
        for key, t in tensors.items():
            if "lora_A" not in key:
                continue
            # base_model.model.model.layers.{i}.self_attn.q_proj.lora_A[.default].weight
            parts = key.split(".")
            li = parts.index("layers")
            layer_idx, sub = int(parts[li + 1]), parts[li + 3]
            if sub not in SUBMODULES:
                raise ValueError(f"unsupported LoRA target {sub!r}")
            module, j = SUBMODULES[sub]
            ll = self.layers.get(f"layers.{layer_idx}.{module}")
            if ll is None or sub not in self.target_modules:
                raise ValueError(f"adapter {name!r} targets {sub!r}; start the engine with it in lora_target_modules")
            lo, hi = ll.splits[j]
            ll.A[slot, j * R : j * R + r] = t.to(self.device, self.dtype)  # [r, in]
            ll.B[slot, lo:hi, :r] = tensors[key.replace("lora_A", "lora_B")].to(self.device, self.dtype) * scaling
            ll.active[slot][j] = True
            found += 1
        if not found:
            raise ValueError(f"no LoRA weights found in {path}")
        self.names[name] = slot
        return slot

    # ------------------------------------------------------------------ per step
    def clear(self) -> None:
        self.groups: list[tuple[int, torch.Tensor | None]] = []
        self.num_lora_tokens = 0
        self.tok = self.slot = None

    def set_batch(self, segs, device) -> None:
        """Index the token rows of the flattened batch by adapter slot (shared by all layers)."""
        self.clear()
        spans, pos = [], 0
        for s in segs:
            n = len(s.token_ids)
            if s.lora_id is not None:
                spans.append((s.lora_id, pos, pos + n))
            pos += n
        if not spans:
            return
        self.num_lora_tokens = sum(b - a for _, a, b in spans)
        if self.backend == "triton":
            tok, slot = [], []
            for sl, a, b in spans:
                tok.extend(range(a, b))
                slot.extend([sl] * (b - a))
            self.tok = torch.tensor(tok, dtype=torch.int32).to(device, non_blocking=True)
            self.slot = torch.tensor(slot, dtype=torch.int32).to(device, non_blocking=True)
            return
        by_slot: dict[int, list[tuple[int, int]]] = {}
        for sl, a, b in spans:
            by_slot.setdefault(sl, []).append((a, b))
        for sl, ranges in by_slot.items():
            if ranges == [(0, pos)]:
                self.groups.append((sl, None))  # the whole batch uses this adapter
            else:
                idx = torch.cat([torch.arange(a, b) for a, b in ranges]).to(device)
                self.groups.append((sl, idx))
