"""Load Hugging Face safetensors checkpoints into `CausalLM`, fusing q/k/v and gate/up."""

from __future__ import annotations

import glob
import os

import torch
from safetensors import safe_open

from minivllm.config import ModelConfig
from minivllm.layers.rotary import RotaryEmbedding
from minivllm.models.llama import CausalLM


def _checkpoint_files(path: str) -> list[str]:
    files = sorted(glob.glob(os.path.join(path, "*.safetensors")))
    if not files:
        raise FileNotFoundError(f"no .safetensors files in {path}")
    return files


@torch.no_grad()
def load_model(
    cfg: ModelConfig,
    device: torch.device,
    dtype: torch.dtype,
    attn_backend: str = "torch",
    max_positions: int | None = None,
) -> CausalLM:
    with torch.device("meta"):
        model = CausalLM(cfg, attn_backend, max_positions)
    # Materialize parameters directly on the target device (rotary caches are recomputed there).
    model = model.to_empty(device=device)
    model.rotary = RotaryEmbedding(
        cfg.head_dim, max_positions or cfg.max_position_embeddings, cfg.rope_theta, cfg.rope_scaling
    ).to(device)
    for p in model.parameters():
        p.data = p.data.to(dtype)

    nh, nkv, hd = cfg.num_heads, cfg.num_kv_heads, cfg.head_dim
    q_size, kv_size = nh * hd, nkv * hd
    inter = cfg.intermediate_size
    params = dict(model.named_parameters())
    loaded: set[str] = set()

    def put(name: str, t: torch.Tensor, rows: slice | None = None):
        dst = params[name]
        src = t.to(device=device, dtype=dtype)
        if rows is None:
            assert dst.shape == src.shape, (name, dst.shape, src.shape)
            dst.data.copy_(src)
        else:
            dst.data[rows].copy_(src)
        loaded.add(f"{name}[{rows}]" if rows is not None else name)

    for f in _checkpoint_files(cfg.path):
        with safe_open(f, framework="pt", device="cpu") as st:
            for key in st.keys():
                t = st.get_tensor(key)
                name = key[len("model.") :] if key.startswith("model.") else key
                if name.startswith("lm_head.") and cfg.tie_word_embeddings:
                    continue
                if ".self_attn.q_proj." in name:
                    put(name.replace("q_proj", "qkv_proj"), t, slice(0, q_size))
                elif ".self_attn.k_proj." in name:
                    put(name.replace("k_proj", "qkv_proj"), t, slice(q_size, q_size + kv_size))
                elif ".self_attn.v_proj." in name:
                    put(name.replace("v_proj", "qkv_proj"), t, slice(q_size + kv_size, q_size + 2 * kv_size))
                elif ".mlp.gate_proj." in name:
                    put(name.replace("mlp.gate_proj", "mlp.gate_up_proj"), t, slice(0, inter))
                elif ".mlp.up_proj." in name:
                    put(name.replace("mlp.up_proj", "mlp.gate_up_proj"), t, slice(inter, 2 * inter))
                elif name in params:
                    put(name, t)
                elif "rotary_emb" in name:
                    continue
                else:
                    raise KeyError(f"unexpected checkpoint tensor {key}")

    # Every parameter must have been written.
    expected = 0
    for name, p in params.items():
        if "qkv_proj.weight" in name or "qkv_proj.bias" in name:
            expected += 3
        elif "gate_up_proj" in name:
            expected += 2
        else:
            expected += 1
    if len(loaded) != expected:
        missing = [n for n in params if not any(l.startswith(n) for l in loaded)]
        raise RuntimeError(f"checkpoint is missing parameters: {missing[:10]}")
    model.eval()
    return model
