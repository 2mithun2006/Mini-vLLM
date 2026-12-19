"""A from-scratch decoder-only transformer covering Llama, Qwen2 and Qwen3 checkpoints.

The model consumes a flattened batch (see `minivllm.layers.attention`): input_ids and
positions are 1-D [T] tensors holding the new tokens of every scheduled sequence.
Q/K/V and gate/up projections are fused into single matmuls.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from minivllm.config import ModelConfig
from minivllm.layers.attention import AttentionMetadata, PagedAttention
from minivllm.layers.linear import Linear
from minivllm.layers.norm import RMSNorm
from minivllm.layers.rotary import RotaryEmbedding


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig, attn_backend: str):
        super().__init__()
        self.nh, self.nkv, self.hd = cfg.num_heads, cfg.num_kv_heads, cfg.head_dim
        self.q_size, self.kv_size = self.nh * self.hd, self.nkv * self.hd
        self.qkv_proj = Linear(cfg.hidden_size, self.q_size + 2 * self.kv_size, bias=cfg.attention_bias)
        self.o_proj = Linear(self.q_size, cfg.hidden_size, bias=False)
        self.qk_norm = cfg.qk_norm
        if cfg.qk_norm:
            self.q_norm = RMSNorm(self.hd, cfg.rms_norm_eps)
            self.k_norm = RMSNorm(self.hd, cfg.rms_norm_eps)
        self.attn = PagedAttention(self.nh, self.nkv, self.hd, attn_backend)

    def forward(self, positions, x, kv_cache, meta: AttentionMetadata, rotary: RotaryEmbedding):
        T = x.shape[0]
        qkv = self.qkv_proj(x)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q = q.reshape(T, self.nh, self.hd)
        k = k.reshape(T, self.nkv, self.hd)
        v = v.reshape(T, self.nkv, self.hd)
        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)
        q, k = rotary(positions, q, k)
        o = self.attn(q, k, v.contiguous(), kv_cache, meta)
        return self.o_proj(o.reshape(T, self.q_size))


class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        if cfg.hidden_act != "silu":
            raise NotImplementedError(cfg.hidden_act)
        self.inter = cfg.intermediate_size
        self.gate_up_proj = Linear(cfg.hidden_size, 2 * cfg.intermediate_size, bias=False)
        self.down_proj = Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x):
        gate, up = self.gate_up_proj(x).split([self.inter, self.inter], dim=-1)
        return self.down_proj(F.silu(gate) * up)


class DecoderLayer(nn.Module):
    def __init__(self, cfg: ModelConfig, attn_backend: str):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = Attention(cfg, attn_backend)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = MLP(cfg)

    def forward(self, positions, h, kv_cache, meta, rotary):
        h = h + self.self_attn(positions, self.input_layernorm(h), kv_cache, meta, rotary)
        h = h + self.mlp(self.post_attention_layernorm(h))
        return h


class CausalLM(nn.Module):
    def __init__(self, cfg: ModelConfig, attn_backend: str = "torch", max_positions: int | None = None):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.embed_tokens.weight.requires_grad_(False)
        self.layers = nn.ModuleList([DecoderLayer(cfg, attn_backend) for _ in range(cfg.num_layers)])
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.rotary = RotaryEmbedding(
            cfg.head_dim, max_positions or cfg.max_position_embeddings, cfg.rope_theta, cfg.rope_scaling
        )
        if cfg.tie_word_embeddings:
            self.lm_head = None
        else:
            self.lm_head = Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        # Set by quantize_embeddings_(): INT8 tables for the input embedding and the LM head
        # (the same object when the two are tied).
        self.embed_q = None
        self.head_q = None
        self.act_dtype = None

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self.embed_q is not None:
            return self.embed_q.embed(input_ids, self.act_dtype)
        return self.embed_tokens(input_ids)

    def forward(self, input_ids, positions, kv_caches, meta: AttentionMetadata) -> torch.Tensor:
        """Returns final hidden states [T, hidden] (call `compute_logits` on the rows you need)."""
        h = self.embed(input_ids)
        for layer, kv in zip(self.layers, kv_caches):
            h = layer(positions, h, kv, meta, self.rotary)
        return self.norm(h)

    def compute_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        if self.head_q is not None:
            return self.head_q.matmul(hidden)
        if self.lm_head is None:
            return F.linear(hidden, self.embed_tokens.weight)
        return self.lm_head(hidden)

    @torch.no_grad()
    def quantize_embeddings_(self, backend: str) -> None:
        """INT8 (per-row) embedding table and LM head. For a 0.5B model with a 152K vocabulary the
        tied embedding is ~27% of all weights and is read in full at every decode step."""
        from minivllm.layers.quant import QuantizedWeight

        self.act_dtype = self.embed_tokens.weight.dtype
        if self.lm_head is None:
            qw = QuantizedWeight(self.embed_tokens.weight.data, "int8", backend=backend)
            self.embed_q = self.head_q = qw
            self.embed_tokens = None
        else:
            self.head_q = QuantizedWeight(self.lm_head.weight.data, "int8", backend=backend)
            self.lm_head = None

    def set_attention_backend(self, backend: str) -> None:
        for layer in self.layers:
            layer.self_attn.attn.backend = backend
