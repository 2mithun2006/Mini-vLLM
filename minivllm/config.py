"""Configuration objects for the model and the engine.

`ModelConfig` is parsed straight from a Hugging Face `config.json` so that we do not
depend on `transformers` at inference time. `EngineConfig` holds every serving knob.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import torch

SUPPORTED_ARCHS = {
    "LlamaForCausalLM": "llama",
    "Qwen2ForCausalLM": "qwen2",
    "Qwen3ForCausalLM": "qwen3",
    "MistralForCausalLM": "llama",
}


def resolve_model_path(model: str) -> str:
    """Return a local directory for `model` (a local path or a Hugging Face repo id)."""
    if os.path.isdir(model):
        return model
    from huggingface_hub import snapshot_download

    return snapshot_download(
        model,
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.tiktoken"],
    )


@dataclass
class ModelConfig:
    path: str
    arch: str
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    rope_scaling: dict | None
    max_position_embeddings: int
    tie_word_embeddings: bool
    attention_bias: bool
    qk_norm: bool
    hidden_act: str
    bos_token_id: int | None
    eos_token_ids: list[int]
    torch_dtype: str

    @classmethod
    def from_pretrained(cls, model: str) -> "ModelConfig":
        path = resolve_model_path(model)
        with open(os.path.join(path, "config.json")) as f:
            cfg = json.load(f)
        archs = cfg.get("architectures") or []
        arch = next((SUPPORTED_ARCHS[a] for a in archs if a in SUPPORTED_ARCHS), None)
        if arch is None:
            raise ValueError(f"Unsupported architecture {archs}; supported: {list(SUPPORTED_ARCHS)}")

        num_heads = cfg["num_attention_heads"]
        head_dim = cfg.get("head_dim") or cfg["hidden_size"] // num_heads

        # RoPE parameters: older configs use rope_theta/rope_scaling, newer ones rope_parameters.
        rope_params = cfg.get("rope_parameters") or {}
        rope_theta = float(cfg.get("rope_theta", rope_params.get("rope_theta", 10000.0)))
        rope_scaling = cfg.get("rope_scaling")
        if rope_scaling is None and rope_params.get("rope_type", "default") != "default":
            rope_scaling = rope_params
        if rope_scaling is not None:
            rtype = rope_scaling.get("rope_type", rope_scaling.get("type", "default"))
            rope_scaling = None if rtype == "default" else {**rope_scaling, "rope_type": rtype}

        eos = cfg.get("eos_token_id")
        eos_ids = set(eos if isinstance(eos, list) else ([eos] if eos is not None else []))
        gen_path = os.path.join(path, "generation_config.json")
        if os.path.exists(gen_path):
            with open(gen_path) as f:
                gen = json.load(f)
            g_eos = gen.get("eos_token_id")
            eos_ids |= set(g_eos if isinstance(g_eos, list) else ([g_eos] if g_eos is not None else []))

        if arch == "qwen2":
            attention_bias = True  # Qwen2 always has q/k/v biases
        else:
            attention_bias = bool(cfg.get("attention_bias", False))

        return cls(
            path=path,
            arch=arch,
            vocab_size=cfg["vocab_size"],
            hidden_size=cfg["hidden_size"],
            intermediate_size=cfg["intermediate_size"],
            num_layers=cfg["num_hidden_layers"],
            num_heads=num_heads,
            num_kv_heads=cfg.get("num_key_value_heads", num_heads),
            head_dim=head_dim,
            rms_norm_eps=cfg.get("rms_norm_eps", 1e-6),
            rope_theta=rope_theta,
            rope_scaling=rope_scaling,
            max_position_embeddings=cfg.get("max_position_embeddings", 4096),
            tie_word_embeddings=cfg.get("tie_word_embeddings", False),
            attention_bias=attention_bias,
            qk_norm=(arch == "qwen3"),
            hidden_act=cfg.get("hidden_act", "silu"),
            bos_token_id=cfg.get("bos_token_id"),
            eos_token_ids=sorted(eos_ids),
            torch_dtype=cfg.get("torch_dtype") or cfg.get("dtype") or "bfloat16",
        )

    def kv_bytes_per_token(self, dtype: torch.dtype) -> int:
        elem = torch.empty((), dtype=dtype).element_size()
        return 2 * self.num_layers * self.num_kv_heads * self.head_dim * elem


@dataclass
class EngineConfig:
    model: str
    # "auto" picks bfloat16 on GPUs that support it, float16 on older GPUs, float32 on CPU.
    dtype: str = "auto"
    device: str = "auto"
    seed: int = 0

    # Paged KV cache
    block_size: int = 16
    num_kv_blocks: int | None = None  # explicit override (mostly for tests)
    gpu_memory_utilization: float = 0.85  # fraction of total GPU memory the engine may use
    kv_cache_memory_gb: float = 2.0  # KV budget on CPU
    enable_prefix_caching: bool = True

    # Scheduler
    max_num_seqs: int = 128
    max_num_batched_tokens: int = 2048
    max_model_len: int | None = None
    enable_chunked_prefill: bool = True

    # Kernels / execution
    attention_backend: str = "auto"  # "torch" | "triton" | "auto"
    use_cuda_graph: bool = True
    cuda_graph_max_bs: int = 128

    # Weight-only quantization of the linear layers: None | "int8" | "int4"
    quantization: str | None = None
    quant_group_size: int = 64  # INT4 group size along the input dimension

    # Speculative decoding
    speculative_model: str | None = None
    num_speculative_tokens: int = 4

    # Multi-LoRA serving: adapter stacks (max_loras x max_lora_rank) are pre-allocated
    # for lora_target_modules, before the KV cache is sized.
    enable_lora: bool = False
    max_loras: int = 8
    max_lora_rank: int = 16
    lora_target_modules: tuple = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")

    tokenizer: str | None = None
    extra: dict = field(default_factory=dict)

    def resolved_device(self) -> torch.device:
        if self.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.device)

    def resolved_dtype(self) -> torch.dtype:
        if self.dtype != "auto":
            return {
                "float32": torch.float32,
                "fp32": torch.float32,
                "float16": torch.float16,
                "fp16": torch.float16,
                "half": torch.float16,
                "bfloat16": torch.bfloat16,
                "bf16": torch.bfloat16,
            }[self.dtype]
        dev = self.resolved_device()
        if dev.type == "cuda":
            # Native bf16 tensor cores need sm80+ (Ampere); e.g. a T4 (sm75) gets float16.
            return torch.bfloat16 if torch.cuda.get_device_capability(dev)[0] >= 8 else torch.float16
        return torch.float32
