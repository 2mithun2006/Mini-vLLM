"""Shared fixtures.

Models are taken from $MINIVLLM_MODEL_DIR/<repo-basename> when present, otherwise
downloaded from the Hugging Face Hub. On machines without CUDA the Triton kernels run
in Triton's CPU interpreter (TRITON_INTERPRET=1), so the GPU kernels are still tested.

Env knobs:
  MINIVLLM_TEST_DTYPE   float32 (default; strict parity) | bfloat16 | float16
  MINIVLLM_MODEL_DIR    directory holding local model folders
"""

import os

import torch

if not torch.cuda.is_available():
    os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest  # noqa: E402

QWEN2 = "Qwen/Qwen2.5-0.5B-Instruct"
LLAMA = "HuggingFaceTB/SmolLM2-135M-Instruct"
QWEN3 = "Qwen/Qwen3-0.6B"

DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}
# (max |logit diff| allowed, min top-1 agreement) per dtype
TOLERANCE = {torch.float32: (2e-3, 1.0), torch.bfloat16: (0.6, 0.95), torch.float16: (0.25, 0.97)}


def model_path(repo: str) -> str:
    d = os.environ.get("MINIVLLM_MODEL_DIR")
    if d:
        p = os.path.join(d, repo.split("/")[-1])
        if os.path.isdir(p):
            return p
    from minivllm.config import resolve_model_path

    return resolve_model_path(repo)


@pytest.fixture(scope="session")
def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture(scope="session")
def dtype() -> torch.dtype:
    return DTYPES[os.environ.get("MINIVLLM_TEST_DTYPE", "float32")]


@pytest.fixture(scope="session")
def tol(dtype):
    return TOLERANCE[dtype]


_HF_CACHE: dict = {}


def hf_model(repo: str, dtype: torch.dtype, device):
    key = (repo, dtype)
    if key not in _HF_CACHE:
        from transformers import AutoModelForCausalLM

        _HF_CACHE.clear()  # keep at most one reference model in memory
        m = AutoModelForCausalLM.from_pretrained(model_path(repo), dtype=dtype).to(device).eval()
        _HF_CACHE[key] = m
    return _HF_CACHE[key]


def hf_greedy(model, ids: list[int], max_new_tokens: int) -> list[int]:
    """Plain greedy decoding with HF (no repetition penalty etc. from generation_config)."""
    x = torch.tensor([ids], device=model.device)
    out = model.generate(
        x, max_new_tokens=max_new_tokens, do_sample=False, repetition_penalty=1.0,
        temperature=None, top_p=None, top_k=None, pad_token_id=model.config.eos_token_id,
    )
    return out[0, len(ids):].tolist()


PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):\n    if n < 2:\n        return n\n    return",
    "Hi",
    "In 1969, Neil Armstrong became the first person to walk on the Moon. The mission was called",
    "List three prime numbers: 2, 3,",
]
