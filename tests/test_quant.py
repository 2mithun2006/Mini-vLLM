"""Weight-only INT8 / INT4 quantization: kernels, error bounds and model-level quality."""

import pytest
import torch

from conftest import QWEN2, model_path
from helpers import PagedHarness
from minivllm.layers.quant import (
    QuantizedWeight,
    dequantize_int4,
    dequantize_int8,
    quantize_int4,
    quantize_int8,
)

TEXT = (
    "The history of computing is a story of abstraction. Early machines were programmed by rewiring "
    "circuits; then came stored programs, assembly languages, compilers and operating systems. Each "
    "layer hid the details of the one below it, so that programmers could think about problems instead "
    "of hardware. Memory management is a good example: virtual memory gives every process the illusion "
    "of a large, private address space, while the operating system quietly maps fixed-size pages onto "
    "physical frames and swaps them to disk when memory runs short."
)


def test_int8_roundtrip_error():
    w = torch.randn(256, 512)
    q, s = quantize_int8(w)
    rel = (dequantize_int8(q, s) - w).norm() / w.norm()
    assert q.dtype == torch.int8 and rel < 0.01


@pytest.mark.parametrize("gs", [32, 64, 128])
def test_int4_roundtrip_error_and_packing(gs):
    w = torch.randn(256, 512)
    p, s, z = quantize_int4(w, gs)
    assert p.dtype == torch.uint8 and p.shape == (256, 256)  # two weights per byte
    rel = (dequantize_int4(p, s, z, gs) - w).norm() / w.norm()
    assert rel < 0.12


@pytest.mark.parametrize("fmt", ["int8", "int4"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cpu_backend_matches_reference(fmt, dtype):
    torch.manual_seed(0)
    w = torch.randn(192, 256)
    x = torch.randn(7, 256).to(dtype)
    cpu = QuantizedWeight(w, fmt, 64, backend="cpu")
    ref = QuantizedWeight(w, fmt, 64, backend="reference")
    y, r = cpu.matmul(x).float(), ref.matmul(x).float()
    tol = 1e-3 if dtype == torch.float32 else 0.15
    assert (y - r).abs().max() < tol * max(1.0, r.abs().max().item() / 10)
    torch.testing.assert_close(cpu.dequantize(), ref.dequantize(), atol=1e-4, rtol=1e-4)


def test_quantized_weights_are_smaller():
    w = torch.randn(1024, 1024)
    dense = w.numel() * 2  # bf16 baseline
    assert QuantizedWeight(w, "int8", backend="reference").nbytes() < 0.52 * dense
    assert QuantizedWeight(w, "int4", 128, backend="reference").nbytes() < 0.30 * dense


def _perplexity(h: PagedHarness, ids):
    logits = h.step({0: ids})[0]
    lp = torch.log_softmax(logits[:-1].float(), -1)
    nll = -lp.gather(1, torch.tensor(ids[1:], device=lp.device)[:, None]).mean()
    return nll.exp().item(), logits


@torch.inference_mode()
def test_model_quality_int8_int4(device, dtype):
    from transformers import AutoTokenizer

    path = model_path(QWEN2)
    ids = AutoTokenizer.from_pretrained(path)(TEXT).input_ids
    ppl_fp, lg_fp = _perplexity(PagedHarness(path, device, dtype), ids)
    ppl_8, lg_8 = _perplexity(PagedHarness(path, device, dtype, quantization="int8"), ids)
    ppl_4, lg_4 = _perplexity(PagedHarness(path, device, dtype, quantization="int4"), ids)
    agree8 = (lg_8.argmax(-1) == lg_fp.argmax(-1)).float().mean().item()
    agree4 = (lg_4.argmax(-1) == lg_fp.argmax(-1)).float().mean().item()
    print(f"\nppl fp={ppl_fp:.3f} int8={ppl_8:.3f} int4={ppl_4:.3f}; top-1 agreement int8={agree8:.3f} int4={agree4:.3f}")
    # Catches real bugs (a broken kernel gives ppl in the thousands) while allowing the known
    # round-to-nearest INT4 degradation on a 0.5B model; see `benchmarks/bench_features.py quant` for wikitext-2 numbers.
    assert ppl_8 < ppl_fp * 1.03 and agree8 > 0.90
    assert ppl_4 < ppl_fp * 1.30 and agree4 > 0.60
