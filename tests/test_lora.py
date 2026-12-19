"""Multi-LoRA serving: one batch mixing several adapters must match PEFT run per adapter."""

import pytest
import torch

from conftest import LLAMA, QWEN2, model_path
from helpers import PagedHarness

peft = pytest.importorskip("peft")

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def make_adapter(base_path: str, out_dir: str, seed: int, r: int, targets, rslora=False, scale=0.3):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    torch.manual_seed(seed)
    m = AutoModelForCausalLM.from_pretrained(base_path, dtype=torch.float32)
    cfg = LoraConfig(r=r, lora_alpha=2 * r, target_modules=list(targets), init_lora_weights=False, use_rslora=rslora,
                     lora_dropout=0.0)
    pm = get_peft_model(m, cfg)
    with torch.no_grad():  # random but moderate updates, so outputs change visibly without blowing up
        for n, p in pm.named_parameters():
            if "lora_B" in n:
                p.mul_(scale)
    pm.save_pretrained(out_dir)
    return out_dir


@pytest.fixture(scope="module", params=[QWEN2, LLAMA], ids=["qwen2", "llama"])
def adapters(request, tmp_path_factory):
    base = model_path(request.param)
    d = tmp_path_factory.mktemp("loras")
    paths = [
        make_adapter(base, str(d / "a0"), 0, 8, TARGETS),
        make_adapter(base, str(d / "a1"), 1, 4, ["q_proj", "v_proj"], rslora=True),
        make_adapter(base, str(d / "a2"), 2, 16, ["gate_proj", "up_proj", "down_proj", "o_proj"]),
    ]
    return base, paths


def peft_logits(base, adapter_path, ids, dtype):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    m = AutoModelForCausalLM.from_pretrained(base, dtype=dtype)
    if adapter_path is not None:
        m = PeftModel.from_pretrained(m, adapter_path)
    with torch.inference_mode():
        return m(torch.tensor([ids])).logits[0]


@pytest.mark.parametrize("backend", ["torch", "triton"])
@torch.inference_mode()
def test_mixed_adapter_batch_matches_peft(adapters, backend, device, dtype, tol):
    from transformers import AutoTokenizer

    from minivllm.layers.lora import LoRAManager

    base, paths = adapters
    if backend == "triton" and device.type != "cuda" and "SmolLM" not in base:
        pytest.skip("the Triton interpreter is slow on CPU; the kernels are checked with the small model")
    tok = AutoTokenizer.from_pretrained(base)
    h = PagedHarness(base, device, dtype)
    mgr = LoRAManager(h.runner.model, max_loras=4, max_rank=16, device=device, dtype=dtype, backend=backend)
    h.runner.lora_manager = mgr
    slots = [mgr.load_adapter(f"a{i}", p) for i, p in enumerate(paths)]
    prompts = ["The capital of France is", "def add(a, b):", "Once upon a time", "1, 2, 3,", "Hello"]
    which = [None, slots[0], slots[1], slots[2], slots[0]]  # base + three adapters, adapter 0 twice
    ids = [tok(p).input_ids for p in prompts]
    # one flattened forward pass for all five sequences
    from minivllm.model_runner import Segment

    segs = []
    for i, x in enumerate(ids):
        h._ensure(i, len(x))
        segs.append(Segment(x, 0, h.tables[i], len(x), which[i]))
    logits = h.runner.execute(segs, use_graph=False)
    r = 0
    atol = tol[0] * 5  # PEFT applies the update unfused, so allow a little more rounding
    for i, x in enumerate(ids):
        mine = logits[r : r + len(x)]
        r += len(x)
        ref = peft_logits(base, None if which[i] is None else paths[slots.index(which[i])], x, dtype).float()
        diff = (mine - ref).abs().max().item()
        assert diff < atol, f"seq {i} (adapter {which[i]}): max diff {diff}"
    # the adapters really change the output (otherwise this test proves nothing)
    base_ref = peft_logits(base, None, ids[1], dtype).float()
    assert (logits[len(ids[0]) : len(ids[0]) + len(ids[1])] - base_ref).abs().max() > 0.5


def test_engine_generates_with_named_adapters(adapters, device, dtype):
    from minivllm import EngineConfig, LLMEngine, SamplingParams

    base, paths = adapters
    eng = LLMEngine(EngineConfig(model=base, dtype=str(dtype).split(".")[-1], device=str(device), enable_lora=True,
                                 max_loras=4, max_lora_rank=16, kv_cache_memory_gb=0.25))
    s0 = eng.load_lora("a0", paths[0])
    prompt = "Write one word:"
    outs = {}
    for name, lid in [("base", None), ("a0", s0)]:
        eng.add_request(prompt, SamplingParams(max_tokens=8, temperature=0, ignore_eos=True, lora_id=lid), name)
    while eng.has_unfinished_requests():
        for o in eng.step():
            if o.finished:
                outs[o.request_id] = o.outputs[0].token_ids
    assert outs["base"] != outs["a0"]
