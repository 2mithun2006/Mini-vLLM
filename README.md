# Mini-vLLM

An LLM serving engine written from scratch in about 3,400 lines of PyTorch and Triton. It runs small open models
(Qwen2.5, Qwen3 and Llama-architecture models; tested with Qwen2.5-0.5B/1.5B, Qwen3-0.6B and SmolLM2-135M) for many
users at once, and it is tested against HuggingFace `transformers` logits.

What's inside:

- **Paged KV cache.** GPU memory for attention keys and values is handed out in 16-token blocks through per-request block tables, like OS pages.
- **Continuous batching.** A new request joins the running batch at the next step. Prefill is chunked, and when memory runs out the newest request is preempted.
- **Prefix caching.** Requests that share a prompt prefix reuse the same KV blocks. Blocks are found by chained hashes and evicted in LRU order.
- **INT8 / INT4 weight-only quantization.** Triton kernels dequantize the weights inside the matmul. The embedding and LM head are stored in INT8.
- **Speculative decoding.** A small draft model proposes *k* tokens and the target model checks all of them in one forward pass. Rejection sampling keeps the output distribution exactly the target's.
- **OpenAI-compatible streaming API.** `/v1/completions` and `/v1/chat/completions` with SSE streaming work with the official `openai` client.
- **Stretch goals, both done:** my own **Triton paged-attention kernel** (one kernel for prefill and decode, GQA-aware), and **multi-LoRA serving**: 50 adapters in one batch, with a per-token Triton kernel, checked against PEFT.
- **CUDA graphs** for decode batches.

> Built first, read later: the code here was written without looking at nano-vllm or other small open-source
> engines. The design notes below explain the choices.

## Results

I measured these on the only hardware this project had: a 4-core cloud CPU (Xeon with AMX) and no GPU, running
Qwen2.5-0.5B-Instruct in bf16. A CPU is not where a serving engine shines, but the comparison is fair: both
systems use the same model, machine, dtype and workload. The GPU run, with vLLM as the upper bound, is one notebook
away (see [GPU](#gpu)).

| | HF `generate()` | mini-vLLM |
|---|---|---|
| Offline throughput, 64 concurrent requests | 117 tok/s | **187 tok/s** (1.6x) |
| Time to first token, median, at 2 requests/s | 78 s | **0.15 s** |
| Serving throughput at 2 requests/s | 18 tok/s | **119 tok/s** (6.5x) |
| Peak KV-cache memory, 64 concurrent requests | 574 MiB | **260 MiB** (2.2x less) |
| Time to first token with a cached 2,048-token shared prefix | | 1,094 ms → **81 ms** (13x) |
| INT8 weights | | 942 → **473 MiB**, wikitext-2 perplexity 17.43 → 17.37 |
| INT4 weights (group 64) | | **344 MiB**, perplexity 20.33 (+17%) |
| Speculative decoding (1.5B target, 0.5B draft, k=4) | | 3.7 tokens per target pass, 1.05x on CPU |
| 50 LoRA adapters mixed in one batch | | 130 tok/s (191 tok/s with one adapter) |

![Offline throughput](docs/img/cpu_throughput.png)
![Time to first token](docs/img/cpu_ttft.png)
![Serving throughput](docs/img/cpu_serving_throughput.png)
![KV-cache memory](docs/img/cpu_kv_memory.png)
![Prefix caching](docs/img/cpu_prefix_caching.png)
![Quantization](docs/img/cpu_quantization.png)
![Speculative decoding](docs/img/cpu_spec_decode.png)
![Multi-LoRA](docs/img/cpu_lora.png)

All the numbers are in [`results/cpu/summary.md`](results/cpu/summary.md), and the raw JSON is in `results/cpu/`.

**How to read them**

- **TTFT.** Plain `generate()` serves one request at a time, so new requests wait in line and the wait grows with
  load. mini-vLLM adds a new request to the running batch at the next step.
- **Throughput.** A static HF batch pads every prompt to the longest one and keeps decoding until the longest output
  is done, so finished sequences waste their slots. Continuous batching refills a slot as soon as a request finishes,
  and paging means no memory is reserved for tokens that never get generated.
- **Per-token latency (TPOT).** Under load, mini-vLLM's TPOT (68 to 96 ms) is higher than HF's single-stream 52 to
  63 ms. Every step serves all running requests plus newly arriving prefills, and on a CPU a bigger step costs
  more. On a GPU, decode is memory-bound, so a batch of 32 costs little more than a batch of 1.
- **Speculative decoding and quantization are GPU wins.** On a GPU, checking 5 tokens costs about as much as
  generating 1, and reading INT4 weights moves a quarter of the bytes. On a CPU, compute grows with every
  extra token, and PyTorch's int8/int4 CPU kernels are tuned for batch 1. The draft still gets 68% of its tokens
  accepted, and INT8 loses nothing measurable. INT4 uses plain round-to-nearest, so it loses some quality.

### GPU

This project was built on a machine without a GPU. The GPU code paths (Triton attention, INT8/INT4 and LoRA kernels,
CUDA graphs) are checked for **correctness** with Triton's interpreter, but their **speed** has not been measured yet.
[`notebooks/gpu_benchmarks.ipynb`](notebooks/gpu_benchmarks.ipynb) runs the tests and the whole benchmark suite on a
free Colab or Kaggle T4, with vLLM as the upper bound, and writes the same charts to `docs/img/gpu_*.png`.

## Correctness: logits match HuggingFace

The hard part of an inference engine is staying numerically faithful while it reorders, batches, pages and
quantizes everything. `tests/` (93 tests, about 5 minutes on a 4-core CPU) checks each layer of that:

| test file | what it proves |
|---|---|
| `test_hf_parity.py` | logits for every prompt position match HF `transformers` for **batched prefill**, **paged decode** (blocks handed out in scrambled order, so nothing relies on contiguous memory), **chunked prefill**, and the **Triton attention backend**, on Qwen2.5, Qwen3 (QK-norm) and Llama (SmolLM2). Greedy generation is **token-for-token identical** to `model.generate()`. |
| `test_kernels.py` | Triton paged attention, W8A16 / W4A16 matmuls and the multi-LoRA kernels against plain PyTorch references (GQA, ragged lengths, strided inputs) |
| `test_engine.py` | batched output equals one-at-a-time output, requests joining mid-flight, preemption with a tiny KV cache leaves outputs unchanged, chunked prefill, prefix-cache hits are exact, stop conditions, seeded sampling is reproducible and batch-independent, aborts free their blocks, streamed deltas reassemble the text |
| `test_block_manager.py`, `test_scheduler.py` | block accounting, hash chains, LRU eviction, token budgets, chunked prefill, watermark |
| `test_sampler.py` | greedy rows, top-k / top-p masks, temperature, that sampling draws from the right distribution, repetition / frequency / presence penalties |
| `test_spec_decode.py` | speculative decoding emits exactly the target model's greedy output, and rejection sampling preserves the target distribution |
| `test_quant.py` | quantize/dequantize round trips, INT4 packing, CPU kernels vs reference, plus perplexity and top-1 agreement of the INT8 / INT4 model against the full-precision one |
| `test_lora.py` | one batch mixing the base model and 3 different adapters matches PEFT, per sequence |
| `test_api.py` | the official `openai` client against the server: completions, chat, streaming equals non-streaming, `n>1`, logprobs, errors |

Tolerances (`tests/conftest.py`): in **float32** the max |logit difference| must be below 2e-3 (measured: about
1e-4). In **bf16 / fp16** the bound is 0.6 / 0.25, with 95% / 97% top-1 agreement. Fused and unfused kernels round
differently at low precision, so exact equality is the wrong target there.

```bash
pip install -e ".[dev]"
python -m pytest                              # CPU: Triton kernels run in the Triton interpreter
MINIVLLM_TEST_DTYPE=bfloat16 python -m pytest # low-precision tolerances
```

## Design

```mermaid
flowchart LR
  C["clients<br/>(openai SDK, curl)"] -->|HTTP + SSE| S[FastAPI server]
  S <--> A["AsyncLLMEngine<br/>(background thread)"]
  A --> E["LLMEngine.step()"]
  E --> SC["Scheduler<br/>(continuous batching)"]
  SC <--> BM["BlockManager<br/>(paged KV, prefix cache)"]
  E --> MR["ModelRunner<br/>(one flattened batch)"]
  MR --> M["Model<br/>(Triton attention, quantized linears, LoRA)"]
  M <--> KV[("KV pool<br/>N blocks x 16 tokens")]
  E --> SP[Sampler] --> D["Detokenizer<br/>(stop strings)"]
  D --> A
```

Every engine step is: **schedule → build one flattened batch → one forward pass → sample → update requests**.

**One flattened batch.** Each piece of scheduled work is a *segment*: some tokens, the position they start at,
and the request's block table. A prefill, a chunk of a long prefill, a single decode token and a speculative
verification of k+1 tokens are all segments. They are concatenated into one `[num_tokens, hidden]` tensor, so
one forward pass serves all of them, with no padding. The attention kernel only needs `query_start_loc`, `seq_lens` and
the block tables (`model_runner.py`).

**Paged KV cache** (`block_manager.py`, `layers/attention.py`). Each layer's KV cache is one pool of
`[num_blocks, 16, kv_heads, head_dim]`, sized once from free GPU memory after profiling peak activations. Token *p* of
a request lives at slot `block_table[p // 16] * 16 + p % 16`. A request holds only the blocks it has filled, so memory
grows 16 tokens at a time instead of being reserved for the longest possible output. Block 0 is a null block for
padding. When the pool runs out, the newest running request is preempted (its blocks are freed and it is recomputed
later).

**Scheduler** (`scheduler.py`). Running requests go first (decode, or the next prefill chunk), then waiting
requests are admitted first-come first-served while the token budget (2,048 per step by default) and free blocks
allow. A small watermark of free blocks makes sure running requests can always grow.

**Prefix caching.** Every full block gets a hash chained from its parent's hash, its 16 token ids and the LoRA
adapter id, so the same prefix always produces the same chain. Freed blocks keep their contents in an LRU list until
the memory is needed. At admission the longest cached chain is reused and only the rest of the prompt is computed.
The last prompt token is always recomputed, because its logits are needed.

**Speculative decoding** (`spec_decode.py`). The draft model has its own KV cache indexed by the *same* block ids, so
one block table serves both models. Each step the draft catches up on accepted tokens, proposes k tokens, and
the target scores `[last token, d1..dk]` as one (k+1)-token segment. Greedy requests accept while the tokens are
equal. Sampled requests use rejection sampling: accept d_i with probability min(1, p/q), otherwise sample from
norm(max(0, p − q)). This keeps the output distribution identical to the target model's. A full accept earns a bonus token.

**Quantization** (`layers/quant.py`, `kernels/quant_matmul.py`). INT8 is symmetric per output channel. INT4 is
asymmetric and group-wise (64 weights per scale/zero), round-to-nearest, with two weights per byte. On GPU, Triton
W8A16/W4A16 kernels load the packed weights and dequantize them in registers inside each matmul tile, so the full-precision
weight never exists in memory. The CPU path uses PyTorch's packed int8/int4 kernels.

**Triton paged attention** (`kernels/paged_attention.py`). One kernel for prefill and decode. A program owns a tile of
query tokens of one sequence for one KV head, and stacks all query heads of that GQA group as rows, so K/V are loaded
once per group. It walks the block table and uses online softmax (running max and sum) with causal masking at the
diagonal.

**CUDA graphs.** Decode-only batches are padded to a bucket size (1, 2, 4, ... 128) and replayed from captured
graphs. For a 0.5B model, kernel-launch overhead is otherwise a large share of each decode step.

**Multi-LoRA** (`layers/lora.py`, `kernels/lora.py`). Adapters are stacked in slots
(`A: [slots, n_sub*r, in]`, `B: [slots, out, r]`), allocated before the KV pool is sized. The base matmul runs once for
the whole batch. Two Triton kernels then add `s * (x A^T) B^T`, where every token reads its own adapter by slot id, so the
cost does not depend on how many different adapters are in the batch (on CPU it loops over the adapters in the batch
instead). Fused q/k/v and gate/up projections are handled by splitting the output columns. Prefix-cache hashes include
the adapter id.

**Streaming server** (`entrypoints/`). A background thread runs `engine.step()` in a loop. Each HTTP request gets an
asyncio queue fed via `call_soon_threadsafe`, and a client that disconnects aborts its request. Incremental
detokenization holds back incomplete UTF-8 characters and any text that could still become a stop string, so a stop
string never leaks to the client. The engine is also *built* on that thread. On CPU, a second thread running PyTorch
ops gets a second OpenMP thread pool, and with more OpenMP threads than cores, GNU OpenMP stops spin-waiting. That
cost about 30% per decode step until I found it.

## Quick start

```bash
pip install -e ".[dev]"            # add ".[gpu]" for Triton on a CUDA machine
```

```python
from minivllm import LLM, SamplingParams

llm = LLM("Qwen/Qwen2.5-0.5B-Instruct")                       # quantization="int8" | "int4"
outs = llm.chat([[{"role": "user", "content": "Explain paged attention in one sentence."}]],
                SamplingParams(max_tokens=64, temperature=0.7, top_p=0.9))
print(outs[0].outputs[0].text)
```

```bash
python -m minivllm.entrypoints.api_server --model Qwen/Qwen2.5-0.5B-Instruct --port 8000
#   --quantization int4 | --speculative-model Qwen/Qwen2.5-0.5B-Instruct (with a 1.5B target)
#   --lora-modules sql=path/to/peft_adapter chat=org/adapter-repo
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="none")
for chunk in client.chat.completions.create(model="Qwen2.5-0.5B-Instruct", stream=True,
                                            messages=[{"role": "user", "content": "Hi!"}]):
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

Benchmarks, all with one command (sizes adapt to GPU or CPU, and vLLM is included when installed):

```bash
bash benchmarks/run_all.sh          # results/<gpu|cpu>/*.json, docs/img/<gpu|cpu>_*.png, results/<tag>/summary.md
```

On a free Colab or Kaggle T4, `notebooks/gpu_benchmarks.ipynb` installs everything, runs the tests on the GPU and then
the benchmarks, including vLLM.

## Layout

```
minivllm/
  engine.py            step loop, LLM / LLMEngine API, memory planning
  scheduler.py         continuous batching, chunked prefill, preemption
  block_manager.py     paged KV blocks, prefix-cache hash chains, LRU
  model_runner.py      flattened batch -> tensors, KV pool, CUDA graphs
  spec_decode.py       draft / verify / rejection sampling
  sampler.py           temperature, top-k/p, min-p, penalties, per-request seeds
  detokenizer.py       incremental detokenization, stop strings
  models/              Llama / Qwen2 / Qwen3 (fused qkv, gate_up), safetensors loader
  layers/              attention (paged, torch reference), rotary, RMSNorm, quant, LoRA
  kernels/             Triton: paged attention, W8A16 / W4A16 matmul, multi-LoRA shrink/expand
  entrypoints/         async engine, OpenAI-compatible FastAPI server
tests/                 HF parity + unit tests
benchmarks/            offline, serving, feature benchmarks, HF baseline server, charts
notebooks/             GPU run on Colab / Kaggle
```

## Limitations and next steps

- **GPU numbers are pending** (see above). The quantized matmul kernels have no split-K yet, so small decode batches
  may leave much of the GPU idle on the narrow layers.
- **INT4 is round-to-nearest.** GPTQ- or AWQ-style calibration should recover most of the +17% perplexity.
- **Preemption recomputes** the preempted request instead of swapping its KV blocks to CPU memory.
- **Multi-LoRA on CPU** loops over the adapters in a batch, which costs 32% with 50 adapters. The GPU path uses one
  kernel per layer, whatever the adapter count. Decode batches that use adapters do not use CUDA graphs yet.
- **Not implemented:** tensor parallelism, beam search, multimodal models, FP8 KV cache, tree-based speculation
  (Medusa / EAGLE).
