## Results (CPU: CPU only, 4 threads)

### Offline throughput (output tokens/s)

| system | B=1 | B=8 | B=32 | B=64 |
|---|---|---|---|---|
| HF generate() | 21 | 47 | 104 | 117 |
| mini-vLLM | 23 | 85 | 146 | 187 |

### Online serving

| system | rate (req/s) | output tok/s | TTFT p50 | TTFT p99 | TPOT p50 |
|---|---|---|---|---|---|
| HF generate() | 0.25 | 15 | 5.91s | 10.88s | 63 ms |
| HF generate() | 0.5 | 16 | 29.65s | 45.66s | 57 ms |
| HF generate() | 1.0 | 18 | 59.19s | 125.18s | 52 ms |
| HF generate() | 2.0 | 18 | 78.03s | 171.71s | 52 ms |
| mini-vLLM | 0.25 | 19 | 0.21s | 0.27s | 68 ms |
| mini-vLLM | 0.5 | 31 | 0.15s | 0.46s | 74 ms |
| mini-vLLM | 1.0 | 79 | 0.15s | 0.31s | 79 ms |
| mini-vLLM | 2.0 | 119 | 0.15s | 0.36s | 96 ms |

### Peak KV-cache memory (MiB)

| max concurrent seqs | HF generate() | mini-vLLM (paged) | saving |
|---|---|---|---|
| 1 | 8 | 8 | 1.0x |
| 8 | 70 | 47 | 1.5x |
| 32 | 282 | 163 | 1.7x |
| 64 | 574 | 260 | 2.2x |

### Prefix caching (TTFT)

| shared prefix | caching off | caching on | speed-up |
|---|---|---|---|
| 256 | 159 ms | 69 ms | 2.3x |
| 1024 | 525 ms | 78 ms | 6.7x |
| 2048 | 1094 ms | 81 ms | 13.4x |

### Speculative decoding

Target Qwen2.5-1.5B-Instruct, draft Qwen2.5-0.5B-Instruct, batch size 1.

| config | tok/s | acceptance | tokens per target pass |
|---|---|---|---|
| target only | 11.3 | - | 1.00 |
| draft k=2 | 10.7 | 76% | 2.51 |
| draft k=4 | 11.9 | 68% | 3.73 |
| draft k=6 | 10.7 | 55% | 4.31 |

### Quantization

| format | weights | wikitext-2 ppl | decode tok/s (batch 1) | decode tok/s (batch 16) |
|---|---|---|---|---|
| bf16 | 942 MiB | 17.430 | 21.0 | 162.8 |
| int8 | 473 MiB | 17.367 | 20.9 | 71.8 |
| int4 g128 | 322 MiB | 21.454 | 30.6 | 83.7 |
| int4 g64 | 344 MiB | 20.331 | 27.4 | 78.7 |

### Multi-LoRA serving

50 adapters (rank 8, q_proj, v_proj), loaded in 0.2s.

| setup | output tok/s |
|---|---|
| base model, no LoRA support | 195 |
| LoRA engine, base requests | 201 |
| 1 adapter for all requests | 191 |
| 50 adapters, round-robin | 130 |
