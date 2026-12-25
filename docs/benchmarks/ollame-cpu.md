# Ollame (`go` CPU backend) — GSM8K Benchmark

Benchmark results for **Ollame** (`0.1.0-ollame`, pure-Go GoMLX `go` CPU backend — zero CGo, built with `GOEXPERIMENT=simd` on Go `1.27.4` with AVX-512) evaluated on **GSM8K** (`--limit 20`) using EleutherAI's `lm-evaluation-harness` (`lm_eval 0.4.13`), alongside a direct comparison with [Ollama (`llama.cpp` CPU)](ollama-cpu.md).

## Test Environment

| Component | Details |
|---|---|
| **Engine** | Ollame `0.1.0-ollame` (`GOMLX_BACKEND=go` — `Go Portable Compute Backend (linux/amd64, SIMD, AVX2, AVX512, parallelism=16)`, built with `GOEXPERIMENT=simd`, Go `1.27.4`) |
| **CPU** | AMD Ryzen 9 9950X3D 16-Core Processor (32 threads, AVX-512 / AVX-512 BF16 / AVX-512 VNNI) |
| **RAM** | 59 GiB system memory |
| **OS** | Linux `7.3.0-11-generic` (`x86_64`) |
| **Harness** | `lm_eval 0.4.13` via [bench_gsm8k.py](bench_gsm8k.py) |
| **Date (UTC)** | 2026-12-25 |

## Methodology

Identical harness, dataset, prompts, and sampling settings as [ollama-cpu.md](ollama-cpu.md):

- **Task**: `gsm8k` (5-shot, `--limit 20`, `lm_eval` default seed `1234`)
- **Decoding**: Raw completion (`/api/generate` with `raw: true`), greedy (`temperature=0.0`), `max_gen_toks=512`, `num_ctx=4096`, `num_concurrent=1`, standard `gsm8k` stop sequences (`["Question:", "</s>", "<|im_end|>"]`).
- **Warmup & isolation**: Each model runs a short ~180-token warmup request before timed evaluation to separate cold load from steady-state inference, and is unloaded (`keep_alive: 0`) before loading the next model. Default in-memory KV-cache tiers remain enabled (`max_vram=512 MiB`, `max_ram=2 GiB`, matching Ollama's in-memory prefix cache) with `--kv-max-disk 0` to prevent stale Tier-3 disk hits from prior CUDA runs; all 60 evaluated prompts ran 100% uncached (`cached_prompt_tokens=0`).
- **Metrics**:
  - **GSM8K Strict / Flexible**: Standard `lm_eval` `exact_match,strict-match` and `exact_match,flexible-extract` (± standard error; wider error bars than `--limit 100` due to 20 questions).
  - **Prefill (tok/s)**: `sum(prompt_eval_count) / sum(prompt_eval_duration)` across all 20 questions.
  - **Decode (tok/s)**: `sum(eval_count) / sum(eval_duration)` across all 20 questions.
  - **End-to-End Gen (tok/s)**: `sum(eval_count) / inference_wall_s` (total sequential HTTP inference time across all 20 questions, excluding `lm_eval` dataset loading).

### Reproducibility Command

```bash
GOEXPERIMENT=simd go build -o /tmp/ollame ./cmd/ollame
GOMLX_BACKEND=go /tmp/ollame serve --backend go --kv-max-disk 0 &

python docs/benchmarks/bench_gsm8k.py \
  --target http://127.0.0.1:11434 \
  --engine ollame-go \
  --models \
    ggml-org/Qwen3.5-4B-GGUF:Q4_K_M \
    google/gemma-4-E2B-it \
    meta-models/Muse-Glimmer-1.5-30B-GGUF \
  --limit 20 \
  --json-out /tmp/ollame-go-clean.json
```

---

## Results Summary

| Model | Quantization | GSM8K Strict | GSM8K Flexible | Prefill (tok/s) | Decode (tok/s) | E2E Gen (tok/s) | Inference Wall (20 Q) | Mean / P50 / P95 Latency |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`ggml-org/Qwen3.5-4B-GGUF:Q4_K_M`** | `Q4_K_M` | **75.0%** (±9.9%) | **70.0%** (±10.5%) | **896.4** | 17.4 | **15.7** | 233.9 s | 11.70 s / 10.76 s / 28.41 s |
| **`google/gemma-4-E2B-it`** | `BF16` (SafeTensors) | 35.0% (±10.9%) | 45.0% (±11.4%) | 1,131.4 | 11.5 | 10.8 | 290.8 s | 14.54 s / 11.30 s / 47.22 s |
| **`meta-models/Muse-Glimmer-1.5-30B-GGUF`** | `Q4_K_S` + DFlash2 (`Q4_K_M`) | **90.0%** (±6.9%) | **90.0%** (±6.9%) | **171.4** | **17.1** | **9.6** | **231.5 s** | 11.57 s / 11.41 s / 17.95 s |

---

## Side-by-Side Comparison: Ollame (`go` CPU) vs. Ollama (`llama.cpp` CPU)

| Model | Metric | Ollama (`0.40.25` CPU) | Ollame (`go` CPU) | Ratio / Delta |
|---|---|---:|---:|---:|
| **Qwen3.5 4B** (`Q4_K_M`) | GSM8K Strict / Flex | 60.0% / 65.0% | **75.0% / 70.0%** | **+15.0 / +5.0 pp** |
| | Prefill (tok/s) | 470.3 | **896.4** | **1.91× faster** |
| | Decode (tok/s) | **18.4** | 17.4 | 0.95× |
| | E2E Gen (tok/s) | 14.8 | **15.7** | **1.06× faster** |
| | Inference Wall (20 Q) | **224.0 s** | 233.9 s | 0.96× *(+10.3% more gen tokens)* |
| **Gemma 4 E2B** (`BF16`) | GSM8K Strict / Flex | **45.0% / 50.0%** | 35.0% / 45.0% | -10.0 / -5.0 pp |
| | Prefill (tok/s) | **2,102.6** | 1,131.4 | 0.54× |
| | Decode (tok/s) | **12.0** | 11.5 | 0.96× |
| | E2E Gen (tok/s) | **11.6** | 10.8 | 0.93× |
| | Inference Wall (20 Q) | **273.3 s** | 290.8 s | 0.94× |
| **Muse Glimmer 1.5 30B** (`Q4_K_S` + DFlash2) | GSM8K Strict / Flex | 90.0% / 90.0% | **90.0% / 90.0%** | **0.0 / 0.0 pp** |
| | Prefill (tok/s) | 74.0 | **171.4** | **2.32× faster** |
| | Decode (tok/s) | 10.8 | **17.1** | **1.59× faster** |
| | E2E Gen (tok/s) | 5.0 | **9.6** | **1.91× faster** |
| | Inference Wall (20 Q) | 437.2 s | **231.5 s** | **1.89× faster** |

---

## Detailed Breakdown

### 1. `ggml-org/Qwen3.5-4B-GGUF:Q4_K_M` (`Q4_K_M`)

- **Cold warmup / load**: 4.69 s total (`load_duration`: 2.16 s)
- **Memory**: `size_vram`: 0 B (100% CPU), `/api/ps` `size`: 3.15 GiB (`kv_dtype=Float32`)
- **Accuracy**: `75.0%` strict match (`±9.93%`), `70.0%` flexible extract (`±10.51%`)
- **Tokens evaluated**: 20,183 prompt tokens (in 22.52 s -> **896.4 tok/s**), 3,665 generated tokens (in 210.80 s -> **17.4 tok/s**, avg 183.3 tokens/question, 0 truncated at 512)
- **Inference wall time**: 233.93 s (`lm_eval` total incl. dataset load: 238.67 s)
- **Latency per question**: mean 11.70 s, p50 10.76 s, p95 28.41 s

### 2. `google/gemma-4-E2B-it` (`BF16` SafeTensors)

- **Cold warmup / load**: 8.64 s total (`load_duration`: 4.20 s)
- **Memory**: `size_vram`: 0 B (100% CPU), `/api/ps` `size`: 8.62 GiB (`kv_dtype=BFloat16`)
- **Accuracy**: `35.0%` strict match (`±10.94%`), `45.0%` flexible extract (`±11.41%`)
- **Tokens evaluated**: 20,086 prompt tokens (in 17.75 s -> **1,131.4 tok/s**), 3,130 generated tokens (in 272.68 s -> **11.5 tok/s**, avg 156.5 tokens/question, 2 truncated at 512)
- **Inference wall time**: 290.78 s (`lm_eval` total incl. dataset load: 294.11 s)
- **Latency per question**: mean 14.54 s, p50 11.30 s, p95 47.22 s

### 3. `meta-models/Muse-Glimmer-1.5-30B-GGUF` (`Q4_K_S` + DFlash2 `Q4_K_M`, block size 16)

- **Cold warmup / load**: 25.81 s total (`load_duration`: 11.61 s)
- **Memory**: `size_vram`: 0 B (100% CPU), `/api/ps` `size`: 14.60 GiB weights (`kv_dtype=Float32`)
- **Accuracy**: `90.0%` strict match (`±6.88%`), `90.0%` flexible extract (`±6.88%`)
- **Tokens evaluated**: 17,233 prompt tokens (in 100.53 s -> **171.4 tok/s**), 2,217 generated tokens (in 129.63 s -> **17.1 tok/s**, avg 110.9 tokens/question, 0 truncated at 512)
- **Inference wall time**: 231.46 s (`lm_eval` total incl. dataset load: 235.94 s)
- **Latency per question**: mean 11.57 s, p50 11.41 s, p95 17.95 s

---

## Key Observations

1. **1.24× faster overall across all 60 CPU GSM8K questions**: Pure-Go Ollame (`go` backend with Go `1.27.4` `GOEXPERIMENT=simd` AVX-512, zero CGo, in-memory KV-cache enabled) completes all 60 questions in **756.2 s** total inference wall time vs. Ollama's **934.4 s** (`llama.cpp` CPU).
2. **Muse Glimmer 1.5 30B (Q4_K_S + DFlash2) — 1.89× faster end-to-end on CPU**: Ollame outperforms Ollama across the board with **2.32× faster prefill** (**171.4 vs. 74.0 tok/s**), **1.59× faster decode** (**17.1 vs. 10.8 tok/s**), and **1.89× faster wall time** (**231.5 s vs. 437.2 s**), while matching **90.0%** GSM8K accuracy.
3. **Qwen3.5 4B (Q4_K_M) — 1.91× faster prefill, parity on decode**: Ollame delivers **896.4 vs. 470.3 tok/s** on prefill (**1.91× faster**), **17.4 vs. 18.4 tok/s** on decode (0.95×), higher end-to-end gen throughput (**15.7 vs. 14.8 tok/s**, **1.06×**), and **+15 pp** strict GSM8K accuracy (**75.0% vs. 60.0%**; Ollama's built-in `qwen3.5:4b` Modelfile applies `presence_penalty = 1.5`).
4. **Gemma 4 E2B (BF16) — parity on decode, BF16 prefill headroom**: Decode is within 4% of `llama.cpp` (**11.5 vs. 12.0 tok/s**), while BF16 prefill is currently **0.54×** (`1,131.4` vs. `2,102.6 tok/s`) — a clear target for AVX-512 BF16 GEMM optimization in GoMLX's `go` backend.
