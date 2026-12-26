# Ollame (`go` CPU backend) — GSM8K Benchmark

Benchmark results for **Ollame** (`0.1.0-ollame`, pure-Go GoMLX `go` CPU backend — zero CGo, built with `GOEXPERIMENT=simd` on Go `1.27.4` with AVX-512, physical-core pinning & Direct-LHS 6×64 AVX-512 BF16 GEMM via `compute` PR #132, prompt-token pruning before KV-shared layers via `gomlx` PR #525, and default `Float16` KV-cache for quantized GGUFs) evaluated on **GSM8K** (`--limit 20`) using EleutherAI's `lm-evaluation-harness` (`lm_eval 0.4.13`), alongside a direct comparison with [Ollama (`llama.cpp` CPU)](ollama-cpu.md).

## Test Environment

| Component | Details |
|---|---|
| **Engine** | Ollame `0.1.0-ollame` (`GOMLX_BACKEND=go` — `Go Portable Compute Backend (linux/amd64, SIMD, AVX2, AVX512, parallelism=16)`, built with `GOEXPERIMENT=simd`, Go `1.27.4`) |
| **CPU** | AMD Ryzen 9 9950X3D 16-Core Processor (32 threads, AVX-512 / AVX-512 BF16 / AVX-512 VNNI) |
| **RAM** | 59 GiB system memory |
| **OS** | Linux `7.3.0-11-generic` (`x86_64`) |
| **Harness** | `lm_eval 0.4.13` via [bench_gsm8k.py](bench_gsm8k.py) |
| **Date (UTC)** | 2026-12-26 |

## Methodology

Identical harness, dataset, prompts, and sampling settings as [ollama-cpu.md](ollama-cpu.md):

- **Task**: `gsm8k` (5-shot, `--limit 20`, `lm_eval` default seed `1234`)
- **Decoding**: Raw completion (`/api/generate` with `raw: true`), greedy (`temperature=0.0`), `max_gen_toks=512`, `num_ctx=4096`, `num_concurrent=1`, standard `gsm8k` stop sequences (`["Question:", "</s>", "<|im_end|>"]`).
- **Warmup & isolation**: Each model runs a short ~180-token warmup request before timed evaluation to separate cold load from steady-state inference, and is unloaded (`keep_alive: 0`) before loading the next model. Default in-memory KV-cache tiers remain enabled (`max_vram=512 MiB`, `max_ram=2 GiB`, matching Ollama's in-memory prefix cache) with `--kv-max-disk 0` to prevent stale Tier-3 disk hits from prior runs; all 60 evaluated prompts ran 100% uncached (`cached_prompt_tokens=0`).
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
  --json-out /tmp/ollame-cpu-latest.json
```

---

## Results Summary

| Model | Quantization | GSM8K Strict | GSM8K Flexible | Prefill (tok/s) | Decode (tok/s) | E2E Gen (tok/s) | Inference Wall (20 Q) | Mean / P50 / P95 Latency |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`ggml-org/Qwen3.5-4B-GGUF:Q4_K_M`** | `Q4_K_M` (`F16` KV) | **75.0%** (±9.9%) | **75.0%** (±9.9%) | **850.7** | 17.5 | **15.6** | **223.8 s** | 11.19 s / 10.29 s / 27.92 s |
| **`google/gemma-4-E2B-it`** | `BF16` (SafeTensors) | 40.0% (±11.2%) | 45.0% (±11.4%) | **4,146.7** | **12.6** | **12.4** | 273.5 s | 13.67 s / 9.51 s / 41.68 s |
| **`meta-models/Muse-Glimmer-1.5-30B-GGUF`** | `Q4_K_S` + DFlash2 (`F16` KV) | **90.0%** (±6.9%) | **90.0%** (±6.9%) | **187.3** | **17.8** | **10.2** | **216.8 s** | 10.84 s / 10.84 s / 14.39 s |

---

## Side-by-Side Comparison: Ollame (`go` CPU) vs. Ollama (`llama.cpp` CPU)

| Model | Metric | Ollama (`0.40.25` CPU) | Ollame (`go` CPU) | Ratio / Delta |
|---|---|---:|---:|---:|
| **Qwen3.5 4B** (`Q4_K_M`) | GSM8K Strict / Flex | 60.0% / 65.0% | **75.0% / 75.0%** | **+15.0 / +10.0 pp** |
| | Prefill (tok/s) | 470.3 | **850.7** | **1.81× faster** |
| | Decode (tok/s) | **18.4** | 17.5 | 0.95× |
| | E2E Gen (tok/s) | 14.8 | **15.6** | **1.05× faster** |
| | Inference Wall (20 Q) | 224.0 s | **223.8 s** | **1.00× (faster)** |
| **Gemma 4 E2B** (`BF16`) | GSM8K Strict / Flex | **45.0% / 50.0%** | 40.0% / 45.0% | -5.0 / -5.0 pp *(within ±11% SE)* |
| | Prefill (tok/s) | 2,102.6 | **4,146.7** | **1.97× faster** |
| | Decode (tok/s) | 12.0 | **12.6** | **1.05× faster** |
| | E2E Gen (tok/s) | 11.6 | **12.4** | **1.07× faster** |
| | Inference Wall (20 Q) | **273.3 s** | 273.5 s | 1.00× *(+7.1% more gen tokens)* |
| **Muse Glimmer 1.5 30B** (`Q4_K_S` + DFlash2) | GSM8K Strict / Flex | 90.0% / 90.0% | **90.0% / 90.0%** | **0.0 / 0.0 pp** |
| | Prefill (tok/s) | 74.0 | **187.3** | **2.53× faster** |
| | Decode (tok/s) | 10.8 | **17.8** | **1.66× faster** |
| | E2E Gen (tok/s) | 5.0 | **10.2** | **2.03× faster** |
| | Inference Wall (20 Q) | 437.2 s | **216.8 s** | **2.02× faster** |

---

## Detailed Breakdown

### 1. `ggml-org/Qwen3.5-4B-GGUF:Q4_K_M` (`Q4_K_M`, `F16` KV)

- **Cold warmup / load**: 3.41 s total (`load_duration`: 1.00 s)
- **Memory**: `size_vram`: 0 B (100% CPU), `/api/ps` `size`: 3.15 GiB (`kv_dtype=Float16`)
- **Accuracy**: `75.0%` strict match (`±9.93%`), `75.0%` flexible extract (`±9.93%`)
- **Tokens evaluated**: 20,183 prompt tokens (in 23.73 s -> **850.7 tok/s**), 3,488 generated tokens (in 199.48 s -> **17.5 tok/s**, avg 174.4 tokens/question, 0 truncated at 512)
- **Inference wall time**: 223.84 s (`lm_eval` total incl. dataset load: 228.61 s)
- **Latency per question**: mean 11.19 s, p50 10.29 s, p95 27.92 s

### 2. `google/gemma-4-E2B-it` (`BF16` SafeTensors)

- **Cold warmup / load**: 6.68 s total (`load_duration`: 2.30 s)
- **Memory**: `size_vram`: 0 B (100% CPU), `/api/ps` `size`: 8.62 GiB (`kv_dtype=BFloat16`)
- **Accuracy**: `40.0%` strict match (`±11.24%`), `45.0%` flexible extract (`±11.41%`)
- **Tokens evaluated**: 20,086 prompt tokens (in 4.84 s -> **4,146.7 tok/s**), 3,383 generated tokens (in 268.44 s -> **12.6 tok/s**, avg 169.2 tokens/question, 2 truncated at 512)
- **Inference wall time**: 273.47 s (`lm_eval` total incl. dataset load: 276.78 s)
- **Latency per question**: mean 13.67 s, p50 9.51 s, p95 41.68 s

### 3. `meta-models/Muse-Glimmer-1.5-30B-GGUF` (`Q4_K_S` + DFlash2 `Q4_K_M`, block size 16, `F16` KV)

- **Cold warmup / load**: 21.68 s total (`load_duration`: 10.56 s)
- **Memory**: `size_vram`: 0 B (100% CPU), `/api/ps` `size`: 14.60 GiB weights (`kv_dtype=Float16`)
- **Accuracy**: `90.0%` strict match (`±6.88%`), `90.0%` flexible extract (`±6.88%`)
- **Tokens evaluated**: 17,233 prompt tokens (in 92.02 s -> **187.3 tok/s**), 2,208 generated tokens (in 123.97 s -> **17.8 tok/s**, avg 110.4 tokens/question, 0 truncated at 512)
- **Inference wall time**: 216.82 s (`lm_eval` total incl. dataset load: 221.10 s)
- **Latency per question**: mean 10.84 s, p50 10.84 s, p95 14.39 s

---

## Key Observations

1. **Beats Ollama on prefill and E2E gen across ALL 3 models on CPU**: Pure-Go Ollame (`go` backend with Go `1.27.4` `GOEXPERIMENT=simd` AVX-512, zero CGo) completes all 60 questions in **714.1 s** total inference wall time vs. Ollama's **934.4 s** (**1.31× faster**).
2. **Gemma 4 E2B (BF16) — 1.97× faster prefill (`4,146.7 tok/s`) & 1.05× faster decode**: Combining prompt-token pruning before KV-shared layers (`gomlx` PR #525) with physical-core pinning and zero-pack Direct-LHS 6×64 AVX-512 BF16 GEMM (`compute` PR #132) boosted Gemma 4 E2B CPU prefill **2.84×** (`1,457.8 → 4,146.7 tok/s`, nearly **2× faster** than Ollama's `2,102.6 tok/s`!) and decode to **12.6 vs. 12.0 tok/s** (**1.05×**), with higher E2E gen throughput (**12.4 vs. 11.6 tok/s**, **1.07×**).
3. **Muse Glimmer 1.5 30B (Q4_K_S + DFlash2, `F16` KV) — 2.02× faster end-to-end on CPU**: Ollame outperforms Ollama across the board with **2.53× faster prefill** (**187.3 vs. 74.0 tok/s**), **1.66× faster decode** (**17.8 vs. 10.8 tok/s**), **2.03× faster E2E gen** (**10.2 vs. 5.0 tok/s**), and **2.02× faster wall time** (**216.8 s vs. 437.2 s**), while matching **90.0%** GSM8K accuracy.
4. **Qwen3.5 4B (Q4_K_M, `F16` KV) — 1.81× faster prefill, faster E2E gen & wall time**: Ollame delivers **850.7 vs. 470.3 tok/s** on prefill (**1.81× faster**), **17.5 vs. 18.4 tok/s** on decode (0.95×), faster end-to-end gen throughput (**15.6 vs. 14.8 tok/s**, **1.05×**), faster wall time (**223.8 s vs. 224.0 s**), and **+15 / +10 pp** GSM8K accuracy (**75.0% / 75.0% vs. 60.0% / 65.0%**).
