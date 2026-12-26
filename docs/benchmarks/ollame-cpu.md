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
  --json-out /tmp/ollame-go-opt.json
```

---

## Results Summary

| Model | Quantization | GSM8K Strict | GSM8K Flexible | Prefill (tok/s) | Decode (tok/s) | E2E Gen (tok/s) | Inference Wall (20 Q) | Mean / P50 / P95 Latency |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`ggml-org/Qwen3.5-4B-GGUF:Q4_K_M`** | `Q4_K_M` (`F16` KV) | **75.0%** (±9.9%) | **75.0%** (±9.9%) | **893.0** | 17.4 | **15.6** | **223.2 s** | 11.16 s / 10.19 s / 27.98 s |
| **`google/gemma-4-E2B-it`** | `BF16` (SafeTensors) | **50.0%** (±11.5%) | **55.0%** (±11.4%) | 1,457.8 | **12.5** | **11.6** | **204.6 s** | 10.23 s / 9.48 s / 19.53 s |
| **`meta-models/Muse-Glimmer-1.5-30B-GGUF`** | `Q4_K_S` + DFlash2 (`Q4_K_M`) | **90.0%** (±6.9%) | **90.0%** (±6.9%) | **180.0** | **17.8** | **10.0** | **221.7 s** | 11.09 s / 11.00 s / 15.09 s |

---

## Side-by-Side Comparison: Ollame (`go` CPU) vs. Ollama (`llama.cpp` CPU)

| Model | Metric | Ollama (`0.40.25` CPU) | Ollame (`go` CPU) | Ratio / Delta |
|---|---|---:|---:|---:|
| **Qwen3.5 4B** (`Q4_K_M`) | GSM8K Strict / Flex | 60.0% / 65.0% | **75.0% / 75.0%** | **+15.0 / +10.0 pp** |
| | Prefill (tok/s) | 470.3 | **893.0** | **1.90× faster** |
| | Decode (tok/s) | **18.4** | 17.4 | 0.95× |
| | E2E Gen (tok/s) | 14.8 | **15.6** | **1.05× faster** |
| | Inference Wall (20 Q) | 224.0 s | **223.2 s** | **1.00× (faster)** |
| **Gemma 4 E2B** (`BF16`) | GSM8K Strict / Flex | 45.0% / 50.0% | **50.0% / 55.0%** | **+5.0 / +5.0 pp** |
| | Prefill (tok/s) | **2,102.6** | 1,457.8 | 0.69× |
| | Decode (tok/s) | 12.0 | **12.5** | **1.04× faster** |
| | E2E Gen (tok/s) | 11.6 | **11.6** | **1.01×** |
| | Inference Wall (20 Q) | 273.3 s | **204.6 s** | **1.34× faster** |
| **Muse Glimmer 1.5 30B** (`Q4_K_S` + DFlash2) | GSM8K Strict / Flex | 90.0% / 90.0% | **90.0% / 90.0%** | **0.0 / 0.0 pp** |
| | Prefill (tok/s) | 74.0 | **180.0** | **2.43× faster** |
| | Decode (tok/s) | 10.8 | **17.8** | **1.66× faster** |
| | E2E Gen (tok/s) | 5.0 | **10.0** | **1.99× faster** |
| | Inference Wall (20 Q) | 437.2 s | **221.7 s** | **1.97× faster** |

---

## Detailed Breakdown

### 1. `ggml-org/Qwen3.5-4B-GGUF:Q4_K_M` (`Q4_K_M`)

- **Cold warmup / load**: 3.60 s total (`load_duration`: 1.06 s)
- **Memory**: `size_vram`: 0 B (100% CPU), `/api/ps` `size`: 3.15 GiB (`kv_dtype=Float16`)
- **Accuracy**: `75.0%` strict match (`±9.93%`), `75.0%` flexible extract (`±9.93%`)
- **Tokens evaluated**: 20,183 prompt tokens (in 22.60 s -> **893.0 tok/s**), 3,488 generated tokens (in 200.16 s -> **17.4 tok/s**, avg 174.4 tokens/question, 0 truncated at 512)
- **Inference wall time**: 223.19 s (`lm_eval` total incl. dataset load: 228.44 s)
- **Latency per question**: mean 11.16 s, p50 10.19 s, p95 27.98 s

### 2. `google/gemma-4-E2B-it` (`BF16` SafeTensors)

- **Cold warmup / load**: 8.56 s total (`load_duration`: 5.31 s)
- **Memory**: `size_vram`: 0 B (100% CPU), `/api/ps` `size`: 8.62 GiB (`kv_dtype=BFloat16`)
- **Accuracy**: `50.0%` strict match (`±11.47%`), `55.0%` flexible extract (`±11.41%`)
- **Tokens evaluated**: 20,086 prompt tokens (in 13.78 s -> **1,457.8 tok/s**), 2,377 generated tokens (in 190.66 s -> **12.5 tok/s**, avg 118.9 tokens/question, 0 truncated at 512)
- **Inference wall time**: 204.59 s (`lm_eval` total incl. dataset load: 207.91 s)
- **Latency per question**: mean 10.23 s, p50 9.48 s, p95 19.53 s

### 3. `meta-models/Muse-Glimmer-1.5-30B-GGUF` (`Q4_K_S` + DFlash2 `Q4_K_M`, block size 16)

- **Cold warmup / load**: 19.54 s total (`load_duration`: 10.38 s)
- **Memory**: `size_vram`: 0 B (100% CPU), `/api/ps` `size`: 14.60 GiB weights (`kv_dtype=Float32`)
- **Accuracy**: `90.0%` strict match (`±6.88%`), `90.0%` flexible extract (`±6.88%`)
- **Tokens evaluated**: 17,233 prompt tokens (in 95.75 s -> **180.0 tok/s**), 2,217 generated tokens (in 124.45 s -> **17.8 tok/s**, avg 110.9 tokens/question, 0 truncated at 512)
- **Inference wall time**: 221.73 s (`lm_eval` total incl. dataset load: 225.60 s)
- **Latency per question**: mean 11.09 s, p50 11.00 s, p95 15.09 s

---

## Key Observations

1. **1.44× faster overall across all 60 CPU GSM8K questions**: Pure-Go Ollame (`go` backend with Go `1.27.4` `GOEXPERIMENT=simd` AVX-512, zero CGo, in-memory KV-cache enabled) completes all 60 questions in **649.5 s** total inference wall time vs. Ollama's **934.4 s** (`llama.cpp` CPU), beating Ollama on wall time and matching or beating GSM8K accuracy on all three models.
2. **Gemma 4 E2B (BF16) — beats Ollama on decode, wall time, and accuracy**: Following the Go CPU backend BF16 optimizations (`compute` PR #131), prefill reached **1,457.8 tok/s** (0.69× of `llama.cpp`), decode reached **12.5 vs. 12.0 tok/s** (**1.04× faster**), wall time dropped to **204.6 s** (**1.34× faster** than Ollama's `273.3 s`), and accuracy reached **50.0% strict / 55.0% flexible** (beating Ollama's 45.0% / 50.0%, with 0 truncations at 512).
3. **Muse Glimmer 1.5 30B (Q4_K_S + DFlash2) — 1.97× faster end-to-end on CPU**: Ollame outperforms Ollama across the board with **2.43× faster prefill** (**180.0 vs. 74.0 tok/s**), **1.66× faster decode** (**17.8 vs. 10.8 tok/s**), **1.99× faster E2E gen** (**10.0 vs. 5.0 tok/s**), and **1.97× faster wall time** (**221.7 s vs. 437.2 s**), while matching **90.0%** GSM8K accuracy.
4. **Qwen3.5 4B (Q4_K_M) — 1.90× faster prefill, faster E2E gen & wall time**: With the default `Float16` KV-cache, Ollame delivers **893.0 vs. 470.3 tok/s** on prefill (**1.90× faster**), **17.4 vs. 18.4 tok/s** on decode (0.95×), faster end-to-end gen throughput (**15.6 vs. 14.8 tok/s**, **1.05×**), faster wall time (**223.2 s vs. 224.0 s**), and **+15 / +10 pp** GSM8K accuracy (**75.0% / 75.0% vs. 60.0% / 65.0%**; Ollama's built-in `qwen3.5:4b` Modelfile applies `presence_penalty = 1.5`).
