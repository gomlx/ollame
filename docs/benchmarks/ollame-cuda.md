# Ollame (`cuda` backend) — GSM8K Benchmark

Benchmark results for **Ollame** (`0.1.0-ollame`, pure-Go GoMLX `cuda` backend — zero CGo, 3-tier VRAM → RAM → Disk prefix KV-cache with on-device GoMLX slice/pad graphs) evaluated on **GSM8K** (`--limit 100`) using EleutherAI's `lm-evaluation-harness` (`lm_eval 0.4.13`), alongside a direct comparison with [Ollama (`llama.cpp` CUDA)](ollama-cuda.md).

## Test Environment

| Component | Details |
|---|---|
| **Engine** | Ollame `0.1.0-ollame` (`GOMLX_BACKEND=cuda` — `Pure-Go CUDA backend`, CUDA `13.5`, `sm_120`, 170 SMs) |
| **GPU** | NVIDIA GeForce RTX 5090 (32,607 MiB VRAM, Driver `620.73.04`) |
| **CPU** | AMD Ryzen 9 9950X3D 16-Core Processor |
| **OS** | Linux `7.3.0-11-generic` (`x86_64`) |
| **Harness** | `lm_eval 0.4.13` via [bench_gsm8k.py](bench_gsm8k.py) |
| **Date (UTC)** | 2026-12-25 |

## Methodology

Identical harness, dataset, prompts, and sampling settings as [ollama-cuda.md](ollama-cuda.md):

- **Task**: `gsm8k` (5-shot, `--limit 100`, `lm_eval` default seed `1234`)
- **Decoding**: Raw completion (`/api/generate` with `raw: true`), greedy (`temperature=0.0`), `max_gen_toks=512`, `num_ctx=4096`, `num_concurrent=1`, standard `gsm8k` stop sequences (`["Question:", "</s>", "<|im_end|>"]`).
- **Warmup & isolation**: Each model runs a short ~180-token warmup request before timed evaluation to separate cold load / graph compilation from steady-state inference, and is unloaded (`keep_alive: 0`) before loading the next model.
- **Metrics**:
  - **GSM8K Strict / Flexible**: Standard `lm_eval` `exact_match,strict-match` and `exact_match,flexible-extract` (± standard error).
  - **Prefill (tok/s)**: `sum(prompt_eval_count) / sum(prompt_eval_duration)` across all 100 questions.
  - **Decode (tok/s)**: `sum(eval_count) / sum(eval_duration)` across all 100 questions.
  - **End-to-End Gen (tok/s)**: `sum(eval_count) / inference_wall_s` (total sequential HTTP inference time across all 100 questions, excluding `lm_eval` dataset loading).

### Reproducibility Command

```bash
GOMLX_BACKEND=cuda ollame serve &

python docs/benchmarks/bench_gsm8k.py \
  --target http://127.0.0.1:11434 \
  --engine ollame-cuda \
  --models \
    ggml-org/Qwen3.5-4B-GGUF:Q4_K_M \
    google/gemma-4-E2B-it \
    meta-models/Muse-Glimmer-1.5-30B-GGUF \
  --limit 100 \
  --json-out /tmp/ollame-cuda.json
```

---

## Results Summary

| Model | Quantization | GSM8K Strict | GSM8K Flexible | Prefill (tok/s) | Decode (tok/s) | E2E Gen (tok/s) | Inference Wall (100 Q) | Mean / P50 / P95 Latency | Peak GPU VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| **`ggml-org/Qwen3.5-4B-GGUF:Q4_K_M`** | `Q4_K_M` | **83.0%** (±3.8%) | **83.0%** (±3.8%) | **15,884.1** | **367.6** | **288.0** | **50.3 s** | 0.50 s / 0.48 s / 0.79 s | 6,877 MiB |
| **`google/gemma-4-E2B-it`** | `BF16` (SafeTensors) | **49.0%** (±5.0%) | **52.0%** (±5.0%) | **33,895.6** | **256.2** | **235.9** | **53.6 s** | 0.54 s / 0.43 s / 2.05 s | 11,821 MiB |
| **`meta-models/Muse-Glimmer-1.5-30B-GGUF`** | `Q4_K_S` + DFlash2 (`Q4_K_M`) | **95.0%** (±2.2%) | **95.0%** (±2.2%) | **4,517.9** | **356.5** | **185.9** | **51.5 s** | 0.51 s / 0.50 s / 0.72 s | 30,575 MiB |

---

## Side-by-Side Comparison: Ollame (`cuda`) vs. Ollama (`llama.cpp` CUDA)

| Model | Metric | Ollama (`0.40.25`) | Ollame (`cuda`) | Ratio / Delta |
|---|---|---:|---:|---:|
| **Qwen3.5 4B** (`Q4_K_M`) | GSM8K Strict / Flex | 75.0% / 76.0% | **83.0% / 83.0%** | **+8.0 / +7.0 pp** |
| | Prefill (tok/s) | 13,836.5 | **15,884.1** | **1.15× faster** |
| | Decode (tok/s) | 313.9 | **367.6** | **1.17× faster** |
| | E2E Gen (tok/s) | 259.9 | **288.0** | **1.11× faster** |
| | Inference Wall (100 Q) | 53.2 s | **50.3 s** | **1.06× faster** |
| **Gemma 4 E2B** (`BF16`) | GSM8K Strict / Flex | 47.0% / 50.0% | **49.0% / 52.0%** | **+2.0 / +2.0 pp** |
| | Prefill (tok/s) | 27,764.8 | **33,895.6** | **1.22× faster** |
| | Decode (tok/s) | 245.2 | **256.2** | **1.04× faster** |
| | E2E Gen (tok/s) | 227.3 | **235.9** | **1.04× faster** |
| | Inference Wall (100 Q) | 57.5 s | **53.6 s** | **1.07× faster** |
| **Muse Glimmer 1.5 30B** (`Q4_K_S` + DFlash2) | GSM8K Strict / Flex | 94.0% / 94.0% | **95.0% / 95.0%** | **+1.0 / +1.0 pp** |
| | Prefill (tok/s) | 3,525.6 | **4,517.9** | **1.28× faster** |
| | Decode (tok/s) | 276.2 | **356.5** | **1.29× faster** |
| | E2E Gen (tok/s) | 156.4 | **185.9** | **1.19× faster** |
| | Inference Wall (100 Q) | 61.3 s | **51.5 s** | **1.19× faster** |

---

## Detailed Breakdown

### 1. `ggml-org/Qwen3.5-4B-GGUF:Q4_K_M` (`Q4_K_M`)

- **Cold warmup / load**: 3.17 s total (`load_duration`: 2.62 s)
- **GPU memory**: 6,877 MiB (`nvidia-smi`), `size_vram`: 3.15 GiB (`kv_dtype=Float32`)
- **Accuracy**: `83.0%` strict match (`±3.78%`), `83.0%` flexible extract (`±3.78%`)
- **Tokens evaluated**: 102,942 prompt tokens (in 6.48 s -> **15,884.1 tok/s**), 14,493 generated tokens (in 39.43 s -> **367.6 tok/s**, avg 144.9 tokens/question, 0 truncated at 512)
- **Inference wall time**: 50.33 s (`lm_eval` total incl. dataset load: 55.10 s)
- **Latency per question**: mean 0.50 s, p50 0.48 s, p95 0.79 s

### 2. `google/gemma-4-E2B-it` (`BF16` SafeTensors)

- **Cold warmup / load**: 2.16 s total (`load_duration`: 1.93 s)
- **GPU memory**: 11,821 MiB (`nvidia-smi`), `size_vram`: 8.62 GiB (`kv_dtype=BFloat16`)
- **Accuracy**: `49.0%` strict match (`±5.02%`), `52.0%` flexible extract (`±5.02%`)
- **Tokens evaluated**: 102,569 prompt tokens (in 3.03 s -> **33,895.6 tok/s**), 12,642 generated tokens (in 49.35 s -> **256.2 tok/s**, avg 126.4 tokens/question, 6 truncated at 512)
- **Inference wall time**: 53.60 s (`lm_eval` total incl. dataset load: 57.11 s)
- **Latency per question**: mean 0.54 s, p50 0.43 s, p95 2.05 s

### 3. `meta-models/Muse-Glimmer-1.5-30B-GGUF` (`Q4_K_S` + DFlash2 `Q4_K_M`, block size 16)

- **Cold warmup / load**: 11.68 s total (`load_duration`: 11.34 s)
- **GPU memory**: 30,575 MiB (`nvidia-smi`), `size_vram`: 14.60 GiB weights (`kv_dtype=Float32`)
- **Accuracy**: `95.0%` strict match (`±2.19%`), `95.0%` flexible extract (`±2.19%`)
- **Tokens evaluated**: 88,799 prompt tokens (in 19.65 s -> **4,517.9 tok/s**), 9,572 generated tokens (in 26.85 s -> **356.5 tok/s**, avg 95.7 tokens/question, 0 truncated at 512)
- **Inference wall time**: 51.50 s (`lm_eval` total incl. dataset load: 56.21 s)
- **Latency per question**: mean 0.51 s, p50 0.50 s, p95 0.72 s

---

## Key Observations

1. **Clean sweep across all 3 models**: Ollame's pure-Go (`CGO_ENABLED=0`) GoMLX CUDA backend outperforms Ollama (`llama.cpp` CUDA) on **every single throughput and accuracy metric** across all three tested architectures — completing all 300 GSM8K questions in **155.4 s** total inference wall time vs. Ollama's **172.0 s**.
2. **Qwen3.5 4B (Q4_K_M)**: Following the Gated DeltaNet & full-attention CUDA optimizations, Ollame beats Ollama by **+14.8% on prefill** (**15,884.1 vs. 13,836.5 tok/s**), **+17.1% on decode** (**367.6 vs. 313.9 tok/s**), and **+8 pp on GSM8K strict match** (**83.0% vs. 75.0%**; Ollama's built-in `qwen3.5:4b` Modelfile applies `presence_penalty = 1.5` before greedy selection).
3. **Gemma 4 E2B (BF16)**: Following the `fix-gemma-4` fixes across `gomlx`, `go-huggingface`, and `compute-cuda`, Gemma 4 E2B achieves **49.0% strict / 52.0% flexible** (beating Ollama's 47.0% / 50.0%), **+22.1% faster prefill** (**33,895.6 vs. 27,764.8 tok/s**), **+4.5% faster decode** (**256.2 vs. 245.2 tok/s**), and **7.3× faster cold load** (**2.16 s vs. 15.87 s**).
4. **Muse Glimmer 1.5 30B (Q4_K_S + DFlash2)**: Ollame beats Ollama by **+28.1% on prefill** (**4,517.9 vs. 3,525.6 tok/s**), **+29.1% on decode** (**356.5 vs. 276.2 tok/s**), and **1.19× faster overall** (**51.5 s vs. 61.3 s** for 100 GSM8K questions) at **95.0%** accuracy (vs. Ollama's 94.0%).
