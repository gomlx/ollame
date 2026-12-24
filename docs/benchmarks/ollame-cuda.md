# Ollame (`cuda` backend) — GSM8K Benchmark

Benchmark results for **Ollame** (`0.1.0-ollame`, pure-Go GoMLX `cuda` backend — zero CGo) evaluated on **GSM8K** (`--limit 100`) using EleutherAI's `lm-evaluation-harness` (`lm_eval 0.4.13`), alongside a direct comparison with [Ollama (`llama.cpp` CUDA)](ollama-cuda.md).

## Test Environment

| Component | Details |
|---|---|
| **Engine** | Ollame `0.1.0-ollame` (`GOMLX_BACKEND=cuda` — `Pure-Go CUDA backend`, CUDA `13.5`, `sm_120`, 170 SMs) |
| **GPU** | NVIDIA GeForce RTX 5090 (32,607 MiB VRAM, Driver `620.73.04`) |
| **CPU** | AMD Ryzen 9 9950X3D 16-Core Processor |
| **OS** | Linux `7.3.0-11-generic` (`x86_64`) |
| **Harness** | `lm_eval 0.4.13` via [bench_gsm8k.py](bench_gsm8k.py) |
| **Date (UTC)** | 2026-12-24 |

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
| **`ggml-org/Qwen3.5-4B-GGUF:Q4_K_M`** | `Q4_K_M` | **84.0%** (±3.7%) | **84.0%** (±3.7%) | 7,847.0 | **292.2** | 212.0 | 67.5 s | 0.67 s / 0.66 s / 1.08 s | 6,877 MiB |
| **`google/gemma-4-E2B-it`** | `BF16` (SafeTensors) | **13.0%** (±3.4%) ⚠️ | **15.0%** (±3.6%) ⚠️ | 17,395.1 | **43.9** ⚠️ | 41.9 | 422.4 s | 4.22 s / 1.56 s / 13.51 s | 14,279 MiB |
| **`meta-models/Muse-Glimmer-1.5-30B-GGUF`** | `Q4_K_S` + DFlash2 (`Q4_K_M`) | **94.0%** (±2.4%) | **94.0%** (±2.4%) | 3,440.0 | **347.3** | 159.8 | 59.6 s | 0.60 s / 0.57 s / 0.84 s | 29,823 MiB |

---

## Side-by-Side Comparison: Ollame (`cuda`) vs. Ollama (`llama.cpp` CUDA)

| Model | Metric | Ollama (`0.40.25`) | Ollame (`cuda`) | Ratio / Delta |
|---|---|---:|---:|---:|
| **Qwen3.5 4B** (`Q4_K_M`) | GSM8K Strict / Flex | 75.0% / 76.0% | **84.0% / 84.0%** | **+9.0 / +8.0 pp** |
| | Decode (tok/s) | **313.9** | 292.2 | 0.93× |
| | Prefill (tok/s) | **13,836.5** | 7,847.0 | 0.57× |
| | Inference Wall (100 Q) | **53.2 s** | 67.5 s | 1.27× |
| **Muse Glimmer 1.5 30B** (`Q4_K_S` + DFlash2) | GSM8K Strict / Flex | 94.0% / 94.0% | 94.0% / 94.0% | **0.0 pp (identical)** |
| | Decode (tok/s) | 276.2 | **347.3** | **1.26× faster** |
| | Prefill (tok/s) | **3,525.6** | 3,440.0 | 0.98× |
| | Inference Wall (100 Q) | 61.3 s | **59.6 s** | **1.03× faster** |
| **Gemma 4 E2B** (`BF16`) | GSM8K Strict / Flex | **47.0% / 50.0%** | 13.0% / 15.0% ⚠️ | −34.0 / −35.0 pp |
| | Decode (tok/s) | **245.2** | 43.9 ⚠️ | 0.18× |
| | Prefill (tok/s) | **27,764.8** | 17,395.1 | 0.63× |
| | Inference Wall (100 Q) | **57.5 s** | 422.4 s | 7.35× |

---

## Detailed Breakdown

### 1. `ggml-org/Qwen3.5-4B-GGUF:Q4_K_M` (`Q4_K_M`)

- **Cold warmup / load**: 2.46 s total (`load_duration`: 1.72 s)
- **GPU memory**: 6,877 MiB (`nvidia-smi`), `size_vram`: 3.15 GiB (`kv_dtype=Float32`)
- **Accuracy**: `84.0%` strict match (`±3.68%`), `84.0%` flexible extract (`±3.68%`)
- **Tokens evaluated**: 102,942 prompt tokens (in 13.12 s -> **7,847.0 tok/s**), 14,305 generated tokens (in 48.96 s -> **292.2 tok/s**, avg 143.1 tokens/question, 0 truncated at 512)
- **Inference wall time**: 67.47 s (`lm_eval` total incl. dataset load: 72.55 s)
- **Latency per question**: mean 0.67 s, p50 0.66 s, p95 1.08 s

### 2. `google/gemma-4-E2B-it` (`BF16` SafeTensors)

- **Cold warmup / load**: 8.41 s total (`load_duration`: 8.01 s)
- **GPU memory**: 14,279 MiB (`nvidia-smi`), `size_vram`: 9.41 GiB (`kv_dtype=BFloat16`)
- **Accuracy**: `13.0%` strict match (`±3.38%`), `15.0%` flexible extract (`±3.59%`)
- **Tokens evaluated**: 102,238 prompt tokens evaluated + 231 cached prefix tokens across 100 requests (in 5.88 s -> **17,395.1 tok/s**), 17,693 generated tokens (in 402.78 s -> **43.9 tok/s**, avg 176.9 tokens/question, 25 truncated at 512)
- **Inference wall time**: 422.43 s (`lm_eval` total incl. dataset load: 426.52 s)
- **Latency per question**: mean 4.22 s, p50 1.56 s, p95 13.51 s

### 3. `meta-models/Muse-Glimmer-1.5-30B-GGUF` (`Q4_K_S` + DFlash2 `Q4_K_M`, block size 16)

- **Cold warmup / load**: 11.99 s total (`load_duration`: 11.66 s)
- **GPU memory**: 29,823 MiB (`nvidia-smi`), `size_vram`: 14.60 GiB weights (`kv_dtype=Float32`)
- **Accuracy**: `94.0%` strict match (`±2.39%`), `94.0%` flexible extract (`±2.39%`)
- **Tokens evaluated**: 88,470 prompt tokens evaluated + 329 cached prefix tokens across 100 requests (in 25.72 s -> **3,440.0 tok/s**), 9,526 generated tokens (in 27.43 s -> **347.3 tok/s**, avg 95.3 tokens/question, 0 truncated at 512)
- **Inference wall time**: 59.61 s (`lm_eval` total incl. dataset load: 63.48 s)
- **Latency per question**: mean 0.60 s, p50 0.57 s, p95 0.84 s

---

## Key Observations

1. **Muse Glimmer 1.5 30B (Q4_K_S + DFlash2)**: Ollame's pure-Go CUDA backend **outperforms Ollama (`llama.cpp` CUDA)** on decode speed (**347.3 tok/s vs. 276.2 tok/s, +25.7%**) and total 100-question wall time (**59.6 s vs. 61.3 s**), while achieving the exact same **94.0%** GSM8K accuracy and nearly identical prefill speed (3,440 vs. 3,526 tok/s).
2. **Qwen3.5 4B (Q4_K_M)**: Ollame reaches **93%** of Ollama's decode speed (**292.2 tok/s vs. 313.9 tok/s**) and scores **9 pp higher** on GSM8K (**84.0% vs. 75.0%**). Note that Ollama's built-in `qwen3.5:4b` Modelfile applies `presence_penalty = 1.5` before greedy selection, which likely explains the lower Ollama GSM8K score under default options.
3. **Gemma 4 E2B (BF16) — Known Issue Identified**: Benchmarking caught both a **correctness regression** (13% vs. 47% strict match, with repetition loops like `=130000=130000=...` on 25/100 samples) and a **decode bottleneck** (43.9 vs. 245.2 tok/s, 14.3 GiB vs. 6.8 GiB VRAM) on `google/gemma-4-E2B-it` in the current GoMLX / `go-huggingface` Gemma 4 implementation. Disabling Ollame's prefix KV-cache (`kv_cache_max_memory=0`, `kv_cache_max_disk=0`) reproduced the exact same outputs and 43.7 tok/s speed, ruling out `kvstore` and pointing to Gemma 4's model graph (512-token sliding window ring buffer with 20 KV-shared layers / Per-Layer Embeddings in BF16 on ~1,025-token 5-shot prompts).
