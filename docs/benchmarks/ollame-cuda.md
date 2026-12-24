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
    meta-models/Muse-Glimmer-1.5-30B-GGUF \
    google/gemma-4-E2B-it \
  --limit 100 \
  --json-out /tmp/ollame-cuda.json
```

---

## Results Summary

| Model | Quantization | GSM8K Strict | GSM8K Flexible | Prefill (tok/s) | Decode (tok/s) | E2E Gen (tok/s) | Inference Wall (100 Q) | Mean / P50 / P95 Latency | Peak GPU VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| **`ggml-org/Qwen3.5-4B-GGUF:Q4_K_M`** | `Q4_K_M` | **83.0%** (±3.8%) | **82.0%** (±3.9%) | **13,858.7** | **301.0** | 242.4 | 61.8 s | 0.62 s / 0.57 s / 1.15 s | 6,877 MiB |
| **`meta-models/Muse-Glimmer-1.5-30B-GGUF`** | `Q4_K_S` + DFlash2 (`Q4_K_M`) | **94.0%** (±2.4%) | **94.0%** (±2.4%) | **4,594.4** | **378.7** | **192.7** | **49.5 s** | 0.50 s / 0.48 s / 0.68 s | 30,375 MiB |
| **`google/gemma-4-E2B-it`** | `BF16` (SafeTensors) | **15.0%** (±3.6%) ⚠️ | **17.0%** (±3.8%) ⚠️ | 24,646.4 | **44.5** ⚠️ | 42.4 | 386.8 s | 3.87 s / 1.51 s / 13.24 s | 31,699 MiB |

---

## Side-by-Side Comparison: Ollame (`cuda`) vs. Ollama (`llama.cpp` CUDA)

| Model | Metric | Ollama (`0.40.25`) | Ollame (`cuda`) | Ratio / Delta |
|---|---|---:|---:|---:|
| **Qwen3.5 4B** (`Q4_K_M`) | GSM8K Strict / Flex | 75.0% / 76.0% | **83.0% / 82.0%** | **+8.0 / +6.0 pp** |
| | Prefill (tok/s) | 13,836.5 | **13,858.7** | **1.00× (parity)** |
| | Decode (tok/s) | **313.9** | 301.0 | 0.96× |
| | Inference Wall (100 Q) | **53.2 s** (13,829 tok) | 61.8 s (14,977 tok) | 1.16× (+8.3% more tokens) |
| **Muse Glimmer 1.5 30B** (`Q4_K_S` + DFlash2) | GSM8K Strict / Flex | 94.0% / 94.0% | **94.0% / 94.0%** | **0.0 pp (identical)** |
| | Prefill (tok/s) | 3,525.6 | **4,594.4** | **1.30× faster** |
| | Decode (tok/s) | 276.2 | **378.7** | **1.37× faster** |
| | E2E Gen (tok/s) | 156.4 | **192.7** | **1.23× faster** |
| | Inference Wall (100 Q) | 61.3 s | **49.5 s** | **1.24× faster** |
| **Gemma 4 E2B** (`BF16`) | GSM8K Strict / Flex | **47.0% / 50.0%** | 15.0% / 17.0% ⚠️ | −32.0 / −33.0 pp |
| | Prefill (tok/s) | **27,764.8** | 24,646.4 | 0.89× |
| | Decode (tok/s) | **245.2** | 44.5 ⚠️ | 0.18× |
| | Inference Wall (100 Q) | **57.5 s** | 386.8 s | 6.73× |

---

## Detailed Breakdown

### 1. `ggml-org/Qwen3.5-4B-GGUF:Q4_K_M` (`Q4_K_M`)

- **Cold warmup / load**: 3.14 s total (`load_duration`: 2.57 s)
- **GPU memory**: 6,877 MiB (`nvidia-smi`), `size_vram`: 3.15 GiB (`kv_dtype=Float32`)
- **Accuracy**: `83.0%` strict match (`±3.78%`), `82.0%` flexible extract (`±3.86%`)
- **Tokens evaluated**: 102,942 prompt tokens (in 7.43 s -> **13,858.7 tok/s**), 14,977 generated tokens (in 49.76 s -> **301.0 tok/s**, avg 149.8 tokens/question, 1 truncated at 512)
- **Inference wall time**: 61.79 s (`lm_eval` total incl. dataset load: 66.65 s)
- **Latency per question**: mean 0.62 s, p50 0.57 s, p95 1.15 s

### 2. `meta-models/Muse-Glimmer-1.5-30B-GGUF` (`Q4_K_S` + DFlash2 `Q4_K_M`, block size 16)

- **Cold warmup / load**: 9.95 s total (`load_duration`: 9.62 s)
- **GPU memory**: 30,375 MiB (`nvidia-smi`), `size_vram`: 14.60 GiB weights (`kv_dtype=Float32`)
- **Accuracy**: `94.0%` strict match (`±2.39%`), `94.0%` flexible extract (`±2.39%`)
- **Tokens evaluated**: 88,799 prompt tokens (in 19.33 s -> **4,594.4 tok/s**), 9,542 generated tokens (in 25.20 s -> **378.7 tok/s**, avg 95.4 tokens/question, 0 truncated at 512)
- **Inference wall time**: 49.53 s (`lm_eval` total incl. dataset load: 53.34 s)
- **Latency per question**: mean 0.50 s, p50 0.48 s, p95 0.68 s

### 3. `google/gemma-4-E2B-it` (`BF16` SafeTensors)

- **Cold warmup / load**: 8.27 s total (`load_duration`: 7.89 s)
- **GPU memory**: 31,699 MiB (`nvidia-smi`), `size_vram`: 9.41 GiB (`kv_dtype=BFloat16`)
- **Accuracy**: `15.0%` strict match (`±3.59%`), `17.0%` flexible extract (`±3.78%`)
- **Tokens evaluated**: 102,469 prompt tokens (in 4.16 s -> **24,646.4 tok/s**), 16,404 generated tokens (in 368.84 s -> **44.5 tok/s**, avg 164.0 tokens/question, 22 truncated at 512)
- **Inference wall time**: 386.77 s (`lm_eval` total incl. dataset load: 390.65 s)
- **Latency per question**: mean 3.87 s, p50 1.51 s, p95 13.24 s

---

## Key Observations

1. **Muse Glimmer 1.5 30B (Q4_K_S + DFlash2)**: Ollame's pure-Go CUDA backend beats Ollama (`llama.cpp` CUDA) across **every** throughput metric — **+30.3% faster prefill** (**4,594.4 vs. 3,525.6 tok/s**), **+37.1% faster decode** (**378.7 vs. 276.2 tok/s**), and **1.24× faster overall** (**49.5 s vs. 61.3 s** for 100 GSM8K questions) — at the exact same **94.0%** accuracy.
2. **Qwen3.5 4B (Q4_K_M)**: Ollame matches Ollama on prefill (**13,858.7 vs. 13,836.5 tok/s**), reaches **96%** of Ollama's decode speed (**301.0 vs. 313.9 tok/s**), and scores **+8 pp higher** on GSM8K strict match (**83.0% vs. 75.0%**; Ollama's built-in `qwen3.5:4b` Modelfile applies `presence_penalty = 1.5` before greedy selection).
3. **Impact of 3-Tier KV-Cache & `Const(0)` Prefill Fast Path**: Moving from the initial 2-tier synchronous RAM+disk cache (with 512-token mid-prefill chunking and 3-token micro-hits) to the 3-tier VRAM → RAM → async Disk cache (with on-device GoMLX `DynamicPad` slicing/padding, 64-token min-prefix threshold, single-pass prefill for prompts ≤ 2,048 tokens, and `Const(0)` FlashAttention + on-device greedy `ArgMax` for drafted models) boosted prefill by **+77%** on Qwen3.5 4B (`7,847 → 13,859 tok/s`), **+34%** on Muse Glimmer 30B (`3,440 → 4,594 tok/s`), and **+42%** on Gemma 4 E2B (`17,395 → 24,646 tok/s`).
4. **Gemma 4 E2B (BF16) — Known Issue Identified**: Benchmarking caught both a **correctness regression** (15% vs. 47% strict match, with repetition loops on 22/100 samples) and a **decode bottleneck** (44.5 vs. 245.2 tok/s) on `google/gemma-4-E2B-it` in the current GoMLX / `go-huggingface` Gemma 4 implementation. Disabling Ollame's prefix KV-cache reproduced the exact same outputs and decode speed, ruling out `kvstore` and pointing to Gemma 4's model graph (512-token sliding window ring buffer with 20 KV-shared layers / Per-Layer Embeddings in BF16 on ~1,025-token 5-shot prompts).
