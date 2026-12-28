# Ollama (`llama.cpp` CUDA) — GSM8K Benchmark

Benchmark results for **Ollama** (`0.40.25`, `llama.cpp` CUDA runner) evaluated on **GSM8K** (`--limit 100`) using EleutherAI's `lm-evaluation-harness` (`lm_eval 0.4.13`).

## Test Environment

| Component | Details |
|---|---|
| **Engine** | Ollama `0.40.25` (`llamacpp` CUDA runner, 100% GPU offload verified via `/api/ps`) |
| **GPU** | NVIDIA GeForce RTX 5090 (32,607 MiB VRAM, 400 W power limit for more stable benchmarking, Driver `620.73.04`) |
| **CPU** | AMD Ryzen 9 9950X3D 16-Core Processor |
| **OS** | Linux `7.3.0-11-generic` (`x86_64`) |
| **Harness** | `lm_eval 0.4.13` via [bench_gsm8k.py](bench_gsm8k.py) |
| **Date (UTC)** | 2026-12-24 |

## Methodology

- **Task**: `gsm8k` (5-shot, `--limit 100`, `lm_eval` default seed `1234`)
- **Decoding**: Raw completion (`/api/generate` with `raw: true`), greedy (`temperature=0.0`), `max_gen_toks=512`, `num_ctx=4096`, `num_concurrent=1`, standard `gsm8k` stop sequences (`["Question:", "</s>", "<|im_end|>"]`).
- **Warmup & isolation**: Each model runs a short ~180-token warmup request before timed evaluation to separate cold load / CUDA kernel compilation from steady-state inference, and is unloaded (`keep_alive: 0`) before loading the next model.
- **Metrics**:
  - **GSM8K Strict / Flexible**: Standard `lm_eval` `exact_match,strict-match` and `exact_match,flexible-extract` (± standard error).
  - **Prefill (tok/s)**: `sum(prompt_eval_count) / sum(prompt_eval_duration)` across all 100 questions.
  - **Decode (tok/s)**: `sum(eval_count) / sum(eval_duration)` across all 100 questions.
  - **End-to-End Gen (tok/s)**: `sum(eval_count) / inference_wall_s` (total sequential HTTP inference time across all 100 questions, excluding `lm_eval` dataset loading).

### Reproducibility Command

```bash
python docs/benchmarks/bench_gsm8k.py \
  --target http://127.0.0.1:11434 \
  --engine ollama-cuda \
  --models qwen3.5:4b muse-glimmer-1.5:30b gemma4:e2b-it-bf16 \
  --limit 100 \
  --json-out /tmp/ollama-cuda.json
```

---

## Results Summary

| Model | Quantization | GSM8K Strict | GSM8K Flexible | Prefill (tok/s) | Decode (tok/s) | E2E Gen (tok/s) | Inference Wall (100 Q) | Mean / P50 / P95 Latency | Peak GPU VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| **`qwen3.5:4b`** | `Q4_K_M` | **75.0%** (±4.4%) | **76.0%** (±4.3%) | 13,836.5 | **313.9** | 259.9 | 53.2 s | 0.53 s / 0.48 s / 0.95 s | 4,841 MiB |
| **`gemma4:e2b-it-bf16`** | `BF16` | **47.0%** (±5.0%) | **50.0%** (±5.0%) | 27,764.8 | **245.2** | 227.3 | 57.5 s | 0.58 s / 0.44 s / 2.13 s | 6,829 MiB |
| **`muse-glimmer-1.5:30b`** | `Q4_K_S` + DFlash2 (`Q4_K_M`) | **94.0%** (±2.4%) | **94.0%** (±2.4%) | 3,525.6 | **276.2** | 156.4 | 61.3 s | 0.61 s / 0.61 s / 0.85 s | 19,849 MiB |

---

## Detailed Breakdown

### 1. `qwen3.5:4b` (`Q4_K_M`)

- **Cold warmup / load**: 2.11 s total (`load_duration`: 1.88 s)
- **GPU memory**: 4,841 MiB (`nvidia-smi`), `size_vram`: 2.92 GiB
- **Accuracy**: `75.0%` strict match (`±4.35%`), `76.0%` flexible extract (`±4.29%`)
- **Tokens evaluated**: 102,942 prompt tokens (in 7.44 s -> **13,836.5 tok/s**), 13,829 generated tokens (in 44.05 s -> **313.9 tok/s**, avg 138.3 tokens/question, 0 truncated at 512)
- **Inference wall time**: 53.21 s (`lm_eval` total incl. dataset load: 57.95 s)
- **Latency per question**: mean 0.53 s, p50 0.48 s, p95 0.95 s

### 2. `gemma4:e2b-it-bf16` (`BF16`)

- **Cold warmup / load**: 15.87 s total (`load_duration`: 12.25 s)
- **GPU memory**: 6,829 MiB (`nvidia-smi`), `size_vram`: 4.51 GiB
- **Accuracy**: `47.0%` strict match (`±5.02%`), `50.0%` flexible extract (`±5.03%`)
- **Tokens evaluated**: 102,573 prompt tokens (in 3.69 s -> **27,764.8 tok/s**), 13,071 generated tokens (in 53.31 s -> **245.2 tok/s**, avg 130.7 tokens/question, 6 truncated at 512)
- **Inference wall time**: 57.51 s (`lm_eval` total incl. dataset load: 61.10 s)
- **Latency per question**: mean 0.58 s, p50 0.44 s, p95 2.13 s

### 3. `muse-glimmer-1.5:30b` (`Q4_K_S` + DFlash2 `Q4_K_M` speculative drafter)

- **Cold warmup / load**: 8.26 s total (`load_duration`: 7.76 s)
- **GPU memory**: 19,849 MiB (`nvidia-smi`)
- **Accuracy**: `94.0%` strict match (`±2.39%`), `94.0%` flexible extract (`±2.39%`)
- **Tokens evaluated**: 88,799 prompt tokens (in 25.19 s -> **3,525.6 tok/s**), 9,582 generated tokens (in 34.69 s -> **276.2 tok/s**, avg 95.8 tokens/question, 0 truncated at 512)
- **Inference wall time**: 61.28 s (`lm_eval` total incl. dataset load: 64.88 s)
- **Latency per question**: mean 0.61 s, p50 0.61 s, p95 0.85 s

## Notes

- All three models ran with 100% GPU offload (`llama.cpp` CUDA runner) and zero KV-cache prefix hits across questions (because `lm_eval` samples distinct 5-shot examples per GSM8K question).
- `gemma4:e2b-it-bf16` matches `google/gemma-4-E2B-it` (BF16 weights) for an apples-to-apples comparison against Ollame.
