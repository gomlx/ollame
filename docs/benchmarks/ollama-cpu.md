# Ollama (`llama.cpp` CPU) — GSM8K Benchmark

Benchmark results for **Ollama** (`0.40.25`, `llama.cpp` CPU runner) evaluated on **GSM8K** (`--limit 20`) using EleutherAI's `lm-evaluation-harness` (`lm_eval 0.4.13`).

## Test Environment

| Component | Details |
|---|---|
| **Engine** | Ollama `0.40.25` (`llamacpp` CPU runner, `CUDA_VISIBLE_DEVICES=-1`, `OLLAMA_LLM_LIBRARY=cpu`, `size_vram=0` verified via `/api/ps`) |
| **CPU** | AMD Ryzen 9 9950X3D 16-Core Processor (32 threads, AVX-512 / AVX-512 BF16 / AVX-512 VNNI) |
| **RAM** | 59 GiB system memory |
| **OS** | Linux `7.3.0-11-generic` (`x86_64`) |
| **Harness** | `lm_eval 0.4.13` via [bench_gsm8k.py](bench_gsm8k.py) |
| **Date (UTC)** | 2026-12-25 |

## Methodology

- **Task**: `gsm8k` (5-shot, `--limit 20`, `lm_eval` default seed `1234`)
- **Decoding**: Raw completion (`/api/generate` with `raw: true`), greedy (`temperature=0.0`), `max_gen_toks=512`, `num_ctx=4096`, `num_concurrent=1`, standard `gsm8k` stop sequences (`["Question:", "</s>", "<|im_end|>"]`).
- **Warmup & isolation**: Each model runs a short ~180-token warmup request before timed evaluation to separate cold load from steady-state inference, and is unloaded (`keep_alive: 0`) before loading the next model.
- **Metrics**:
  - **GSM8K Strict / Flexible**: Standard `lm_eval` `exact_match,strict-match` and `exact_match,flexible-extract` (± standard error; wider error bars than `--limit 100` due to 20 questions).
  - **Prefill (tok/s)**: `sum(prompt_eval_count) / sum(prompt_eval_duration)` across all 20 questions.
  - **Decode (tok/s)**: `sum(eval_count) / sum(eval_duration)` across all 20 questions.
  - **End-to-End Gen (tok/s)**: `sum(eval_count) / inference_wall_s` (total sequential HTTP inference time across all 20 questions, excluding `lm_eval` dataset loading).

### Reproducibility Command

```bash
# Ollama configured for CPU-only execution:
#   CUDA_VISIBLE_DEVICES=-1
#   OLLAMA_LLM_LIBRARY=cpu

python docs/benchmarks/bench_gsm8k.py \
  --target http://127.0.0.1:11434 \
  --engine ollama-cpu \
  --models qwen3.5:4b gemma4:e2b-it-bf16 muse-glimmer-1.5:30b \
  --limit 20 \
  --json-out /tmp/ollama-cpu.json
```

---

## Results Summary

| Model | Quantization | GSM8K Strict | GSM8K Flexible | Prefill (tok/s) | Decode (tok/s) | E2E Gen (tok/s) | Inference Wall (20 Q) | Mean / P50 / P95 Latency |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`qwen3.5:4b`** | `Q4_K_M` | **60.0%** (±11.2%) | **65.0%** (±10.9%) | 470.3 | **18.4** | 14.8 | 224.0 s | 11.20 s / 9.47 s / 30.18 s |
| **`gemma4:e2b-it-bf16`** | `BF16` | **45.0%** (±11.4%) | **50.0%** (±11.5%) | 2,102.6 | **12.0** | 11.6 | 273.3 s | 13.66 s / 10.75 s / 43.55 s |
| **`muse-glimmer-1.5:30b`** | `Q4_K_S` + DFlash2 (`Q4_K_M`) | **90.0%** (±6.9%) | **90.0%** (±6.9%) | 74.0 | **10.8** | 5.0 | 437.2 s | 21.86 s / 22.02 s / 27.96 s |

---

## Detailed Breakdown

### 1. `qwen3.5:4b` (`Q4_K_M`)

- **Cold warmup / load**: 4.94 s total (`load_duration`: 2.80 s)
- **Memory**: `size_vram`: 0 B (100% CPU), `/api/ps` `size`: 2.93 GiB
- **Accuracy**: `60.0%` strict match (`±11.24%`), `65.0%` flexible extract (`±10.94%`)
- **Tokens evaluated**: 20,183 prompt tokens (in 42.91 s -> **470.3 tok/s**), 3,323 generated tokens (in 180.71 s -> **18.4 tok/s**, avg 166.2 tokens/question, 1 truncated at 512)
- **Inference wall time**: 223.96 s (`lm_eval` total incl. dataset load: 229.03 s)
- **Latency per question**: mean 11.20 s, p50 9.47 s, p95 30.18 s

### 2. `gemma4:e2b-it-bf16` (`BF16`)

- **Cold warmup / load**: 5.33 s total (`load_duration`: 2.56 s)
- **Memory**: `size_vram`: 0 B (100% CPU), `/api/ps` `size`: 8.89 GiB
- **Accuracy**: `45.0%` strict match (`±11.41%`), `50.0%` flexible extract (`±11.47%`)
- **Tokens evaluated**: 20,086 prompt tokens (in 9.55 s -> **2,102.6 tok/s**), 3,159 generated tokens (in 263.59 s -> **12.0 tok/s**, avg 158.0 tokens/question, 2 truncated at 512)
- **Inference wall time**: 273.26 s (`lm_eval` total incl. dataset load: 276.57 s)
- **Latency per question**: mean 13.66 s, p50 10.75 s, p95 43.55 s

### 3. `muse-glimmer-1.5:30b` (`Q4_K_S` + DFlash2 `Q4_K_M` speculative drafter)

- **Cold warmup / load**: 19.81 s total (`load_duration`: 13.64 s)
- **Memory**: `size_vram`: 0 B (100% CPU; `/api/ps` reports `size`: 2.57 GiB for the non-mmap allocation; model weights on disk: 17.91 GiB)
- **Accuracy**: `90.0%` strict match (`±6.88%`), `90.0%` flexible extract (`±6.88%`)
- **Tokens evaluated**: 17,233 prompt tokens (in 232.99 s -> **74.0 tok/s**), 2,193 generated tokens (in 203.95 s -> **10.8 tok/s**, avg 109.7 tokens/question, 0 truncated at 512)
- **Inference wall time**: 437.22 s (`lm_eval` total incl. dataset load: 440.66 s)
- **Latency per question**: mean 21.86 s, p50 22.02 s, p95 27.96 s

## Notes

- All three models ran 100% on CPU (`size_vram: 0` in `/api/ps`, `CUDA_VISIBLE_DEVICES=-1`, `OLLAMA_LLM_LIBRARY=cpu`) with zero KV-cache prefix hits across questions (because `lm_eval` samples distinct 5-shot examples per GSM8K question).
- `--limit 20` was used instead of `--limit 100` to keep CPU benchmark runtime manageable (~16 min total across all three models).
- `gemma4:e2b-it-bf16` matches `google/gemma-4-E2B-it` (BF16 weights) for an apples-to-apples comparison against Ollame.
