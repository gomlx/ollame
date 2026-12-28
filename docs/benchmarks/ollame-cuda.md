# Ollame (`cuda` backend) — GSM8K Benchmark

Benchmark results for **Ollame** (`0.1.0-ollame`, pure-Go GoMLX `cuda` backend — zero CGo, default `Float16` KV-cache for quantized GGUFs, prompt-token pruning before KV-shared layers via `gomlx` PR #525, 3-tier VRAM → RAM → Disk target+draft prefix KV-cache) evaluated on **GSM8K** (`--limit 100`) using EleutherAI's `lm-evaluation-harness` (`lm_eval 0.4.13`), alongside a direct comparison with [Ollama (`llama.cpp` CUDA)](ollama-cuda.md).

## Test Environment

| Component | Details |
|---|---|
| **Engine** | Ollame `0.1.0-ollame` (`GOMLX_BACKEND=cuda` — `Pure-Go CUDA backend`, CUDA `13.5`, `sm_120`, 170 SMs) |
| **GPU** | NVIDIA GeForce RTX 5090 (32,607 MiB VRAM, 400 W power limit for more stable benchmarking, Driver `620.73.04`) |
| **CPU** | AMD Ryzen 9 9950X3D 16-Core Processor |
| **OS** | Linux `7.3.0-11-generic` (`x86_64`) |
| **Harness** | `lm_eval 0.4.13` via [bench_gsm8k.py](bench_gsm8k.py) |
| **Date (UTC)** | 2026-12-26 *(Dory2.0 4B updated 2026-12-28)* |

## Methodology

Identical harness, dataset, prompts, and sampling settings as [ollama-cuda.md](ollama-cuda.md):

- **Task**: `gsm8k` (5-shot, `--limit 100`, `lm_eval` default seed `1234`)
- **Decoding**: Raw completion (`/api/generate` with `raw: true`), greedy (`temperature=0.0`), `max_gen_toks=512`, `num_ctx=4096`, `num_concurrent=1`, standard `gsm8k` stop sequences (`["Question:", "</s>", "<|im_end|>"]`).
- **Warmup & isolation**: Each model runs a short ~180-token warmup request before timed evaluation to separate cold load / graph compilation from steady-state inference, and is unloaded (`keep_alive: 0`) before loading the next model. Disk KV-cache was disabled (`--kv-max-disk 0`) so all 400 evaluated prompts ran 100% uncached (`cached_prompt_tokens=0`).
- **Metrics**:
  - **GSM8K Strict / Flexible**: Standard `lm_eval` `exact_match,strict-match` and `exact_match,flexible-extract` (± standard error).
  - **Prefill (tok/s)**: `sum(prompt_eval_count) / sum(prompt_eval_duration)` across all 100 questions.
  - **Decode (tok/s)**: `sum(eval_count) / sum(eval_duration)` across all 100 questions.
  - **End-to-End Gen (tok/s)**: `sum(eval_count) / inference_wall_s` (total sequential HTTP inference time across all 100 questions, excluding `lm_eval` dataset loading).

### Reproducibility Command

```bash
GOMLX_BACKEND=cuda ollame serve --backend cuda --kv-max-disk 0 &

python docs/benchmarks/bench_gsm8k.py \
  --target http://127.0.0.1:11434 \
  --engine ollame-cuda \
  --models \
    ggml-org/Qwen3.5-4B-GGUF:Q4_K_M \
    google/gemma-4-E2B-it \
    meta-models/Muse-Glimmer-1.5-30B-GGUF \
    nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF \
  --limit 100 \
  --json-out /tmp/ollame-cuda.json
```

---

## Results Summary

| Model | Quantization | GSM8K Strict | GSM8K Flexible | Prefill (tok/s) | Decode (tok/s) | E2E Gen (tok/s) | Inference Wall (100 Q) | Mean / P50 / P95 Latency | Peak GPU VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| **`ggml-org/Qwen3.5-4B-GGUF:Q4_K_M`** | `Q4_K_M` (`F16` KV) | **83.0%** (±3.8%) | **83.0%** (±3.8%) | **17,703.6** | **355.4** | **295.0** | **48.8 s** | 0.49 s / 0.44 s / 0.79 s | 6,835 MiB |
| **`google/gemma-4-E2B-it`** | `BF16` (SafeTensors) | **49.0%** (±5.0%) | **52.0%** (±5.0%) | **63,201.1** | **256.1** | **243.4** | **51.8 s** | 0.52 s / 0.41 s / 2.04 s | 11,707 MiB |
| **`meta-models/Muse-Glimmer-1.5-30B-GGUF`** | `Q4_K_S` + DFlash2 (`F16` KV) | **95.0%** (±2.2%) | **95.0%** (±2.2%) | **4,682.9** | **372.4** | **203.3** | **47.3 s** | 0.47 s / 0.45 s / 0.69 s | 28,661 MiB |
| **`nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF`** | `BF16` (GGUF, `K=4` + `loop_draft`, `BF16` KV) | **88.0%** (±3.3%) | **88.0%** (±3.3%) | 5,023.9 | **127.2** | **99.0** | **103.3 s** | 1.03 s / 0.97 s / 1.87 s | 10,101 MiB |

---

## Side-by-Side Comparison: Ollame (`cuda`) vs. Ollama (`llama.cpp` CUDA)

| Model | Metric | Ollama (`0.40.25`) | Ollame (`cuda`) | Ratio / Delta |
|---|---|---:|---:|---:|
| **Qwen3.5 4B** (`Q4_K_M`) | GSM8K Strict / Flex | 75.0% / 76.0% | **83.0% / 83.0%** | **+8.0 / +7.0 pp** |
| | Prefill (tok/s) | 13,836.5 | **17,703.6** | **1.28× faster** |
| | Decode (tok/s) | 313.9 | **355.4** | **1.13× faster** |
| | E2E Gen (tok/s) | 259.9 | **295.0** | **1.14× faster** |
| | Inference Wall (100 Q) | 53.2 s | **48.8 s** | **1.09× faster** |
| **Gemma 4 E2B** (`BF16`) | GSM8K Strict / Flex | 47.0% / 50.0% | **49.0% / 52.0%** | **+2.0 / +2.0 pp** |
| | Prefill (tok/s) | 27,764.8 | **63,201.1** | **2.28× faster** |
| | Decode (tok/s) | 245.2 | **256.1** | **1.04× faster** |
| | E2E Gen (tok/s) | 227.3 | **243.4** | **1.07× faster** |
| | Inference Wall (100 Q) | 57.5 s | **51.8 s** | **1.11× faster** |
| **Muse Glimmer 1.5 30B** (`Q4_K_S` + DFlash2) | GSM8K Strict / Flex | 94.0% / 94.0% | **95.0% / 95.0%** | **+1.0 / +1.0 pp** |
| | Prefill (tok/s) | 3,525.6 | **4,682.9** | **1.33× faster** |
| | Decode (tok/s) | 276.2 | **372.4** | **1.35× faster** |
| | E2E Gen (tok/s) | 156.4 | **203.3** | **1.30× faster** |
| | Inference Wall (100 Q) | 61.3 s | **47.3 s** | **1.30× faster** |
| **Dory2.0 4B** (`BF16`, `K=4` + `loop_draft`) | GSM8K Strict / Flex | *N/A (unsupported)* | **88.0% / 88.0%** | — |
| | Prefill (tok/s) | *N/A* | 5,023.9 | — |
| | Decode (tok/s) | *N/A* | **127.2** | — |
| | E2E Gen (tok/s) | *N/A* | **99.0** | — |
| | Inference Wall (100 Q) | *N/A* | **103.3 s** | — |

---

## Detailed Breakdown

### 1. `ggml-org/Qwen3.5-4B-GGUF:Q4_K_M` (`Q4_K_M`, `F16` KV)

- **Cold warmup / load**: 1.52 s total (`load_duration`: 0.99 s)
- **GPU memory**: 6,835 MiB (`nvidia-smi`), `size_vram`: 3.15 GiB (`kv_dtype=Float16`)
- **Accuracy**: `83.0%` strict match (`±3.78%`), `83.0%` flexible extract (`±3.78%`)
- **Tokens evaluated**: 102,942 prompt tokens (in 5.81 s -> **17,703.6 tok/s**), 14,396 generated tokens (in 40.50 s -> **355.4 tok/s**, avg 144.0 tokens/question, 1 truncated at 512)
- **Inference wall time**: 48.80 s (`lm_eval` total incl. dataset load: 53.64 s)
- **Latency per question**: mean 0.49 s, p50 0.44 s, p95 0.79 s

### 2. `google/gemma-4-E2B-it` (`BF16` SafeTensors)

- **Cold warmup / load**: 1.92 s total (`load_duration`: 1.70 s)
- **GPU memory**: 11,707 MiB (`nvidia-smi`), `size_vram`: 8.62 GiB (`kv_dtype=BFloat16`)
- **Accuracy**: `49.0%` strict match (`±5.02%`), `52.0%` flexible extract (`±5.02%`)
- **Tokens evaluated**: 102,573 prompt tokens (in 1.62 s -> **63,201.1 tok/s**), 12,605 generated tokens (in 49.23 s -> **256.1 tok/s**, avg 126.1 tokens/question, 6 truncated at 512)
- **Inference wall time**: 51.79 s (`lm_eval` total incl. dataset load: 55.33 s)
- **Latency per question**: mean 0.52 s, p50 0.41 s, p95 2.04 s

### 3. `meta-models/Muse-Glimmer-1.5-30B-GGUF` (`Q4_K_S` + DFlash2 `Q4_K_M`, block size 16, `F16` KV)

- **Cold warmup / load**: 4.59 s total (`load_duration`: 3.86 s)
- **GPU memory**: 28,661 MiB at warmup (`nvidia-smi`), `size_vram`: 14.60 GiB weights (`kv_dtype=Float16`, `--kv-max-vram 256MiB --kv-max-disk 0`, **0 OOMs**)
- **Accuracy**: `95.0%` strict match (`±2.19%`), `95.0%` flexible extract (`±2.19%`)
- **Tokens evaluated**: 88,799 prompt tokens (in 18.96 s -> **4,682.9 tok/s**), 9,613 generated tokens (in 25.81 s -> **372.4 tok/s**, avg 96.1 tokens/question, 0 truncated at 512)
- **Inference wall time**: 47.29 s (`lm_eval` total incl. dataset load: 52.52 s)
- **Latency per question**: mean 0.47 s, p50 0.45 s, p95 0.69 s

### 4. `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF` (`BF16` GGUF, `K=4` loops + `loop_draft` `D=1` block size 4, `BF16` KV)

- **Cold warmup / load**: 2.86 s total (`load_duration`: 1.88 s)
- **GPU memory**: 10,101 MiB (`nvidia-smi`), `size_vram`: 7.67 GiB (`kv_dtype=BFloat16`)
- **Accuracy**: `88.0%` strict match (`±3.27%`), `88.0%` flexible extract (`±3.27%`)
- **Tokens evaluated**: 102,375 prompt tokens (in 20.38 s incl. draft prefill -> **5,023.9 tok/s**), 10,229 generated tokens (in 80.43 s -> **127.2 tok/s**, avg 102.3 tokens/question, 0 truncated at 512)
- **Inference wall time**: 103.33 s (`lm_eval` total incl. dataset load: 108.12 s)
- **Latency per question**: mean 1.03 s, p50 0.97 s, p95 1.87 s

---

## Key Observations

1. **Clean sweep across all 3 shared models**: Ollame's pure-Go (`CGO_ENABLED=0`) GoMLX CUDA backend outperforms Ollama (`llama.cpp` CUDA) on **every single throughput and accuracy metric** across all three architectures supported by both engines — completing all 300 shared GSM8K questions in **147.9 s** total inference wall time vs. Ollama's **172.0 s** (**1.16× faster**).
2. **Gemma 4 E2B (BF16) — 2.28× faster prefill (`63,201 tok/s`)**: With prompt-token pruning before KV-shared layers (`gomlx` PR #525, skipping dead non-output prompt tokens in Gemma 4's 20 KV-shared layers `15..34`), Gemma 4 E2B prefill nearly doubled from **33,895.6 → 63,201.1 tok/s** (**2.28× faster** than Ollama's `27,764.8 tok/s`), cutting 100-question wall time to **51.8 s** (vs. Ollama's `57.5 s`) at **49.0% / 52.0%** accuracy.
3. **Qwen3.5 4B (Q4_K_M, `F16` KV)**: With the default `Float16` KV-cache, prefill jumped to **17,703.6 tok/s** (**1.28× faster** than Ollama), decode reached **355.4 tok/s** (**1.13×**), wall time dropped to **48.8 s** (**1.09×**), and cold load dropped to **0.99 s**, at **83.0% / 83.0%** accuracy.
4. **Muse Glimmer 1.5 30B (Q4_K_S + DFlash2, `F16` KV)**: Switching to `Float16` KV + releasing on-device buffers on Tier-2 Host RAM entries (`--kv-max-vram 256MiB`, **0 OOMs**) boosted prefill to **4,682.9 tok/s** (**1.33× faster** than Ollama), decode to **372.4 tok/s** (**1.35× faster**), E2E gen to **203.3 tok/s** (**1.30× faster**), and cut 100-question inference wall time to **47.3 s** (**1.30× faster** than Ollama's `61.3 s`) at **95.0%** accuracy.
5. **Dory2.0 4B (`BF16` GGUF, `K=4` + self-speculative `loop_draft`)**: NVIDIA's looped hybrid Gated DeltaProduct (GDP) architecture (`dory2`, 14 input + 4×24 recurrent + 14 output = 124 effective layer passes per token; not yet supported in Ollama `0.40.25`) reaches **88.0% / 88.0%** GSM8K accuracy with concise generations (102.3 tokens/question). After fused GDP / Conv1D CUDA optimizations (`compute-cuda` PR #23) and wiring zero-extra-weight self-speculative `loop_draft` (`draft_loops=1`, `block_size=4`, CUDA Graph replay for both `propose` and `verify`), decode jumped from **72.2 → 87.2 tok/s** (no-draft, **8,070.3 tok/s** prefill, 131.9 s wall) to **127.2 tok/s** (`loop_draft`, **99.0 tok/s** E2E gen, **103.3 s** total inference wall — **1.64× faster** end-to-end than the initial baseline). Combined prefill (`5,023.9 tok/s`) currently runs a full 52-layer `K=1` draft prefill after target prefill (shared input-block prefill via `PrefillFromInputH` is not yet wired into `generate.Generator`).
