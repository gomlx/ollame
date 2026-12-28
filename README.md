# **Ollame** ("oh-lame")

[![GoMLX Docs](https://img.shields.io/badge/GoMLX-gomlx.github.io-blue.svg)](https://gomlx.github.io/)
[![GoDev](https://img.shields.io/badge/go.dev-reference-007d9c?logo=go&logoColor=white)](https://pkg.go.dev/github.com/gomlx/ollame/client?tab=doc)
[![Apache 2.0 License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://github.com/gomlx/ollame/blob/main/LICENSE)
[![Slack](https://img.shields.io/badge/Slack-GoMLX-purple.svg?logo=slack)](https://gophers.slack.com/archives/gomlx)
[![Sponsor GoMLX](https://img.shields.io/badge/Sponsor-%E2%9D%A4-ea4aaa?logo=github)](https://github.com/sponsors/gomlx)

<img align="right" src="docs/ollame-mascot.png" alt="Ollame mascot — a proud donkey wearing a cheap DIY llama disguise" width="240px"/>

> *"Mom, can we have Ollama?"*
> *"We have Ollama at home."*
> **Ollama at home:** *(see suspiciously loud, tape-covered "llama" on the right)*

**Ollame** is a cheerful, shameless, pure-Go knockoff of [Ollama](https://ollama.com) built to demonstrate [GoMLX](https://github.com/gomlx/gomlx) running real LLMs locally — on your CPU (`go` backend with SIMD/assembly), NVIDIA GPU (`cuda` backend — pure Go, zero CGo!), or Apple Silicon (`mlx:dynamic`).

Inspired by the proud bootleg heritage of **Abibas** sneakers and **Mike** sportswear, Ollame speaks the Ollama HTTP protocol (plus OpenAI `/v1/*`), copies the basic CLI commands you can learn in 30 seconds, pulls GGUF/SafeTensors models straight from Hugging Face and ModelScope, auto-loads companion DFlash2 speculative draft models when present, and packs a 3-tier VRAM + RAM + disk prefix KV-cache so follow-up chat turns feel snappy.

Ultimately, it would be wonderful to have GoMLX as an optional inference engine inside Ollama itself — until then, there is **Ollame**.

> [!Note]
> If you have a model that you would like to see supported (or optimized), just open an issue.
---

## Wait — Can Pure Go Actually Be Fast?

<img align="right" src="docs/ollame-race.png" alt="Ollame Mascot Racing (and winning!?)" width="240px"/>

Yes — on **both GPU and CPU**, with zero CGo (`CGO_ENABLED=0`)! Below are apples-to-apples benchmarks of **Ollame** against **Ollama `0.40.25`** (`llama.cpp`) using `lm_eval` on **GSM8K** (5-shot, `temp=0`, `max_gen_toks=512`, `num_ctx=4096`, uncached prompts).

### NVIDIA GPU (`cuda` backend — RTX 5090 @ 400 W power limit, `--limit 100`)

*(GPU power-limited to 400 W for more stable benchmarking.)*

| Model (Quant) | Engine | GSM8K (Strict / Flex) | Prefill (tok/s) | Decode (tok/s) | E2E (tok/s) |
| :--- | :--- | :---: | ---: | ---: | ---: |
| **Qwen3.5 4B** (`Q4_K_M`) | Ollama (`llama.cpp`) | 75.0% / 76.0% | 13,836.5 | 313.9 | 259.9 |
| | **Ollame (GoMLX CUDA)** | **83.0% / 83.0%** | **17,703.6** *(1.28×)* | **355.4** *(1.13×)* | **295.0** *(1.14×)* |
| **Gemma 4 E2B** (`BF16`) | Ollama (`llama.cpp`) | 47.0% / 50.0% | 27,764.8 | 245.2 | 227.3 |
| | **Ollame (GoMLX CUDA)** | **49.0% / 52.0%** | **63,201.1** *(2.28×)* | **256.1** *(1.04×)* | **243.4** *(1.07×)* |
| **Muse Glimmer 1.5 30B** (`Q4_K_S` + DFlash2) | Ollama (`llama.cpp`) | 94.0% / 94.0% | 3,525.6 | 276.2 | 156.4 |
| | **Ollame (GoMLX CUDA)** | **95.0% / 95.0%** | **4,682.9** *(1.33×)* | **372.4** *(1.35×)* | **203.3** *(1.30×)* |
| **Dory2.0 4B** (`BF16`, `K=4` + `loop_draft`) | **Ollame (GoMLX CUDA)** | **88.0% / 88.0%** | 5,023.9 | 127.2 | 99.0 |

Overall across the 3 shared models (300 GPU GSM8K questions), pure-Go Ollame finishes in **147.9 s** vs. Ollama's **172.0 s** (**1.16× faster**). *(Ollama `0.40.25` does not yet support Dory2.0.)*

### CPU (`go` backend with `GOEXPERIMENT=simd` — AMD Ryzen 9 9950X3D, `--limit 20`)

| Model (Quant) | Engine | GSM8K (Strict / Flex) | Prefill (tok/s) | Decode (tok/s) | E2E (tok/s) |
| :--- | :--- | :---: | ---: | ---: | ---: |
| **Qwen3.5 4B** (`Q4_K_M`) | Ollama (`llama.cpp` CPU) | 60.0% / 65.0% | 470.3 | **18.4** | 14.8 |
| | **Ollame (GoMLX `go`)** | **75.0% / 75.0%** | **850.7** *(1.81×)* | 17.5 *(0.95×)* | **15.6** *(1.05×)* |
| **Gemma 4 E2B** (`BF16`) | Ollama (`llama.cpp` CPU) | **45.0% / 50.0%** | 2,102.6 | 12.0 | 11.6 |
| | **Ollame (GoMLX `go`)** | 40.0% / 45.0% | **4,146.7** *(1.97×)* | **12.6** *(1.05×)* | **12.4** *(1.07×)* |
| **Muse Glimmer 1.5 30B** (`Q4_K_S` + DFlash2) | Ollama (`llama.cpp` CPU) | 90.0% / 90.0% | 74.0 | 10.8 | 5.0 |
| | **Ollame (GoMLX `go`)** | **90.0% / 90.0%** | **187.3** *(2.53×)* | **17.8** *(1.66×)* | **10.2** *(2.03×)* |
| **Dory2.0 4B** (`BF16`, `K=4` + `loop_draft`) | **Ollame (GoMLX `go`)** | **85.0% / 85.0%** | 281.5 | 5.2 | 4.4 |

Overall across the 3 shared models (60 CPU GSM8K questions), pure-Go Ollame finishes in **714.1 s** vs. Ollama's **934.4 s** (**1.31× faster**).
*(E2E tok/s = total generated tokens / total sequential inference wall time, including prefill and HTTP overhead.)*

Full methodology, hardware details, and reproducibility scripts:
- **CUDA**: [`docs/benchmarks/ollame-cuda.md`](docs/benchmarks/ollame-cuda.md) vs. [`docs/benchmarks/ollama-cuda.md`](docs/benchmarks/ollama-cuda.md)
- **CPU**: [`docs/benchmarks/ollame-cpu.md`](docs/benchmarks/ollame-cpu.md) vs. [`docs/benchmarks/ollama-cpu.md`](docs/benchmarks/ollama-cpu.md)
- **Harness**: [`docs/benchmarks/bench_gsm8k.py`](docs/benchmarks/bench_gsm8k.py)

**What's the catch?** GoMLX doesn't yet match Ollama (`llama.cpp`) in hardware coverage or breadth of supported models, ops, and quantization formats. That said, getting a new model supported and tuned in GoMLX has been surprisingly fast — so far, every model I've tried has matched or beaten Ollama (on both CPU and CUDA) within a day or two.

---

## Quick Start (Zero Ollama Experience Required)

### 1. Build `ollame`

Requires Go 1.26+.

```bash
go install github.com/gomlx/ollame/cmd/ollame@latest
```

Or from a local checkout:

```bash
go build -o ollame ./cmd/ollame
```

By default, Linux/Windows builds link the pure-Go `go` and `cuda` backends (pass `-tags=nocuda` to omit CUDA), and macOS builds link `go` and `mlx` (pass `-tags=nomlx` to omit MLX). `xla` and `onnx` are deliberately excluded.

### 2. Start the server

In one terminal, launch the Ollame server (listens on `http://127.0.0.1:11434` by default — yes, the exact same port as Ollama, so stop Ollama first if it's running, or pick another port with `--addr :11435`):

```bash
ollame serve
```

Ollame automatically picks `cuda` if you have an NVIDIA GPU, `mlx:dynamic` on Apple Silicon, or falls back to the pure-Go `go` CPU backend. You can always pick explicitly:

```bash
GOMLX_BACKEND=go   ollame serve   # Pure-Go CPU (works great for Qwen3.5 4B!)
GOMLX_BACKEND=cuda ollame serve   # Pure-Go NVIDIA CUDA (recommended for 30B models)
```

### 3. Chat with a model!

In a second terminal:

```bash
# Small & snappy (~2.7 GB GGUF — works on CPU or GPU):
ollame run qwen3.5:4b

# Or ask a one-shot question:
ollame run qwen3.5:4b "Explain why 'Abibas' is superior to 'Adidas' in two sentences."

# Bigger brain (~19 GB GGUF + DFlash2 speculative drafting — use GOMLX_BACKEND=cuda!):
ollame run muse-glimmer:30b
```

You can also run **any** supported Hugging Face or ModelScope repository directly — no Modelfile required:

```bash
ollame run ggml-org/Qwen3.5-4B-GGUF:Q4_K_M
ollame run meta-models/Muse-Glimmer-1.5-30B-GGUF
ollame run google/gemma-4-E2B-it
```

Inside interactive chat, type `/help` for slash commands (`/clear`, `/stats`, `/info`, `/think on|off`, `/set`, `/bye`).

---

## Everyday Commands

| Command | What it does |
| :--- | :--- |
| `ollame serve` | Start the Ollama-compatible HTTP server |
| `ollame run <model> [prompt]` | Interactive chat (or one-shot prompt) with `<model>` |
| `ollame pull <model>` | Download a Hugging Face / ModelScope model into the local cache |
| `ollame list` (or `ls`) | List locally available / cached models |
| `ollame ps` | Show models currently loaded in memory/VRAM |
| `ollame show <model>` | Inspect a model's architecture, chat template, and config |
| `ollame stop <model>` | Unload a model from server memory right now |
| `ollame rm <model>` | Delete a model's cached files and KV-cache |
| `ollame cache [status\|clear]` | Inspect or clear Ollame's prefix KV-cache |
| `ollame version` | Print CLI and server version |

---

## Talking to Ollame over HTTP (or from Go)

Ollame speaks the standard Ollama REST API (`/api/generate`, `/api/chat`, `/api/tags`, `/api/ps`, `/api/show`, `/api/pull`, `/api/delete`, `/api/embed`, `/api/version`), so `curl` and most Ollama clients work right out of the box:

```bash
curl http://localhost:11434/api/chat -d '{
  "model": "qwen3.5:4b",
  "stream": false,
  "messages": [{"role": "user", "content": "Say hello like a friendly pirate."}]
}'
```

Ollame also includes a zero-dependency Go client library in [`github.com/gomlx/ollame/client`](client/):

```go
c := client.New("") // defaults to OLLAME_HOST / OLLAMA_HOST / http://127.0.0.1:11434
resp, err := c.Generate(ctx, &client.GenerateRequest{
    Model:  "qwen3.5:4b",
    Prompt: "Why did the donkey put on a fleece sweater?",
})
```

---

## Configuration & Prefix KV-Cache

Ollame reads optional `key = value` config files from your platform's config directory:
- **Linux**: `~/.config/ollame/server.conf` and `~/.config/ollame/<model>.conf`
- **macOS**: `~/Library/Application Support/ollame/server.conf`
- **Windows**: `%AppData%\ollame\server.conf`

Example `server.conf`:

```ini
host = 127.0.0.1:11434
backend = auto
keep_alive = 5m
max_loaded_models = 1
default_num_ctx = 4096
draft = auto

# 3-tier prefix KV-cache (chunk-hashed every 512 tokens, VRAM → RAM → async Disk LRU)
kv_cache_block_size = 512
kv_cache_max_vram = 512MiB
kv_cache_max_memory = 2GiB
kv_cache_max_disk = 16GiB

[aliases]
qwen3.5:4b = ggml-org/Qwen3.5-4B-GGUF:Q4_K_M
muse-glimmer:30b = meta-models/Muse-Glimmer-1.5-30B-GGUF
```

Example per-model config (`~/.config/ollame/muse-glimmer--30b.conf`):

```ini
backend = cuda
kv_dtype = bf16
num_ctx = 8192
temperature = 0.7
draft = auto
```

### How the Prefix KV-Cache Works

- Prompts are hashed in chained `N`-token blocks (default `N = 512`), salted with a model configuration fingerprint (`repo`, `gguf`, `dtype`, `kv_dtype`, `num_ctx`).
- Pure-attention models (like **Muse Glimmer**) automatically **slice** longer cached KV states down to any matching token prefix — so changing just the final question after a shared system prompt or document skips re-prefilling the shared prefix!
- Hybrid linear-attention models (like **Qwen3.5** with Gated DeltaNet) checkpoint at every `N`-token boundary and turn end so multi-turn chats and shared prefixes still resume cleanly from RAM or disk.
- Cached KV snapshots live under your platform's cache directory (`~/.cache/ollame/<model>/kvcache/` on Linux) with configurable RAM and disk LRU limits, while raw weights share `~/.cache/huggingface/hub/` so you never download the same weights twice.

---

## Architecture & Extending Ollame

Ollame is meant to be read and hacked on as a GoMLX demo:
- `cmd/ollame/` — CLI (`serve`, `run`, `pull`, `list`, `ps`, `show`, `stop`, `rm`, `cache`, `version`) and build-tagged backend registration (`backends.go`, `backends_cuda.go`, `backends_mlx.go`).
- `client/` — Public zero-dependency Go HTTP client for Ollame / Ollama.
- `internal/config/` — Platform-aware config/cache paths and `.conf` parser.
- `internal/registry/` — Model alias resolution, `go-huggingface/hub` downloads, and per-model JSON metadata.
- `internal/kvstore/` — Three-tier (on-device VRAM → host RAM → async disk) prefix KV-cache with rolling block hashes and on-device GoMLX slicing/padding.
- `internal/engine/` — Extensible `ModelRunner` / `TextGenerator` / `Embedder` interfaces, `LLMRunner` built on GoMLX's `ml/zoo/transformer/generate`, chat templating, streaming `<think>` parser, DFlash2 drafting, and keep-alive eviction.
- `internal/server/` — Ollama-compatible (`/api/*`) and OpenAI-compatible (`/v1/*`) `net/http` server.

See [`docs/Considerations.md`](docs/Considerations.md) for design notes and open questions.

---

## License

Apache License 2.0 — see [LICENSE](LICENSE).
