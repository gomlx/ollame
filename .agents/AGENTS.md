# Developer Summary for AI Agents (`ollame`)

Welcome to the `ollame` codebase — a lightweight, hackable Ollama-compatible LLM server and CLI demonstrating [GoMLX](https://github.com/gomlx/gomlx) inference.

---

## 1. Project Overview & Goals

**Ollame** (`github.com/gomlx/ollame`) mimics the core [Ollama](https://ollama.com) HTTP API and CLI (`serve`, `run`, `pull`, `list`, `ps`, `show`, `rm`, `stop`, `cache`, `version`), powered by:
- **GoMLX (`github.com/gomlx/gomlx` & `github.com/gomlx/compute`)**: Computation graphs, KV-cached autoregressive generation (`ml/zoo/transformer/generate`), speculative DFlash/DFlash2 draft decoding (`ml/zoo/transformer/dflash`), and dynamic-shape execution on `"cuda"`, `"mlx:dynamic"`, and pure-Go `"go"` backends (**never `"xla"`**, which does not support dynamic shapes).
- **`github.com/gomlx/go-huggingface`**: Downloading and caching HuggingFace / ModelScope models (SafeTensors, quantized GGUF, NVFP4), pure-Go tokenizers, and transformer model graph conversion.

Generic LLM generation logic belongs in `github.com/gomlx/gomlx/ml/zoo/transformer/generate` (and `ml/layers/attention/kvcache`), while `ollame` holds server/CLI/config/KV-prefix-cache/Ollama-protocol glue.

---

## 2. File & Package Structure

Keep the repository root minimal. Almost all code lives under `cmd/ollame/` and `internal/`, plus the public `client/` package:

```
ollame/
├── .agents/AGENTS.md          # This guide (symlinked from local GEMINI.md)
├── LICENSE                    # Apache-2.0
├── README.md                  # User-friendly, humorous quickstart guide
├── go.mod                     # module github.com/gomlx/ollame
├── docs/
│   ├── CHANGELOG.md           # Project changelog (update on every notable change)
│   ├── Considerations.md      # Design trade-offs and open questions
│   └── benchmarks/            # Reproducible lm_eval GSM8K harness and CUDA benchmark reports
├── client/                    # Public Go HTTP client library for Ollame / Ollama APIs
│   ├── client.go
│   ├── types.go
│   └── client_test.go
├── cmd/ollame/                # CLI binary (`ollame serve|run|pull|list|ps|show|rm|stop|cache|version`)
│   ├── main.go
│   ├── backends.go            # Always links pure-Go "go" backend (excludes xla & onnx)
│   ├── backends_cuda.go       # Linux/Windows "cuda" backend (//go:build ... && !nocuda)
│   ├── backends_mlx.go        # macOS "mlx" backend (//go:build darwin && !nomlx)
│   ├── serve.go
│   ├── run.go
│   └── commands.go
└── internal/
    ├── config/                # Platform-aware config/cache paths + server.conf / <model>.conf
    ├── kvstore/               # 3-tier prefix KV-cache (on-device VRAM → host RAM → async disk LRU)
    ├── registry/              # Model resolution, aliases, go-huggingface/hub wrapper, metadata JSON
    ├── engine/                # Extensible ModelRunner, LLMRunner, chat templates, thinking parser, keep-alive
    └── server/                # Ollama-compatible (/api/*) + OpenAI-compatible (/v1/*) HTTP API server
```

---

## 3. Architectural Conventions & Subtleties

### Backends (No XLA or ONNX)
- `cmd/ollame/backends.go` links `"go"` on all platforms, `backends_cuda.go` links `"cuda"` on Linux/Windows (`!nocuda`), and `backends_mlx.go` links `"mlx"` on macOS (`!nomlx`). Both `"xla"` and `"onnx"` are intentionally excluded.
- Auto-selection prefers `"cuda"` -> `"mlx:dynamic"` -> `"go"`. Override via `GOMLX_BACKEND`, `server.conf`, `<model>.conf`, or `--backend`.
- Large models like `meta-models/Muse-Glimmer-1.5-30B-GGUF` (~19 GB) require `GOMLX_BACKEND=cuda` (32 GB+ VRAM recommended); smaller models like `ggml-org/Qwen3.5-4B-GGUF:Q4_K_M` run on both `go` (CPU) and `cuda`.

### Prefix KV-Cache (`internal/kvstore`)
- Three-tier LRU hierarchy: **Tier 1 On-Device VRAM** (`kv_cache_max_vram`, default `512MiB`, using `kvcache.OnDeviceOps` GoMLX graphs to compact/slice/pad 100% on-device with zero host transfers) → **Tier 2 Host RAM** (`kv_cache_max_memory`, default `2GiB`) → **Tier 3 Async Disk** (`kv_cache_max_disk`, default `16GiB`, written by a background goroutine under `<cacheDir>/<sanitized-model>/kvcache/`).
- Uses chained SHA-256 block hashes every `N` tokens (default `N = 512`), keyed by a model configuration fingerprint (`modelSpec`, `ggufFile`, `computeDType`, `kvDType`, `numCtx`), requiring at least `64` matching leading tokens (`DefaultMinPrefixTokens`) and always leaving at least 1 uncached prompt token.
- Supports **both** sliceable pure-attention caches and non-sliceable caches (hybrid Gated DeltaNet in Qwen3.5 or wrapped sliding windows); prompts ≤ 2,048 uncached tokens run in a single fast `Const(0)` prefill pass and transfer ownership at turn end via `OnFinalKVCache`.

### Configuration & Cache Directories
- Config directory: `$OLLAME_CONFIG_DIR` -> `$XDG_CONFIG_HOME/ollame` -> `os.UserConfigDir()/ollame` (`~/.config/ollame` on Linux).
  - `server.conf`: global server settings & `[aliases]`
  - `<model>.conf`: per-model overrides (checked by alias name, then sanitized repo spec)
- Cache directory: `$OLLAME_CACHE_DIR` -> `$XDG_CACHE_HOME/ollame` -> `os.UserCacheDir()/ollame` (`~/.cache/ollame` on Linux).
  - `models/<model>.json`: per-model metadata sidecar
  - `<model>/kvcache/`: on-disk KV-cache blobs
- Raw model weights continue to live in `go-huggingface`'s shared caches (`~/.cache/huggingface/hub`, `~/.cache/modelscope/hub`).

### Error Handling & Go Style
- Follow GoMLX conventions (see `../gomlx/.agents/AGENTS.md`):
  - Apache-2.0 SPDX copyright header on normal `.go` files: `// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0`
  - Modern Go (`slices`, `maps`, `min`/`max`, `for range`, `any`, `t.Context()`).
  - Standard Go error returns with clear context (`fmt.Errorf("...: %w", err)` or `github.com/pkg/errors`).
  - Organize tests with `t.Run()` subtests; keep unit tests fast and offline (no network downloads in `go test ./...`).
- When testing packages that initialize CUDA, always pass `-p 1` to `go test`.

---

## 4. Documentation & Changelog

- Record user-visible or API changes in `docs/CHANGELOG.md` (grouped by `YYYY-MM-DD`).
- Keep `.agents/AGENTS.md` updated whenever packages, architecture, or conventions change.
- Record open design questions or non-obvious trade-offs in `docs/Considerations.md`.
