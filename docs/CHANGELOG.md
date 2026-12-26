## v0.1.1 - 2026-12-26

# Changelog

All notable changes to **Ollame** (`github.com/gomlx/ollame`) are documented in this file.

## Unreleased

- 2026-12-26:
  - `internal/kvstore`:
    - Released on-device buffers (`Tensor.ToLocal()` / `Tensor.InvalidateOnDevice()`) immediately whenever KV-cache entries move to or are served from Tier-2 Host RAM (`demoteVRAMToHost`, Tier-2 RAM hits, and Tier-3 Disk → RAM promotions for both target and draft KV-caches), preventing host-RAM cache entries from pinning GPU VRAM after on-device slice/pad ops (even with `--kv-max-vram 0`) and avoiding a redundant host-to-host copy on Tier-1 → Tier-2 demotion. Added `TestTier2HostRAMReleasesOnDeviceBuffers`.
  - `docs/benchmarks/`, `README.md`:
    - Re-ran all GPU (`cuda`, `--limit 100`) and CPU (`go`, `--limit 20`) GSM8K benchmarks after `gomlx` PR #525 (prompt-token pruning before KV-shared layers), `compute` PR #132 (AVX-512 Direct-LHS BF16 GEMM & physical-core pinning), and the default `Float16` KV-cache for quantized GGUFs, and updated `ollame-cuda.md`, `ollame-cpu.md`, and `README.md` tables (Gemma 4 E2B prefill jumped to **63,201 tok/s** on CUDA [**2.28×** Ollama] and **4,147 tok/s** on CPU [**1.97×** Ollama]; Ollame now beats Ollama on prefill across all 3 models on both GPU and CPU).

- 2026-12-25:
  - `internal/config`, `internal/engine`, `cmd/ollame`:
    - Defaulted KV-cache dtype to `Float16` for Float32-compute (quantized) GGUF models under `default_kv_dtype = auto` (matching Ollama's `OLLAMA_KV_CACHE_TYPE` default of `f16` while keeping unquantized BF16 models on `BFloat16`), and added server-wide `default_kv_dtype` (`server.conf`), `OLLAME_KV_CACHE_TYPE`/`OLLAMA_KV_CACHE_TYPE`, and `--kv-dtype` (`ollame serve`) overrides.
  - `internal/kvstore`, `internal/engine`:
    - Extended all three prefix KV-cache tiers (**Tier 1 VRAM → Tier 2 Host RAM → Tier 3 Async Disk**, `.kvcache` v2 format with backward-compatible v1 reader) to persist and restore speculative DFlash/DFlash2 drafter KV-caches (`PutWithDraft`, `PutOwnedOnDeviceWithDraft`, `LookupWithDraft`, `DraftOnDeviceOps`, `DraftMeta`, `DraftLookupRequest`).
    - Kept target and draft KV-cache restoration decoupled (preventing `ollama/ollama#20517`): when a prefix rewind slices the target KV-cache past a wrapped sliding-window draft cache, the target prefix cache is preserved and only the draft cache resets; multi-turn continuations align across the small trailing verify block (`<= BlockSize`) so both target and draft restore cleanly even post-wrap. Added 3-tier, rewind, mismatch, and v1 compatibility unit tests in `kvstore_test.go`.
  - `docs/benchmarks/`:
    - Added CPU GSM8K (`--limit 20`) benchmark reports comparing Ollama (`ollama-cpu.md`) vs. Ollame pure-Go `go` backend (`ollame-cpu.md`, built with `GOEXPERIMENT=simd`) on AMD Ryzen 9 9950X3D across `qwen3.5:4b`, `gemma4:e2b-it-bf16`, and `muse-glimmer-1.5:30b` (updated after Go CPU backend BF16 optimizations: **1.40×** faster overall wall time, **665.7 s vs. 934.4 s**).
  - `internal/engine`:
    - Fixed `LLMRunner.encodePrompt` for `raw=true` completions on models whose `tokenizer.json` `TemplateProcessing` does not automatically insert BOS (such as `google/gemma-4-E2B-it`): prepends `template.BOSPrefix`'s token ID when missing from `ids[0]`, without duplicating BOS when already present. Added `TestEncodePromptRawPrependsMissingBOS` in `template_test.go`.

- 2026-12-24:
  - Initial working release of **Ollame** (`github.com/gomlx/ollame`):
    - **Backends (`cmd/ollame/backends*.go`)**: Links `"go"` on all platforms, `"cuda"` on Linux/Windows (`!nocuda`), and `"mlx"` on macOS (`!nomlx`); intentionally excludes `xla` and `onnx`.
    - **Configuration (`internal/config`)**: Platform-aware config/cache paths and `server.conf` / `<model>.conf` parser with byte-size and duration helpers and default aliases (`qwen3.5:4b`, `muse-glimmer:30b`).
    - **Model Registry (`internal/registry`)**: Hugging Face & ModelScope model management via `go-huggingface/hub`, selective GGUF variant + companion DFlash download, per-model metadata JSON under `<cacheDir>/models/`, and auto-discovery of locally cached starter models.
    - **Prefix KV-Cache (`internal/kvstore`)**: Three-tier **On-Device VRAM → Host RAM → Async Disk** LRU prefix cache under `<cacheDir>/<model>/kvcache/` using chained `N`-token SHA-256 block hashes (default `N=512`, `MinPrefixTokens=64`), performing Tier-1 compacting, slicing, cloning, and padding 100% on-device via GoMLX `kvcache.OnDeviceOps` graphs, with zero-copy `OnFinalKVCache` turn-end handoff and non-blocking background disk writes (`--kv-max-vram`, `kv_cache_max_vram`).
    - **Inference Engine (`internal/engine`)**: Extensible `ModelRunner` / `TextGenerator` / `Embedder` architecture, `LLMRunner` powered by GoMLX `ml/zoo/transformer/generate` + auto-loaded DFlash2 speculative drafting, multi-family chat templating (ChatML/Qwen, Muse Glimmer, Gemma 2/3/4, Llama 3), UTF-8-safe incremental stream decoding, streaming `<think>` parser, stop-string buffering, and `keep_alive` eviction.
    - **HTTP Server & Public Client (`internal/server`, `client`)**: Ollama-compatible REST API (`/`, `/api/version`, `/api/tags`, `/api/ps`, `/api/show`, `/api/pull`, `/api/delete`, `/api/generate`, `/api/chat`, `/api/embed`) plus `/api/ollame/cache`, OpenAI-compatible endpoints (`GET /v1/models`, `GET /v1/models/{model}`, `POST /v1/completions`, `POST /v1/chat/completions` streaming & non-streaming), and a zero-dependency public Go client library (`github.com/gomlx/ollame/client`).
    - **CLI (`cmd/ollame`)**: `serve`, `run` (interactive REPL + one-shot), `pull`, `list`/`ls`, `ps`, `show`, `stop`, `rm`, `cache`, and `version`.
    - **Benchmarks (`docs/benchmarks/`)**: Reproducible `lm_eval` GSM8K benchmark harness (`bench_gsm8k.py`) and CUDA benchmark reports comparing Ollama (`ollama-cuda.md`) vs. Ollame (`ollame-cuda.md`) on RTX 5090.
    - **Docs & Branding**: Friendly humorous `README.md` with GoMLX badges (including Sponsor) and custom donkey-in-llama-disguise mascot (`docs/ollame-mascot.png`), `.agents/AGENTS.md`, and `docs/Considerations.md`.
