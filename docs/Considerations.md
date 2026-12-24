# Design Considerations & Open Questions

This document records design choices, assumptions, and open questions made while building **Ollame** so they can be reviewed and adjusted later.

---

## Configuration File Format (`server.conf` and `<model>.conf`)

We chose a simple, zero-dependency INI-like `key = value` format (with `#` comments and optional `[aliases]` sections) for `server.conf` and `<model>.conf`, rather than pulling in a third-party TOML or YAML parser.

- **Platform paths**:
  - Config dir: `$OLLAME_CONFIG_DIR` -> `$XDG_CONFIG_HOME/ollame` -> `os.UserConfigDir()/ollame` (`~/.config/ollame` on Linux, `~/Library/Application Support/ollame` on macOS, `%AppData%\ollame` on Windows).
  - Cache dir: `$OLLAME_CACHE_DIR` -> `$XDG_CACHE_HOME/ollame` -> `os.UserCacheDir()/ollame` (`~/.cache/ollame` on Linux, `~/Library/Caches/ollame` on macOS, `%LocalAppData%\ollame` on Windows).
- **Per-model config lookup**: Given a model name or alias (e.g., `qwen3.5:4b` or `ggml-org/Qwen3.5-4B-GGUF:Q4_K_M`), we look up `<configDir>/<sanitized-alias>.conf` first, then `<configDir>/<sanitized-repo-spec>.conf` (replacing `/` and `:` with `--`, e.g., `ggml-org--Qwen3.5-4B-GGUF--Q4_K_M.conf`), so users can configure either by short alias or canonical HuggingFace ID.
- **Question**: Would you prefer JSON, TOML (e.g. `BurntSushi/toml`), or keeping this zero-dependency `key = value` `.conf` format?

## Backend Registration & Avoiding XLA

Because XLA does not support dynamic shapes, `cmd/ollame` deliberately does **not** import `github.com/gomlx/gomlx/backends/default` (which registers `xla` and sets it as default). Instead, `cmd/ollame` directly registers:

- `"go"` (`github.com/gomlx/compute/gobackend`) on all platforms
- `"cuda"` (`github.com/gomlx/compute-cuda`) on Linux/Windows (`amd64`/`arm64`, excluded with `-tags=nocuda`)
- `"mlx"` (`github.com/gomlx/go-darwinml/mlx`, used as `"mlx:dynamic"`) on macOS (`darwin/arm64`, excluded with `-tags=nomlx`)

When `GOMLX_BACKEND` and `server.conf`'s `backend` are unset (or set to `"auto"`), Ollame probes `"cuda"` first (if registered and a CUDA GPU is available), then `"mlx:dynamic"` on Apple Silicon, and falls back to `"go"`.

- **Question**: Should we also support `"onnx"` (`compute-onnx`) via an opt-in build tag `-tags=onnx`, or keep it strictly to `cuda` / `mlx:dynamic` / `go` for now?

## Built-in Friendly Model Aliases

Users can always pass any full HuggingFace or ModelScope repo spec (`ggml-org/Qwen3.5-4B-GGUF:Q4_K_M`, `meta-models/Muse-Glimmer-1.5-30B-GGUF`, `ms://...`), and we also ship a small set of default aliases (overridable in `server.conf` `[aliases]`):

- `qwen3.5` / `qwen3.5:4b` -> `ggml-org/Qwen3.5-4B-GGUF:Q4_K_M`
- `muse-glimmer` / `muse-glimmer:30b` -> `meta-models/Muse-Glimmer-1.5-30B-GGUF`

For `meta-models/Muse-Glimmer-1.5-30B-GGUF` (19+ GB), when no explicit backend is configured for the model and auto-detection picks `"go"` (CPU), should Ollame warn or refuse to run on `"go"`? For now we log a clear warning when loading a large (>10 GB) model on the `"go"` backend, rather than hard-failing, while defaulting to `"cuda"` whenever a GPU is available.

- **Question**: Should `muse-glimmer` enforce `backend = cuda` by default unless explicitly overridden?

## Prefix KV-Cache Chunking, Hashing, and Slicing Scheme

To support fast prefix reuse across multi-turn chats and shared system/document prompts for **both** pure-attention models (like Muse Glimmer) and hybrid linear-attention models (like Qwen3.5 with Gated DeltaNet), we designed a two-tier (in-memory LRU + on-disk LRU) KV-cache store (`internal/kvstore`) with the following scheme:

- **Block size `N`**: Configurable via `kv_cache_block_size` (default `512` tokens).
- **Rolling prefix hashes**: For a token sequence `t[0..L)`, we compute chained SHA-256 block hashes `H_k = SHA256(H_{k-1} || modelConfigFingerprint || t[(k-1)*N : k*N])` for every block boundary `k*N`, plus the full-sequence hash `H_full` for the exact turn end (so multi-turn chat resumes with zero recomputation even when turns are shorter than 512 tokens!).
- **Slicing vs. Checkpoints**:
  - For **sliceable** caches (`KVCache.IsSliceable(L) == true`: no `LinearLayer` and no wrapped `LocalLayer`), a single snapshot at length `L` can be sliced down to any prefix `P < L` using `KVCache.SliceTensors`, and we index its block boundaries AND exact token prefix so partial matches down to the exact shared token prefix can be sliced directly!
  - For **non-sliceable** caches (hybrid Gated DeltaNet in Qwen3.5, or Muse Glimmer once past its sliding window), recurrent/ring states cannot be rolled backward, so chunked prefill (`PrefillChunkSize = 512`) captures exact checkpoints at every multiple of `N` (512, 1024, 1536, ...) plus the final turn length!
- **Always leave >= 1 token to prefill**: Even if 100% of a prompt is cached, we restore at most `len(prompt) - 1` tokens so the final token is always evaluated to produce fresh next-token logits (and draft hidden states) without ever storing huge vocab-sized logits in the cache.
- **On-disk storage**: Stored under `<cacheDir>/<sanitized-model>/kvcache/<hash>.kvcache` using a compact binary header + raw tensor bytes (dtype, shape, scope key, raw payload), evicted LRU when exceeding `kv_cache_max_disk`. In-memory entries are evicted LRU when exceeding `kv_cache_max_memory` (demoting to disk if enabled).
- **Model config fingerprint**: The cache key includes a fingerprint of `(modelSpec, ggufFile, computeDType, kvDType, numCtx)` so changing `kv_dtype` or quantization never loads incompatible tensors.

- **Question**: Is `512` a good default block size, and should on-disk KV-cache persistence be enabled by default (e.g. `16GiB`) or opt-in? Currently enabled by default with `2GiB` RAM and `16GiB` disk limits.

## Ollama Protocol Coverage & Differences

We implement the core Ollama REST API:

- `GET /`, `HEAD /`, `GET /api/version`
- `GET /api/tags`, `GET /api/ps`, `POST /api/show`
- `POST /api/pull`, `DELETE /api/delete`
- `POST /api/generate` (streaming NDJSON & non-streaming JSON)
- `POST /api/chat` (streaming NDJSON & non-streaming JSON, multi-turn chat templating, `<think>...</think>` separation)
- `POST /api/embed` (for sentence-embedding models supported by `go-huggingface/models/transformer`, demonstrating extensibility!)

Not implemented yet (intentionally kept simple for this demo):
- `POST /api/create` (Modelfile creation), `POST /api/copy`, `POST /api/push`, `/api/blobs/*`
- OpenAI-compatible `/v1/chat/completions` endpoint (easy to add later as a thin wrapper over `engine.Chat`).
- Tool calling JSON parsing (`tool_calls`).

- **Question**: Would you like `/v1/chat/completions` added as well, or stick strictly to the Ollama `/api/*` protocol for now?

## Model Discovery in `GET /api/tags` and `ollame list`

Models are managed via `go-huggingface/hub`, which shares the standard `~/.cache/huggingface/hub` (and `~/.cache/modelscope/hub`) cache directories. Ollame additionally stores a lightweight per-model JSON metadata file under `<cacheDir>/models/<sanitized-model>.json` when a model is pulled or run.

- When listing models (`GET /api/tags` / `ollame list`), we return all models registered in `<cacheDir>/models/*.json` **plus** any default starter aliases whose backing HuggingFace repo is already present in `~/.cache/huggingface/hub` (auto-discovered on first list/run so already-cached models like `ggml-org/Qwen3.5-4B-GGUF` and `meta-models/Muse-Glimmer-1.5-30B-GGUF` work immediately without re-downloading!).
- **Question**: Should `ollame list` also scan *all* `models--*` directories in `~/.cache/huggingface/hub` (which may include non-LLM models like ViT, TTS, SAM2, BERT), or only show explicitly pulled/known Ollame models + discovered starter LLMs? We chose the latter to avoid cluttering `ollame list` with image/audio models, while still allowing any repo spec to be passed directly to `ollame run` or `ollame pull`.

## Chat Templating & Thinking Tag Handling

`go-huggingface/tokenizers` currently extracts default system prompts from Jinja templates (`DefaultSystemPrompt`), while full Jinja2 evaluation is not yet in `go-huggingface`. For `ollame`, `internal/engine/template.go` implements multi-turn chat formatting by inspecting the model's tokenizer special tokens and `chat_template` metadata, supporting:

- **Muse Glimmer** (`<|start|>role<|message|>...<|eot|>`, `<|start|>assistant to=user<|message|>`, reasoning/thinking channel support)
- **ChatML / Qwen3 / Qwen3.5** (`<|im_start|>role\n...<|im_end|>\n`, optional `<think>` / empty `<think>\n\n</think>\n\n` when `think=false`)
- **Gemma 4** (`<bos><|turn>role\n...<turn|>\n`)
- **Gemma 2 / 3** (`<bos><start_of_turn>role\n...<end_of_turn>\n`)
- **Llama 3** (`<|begin_of_text|><|start_header_id|>role<|end_header_id|>\n\n...<|eot_id|>`)
- Fallback plain format when none of the above special tokens are present.

For models that emit `<think>...</think>` blocks (such as Qwen3.5) or thought channels (such as Muse Glimmer's `<|thought|>...<|message|>`), our streaming parser separates reasoning tokens into Ollama's `thinking` field and final answer tokens into `response` / `message.content`.

- **Question**: Should we eventually move multi-turn chat template rendering into `go-huggingface/tokenizers` so other GoMLX apps can share it?

## Extensibility for Future Modalities (Multimodal, Embeddings, Image, Audio)

`internal/engine` separates model lifecycle (loading, keep-alive eviction, concurrency serialization, backend pooling) from modality-specific execution via a `ModelRunner` interface (`Kind() ModelKind`, `Info()`, `Close()`), with optional capability interfaces (`TextGenerator`, `Embedder`, and room for future `VisionGenerator` / `AudioSynthesizer`). Adding image-input multimodal LLMs (e.g., Gemma 4 vision or Qwen-VL) or TTS/image models only requires implementing a new runner and registering it in the engine's loader factory.

## Concurrency & Model Eviction

- Like Ollama's default single-slot mode, each loaded model serializes generation requests via a per-model mutex (because `generate.Generator` reuses a single compiled executor set and donates KV cache buffers).
- `max_loaded_models` defaults to `1` (important when serving 19 GB models like Muse Glimmer 30B alongside smaller models on a 32 GB GPU). When a different model is requested and capacity is full, the least-recently-used idle model is unloaded and finalized before loading the new one.
- A background reaper unloads idle models once their `keep_alive` timer expires (default `5m`, configurable per request via `keep_alive`, or `keep_alive: "0"` to unload immediately).

## Speculative Decoding (DFlash / DFlash2)

When a HuggingFace repo contains a companion `dflash*.gguf` draft model (like `meta-models/Muse-Glimmer-1.5-30B-GGUF` if present) and `draft = auto` (the default), Ollame automatically loads the DFlash2 drafter and attaches it to `generate.Generator.WithDrafter(...)` using shared donated weights (`store.WithKeepUnusedOnDonate(true)`). Users can disable drafting via `draft = none` in `server.conf`/`<model>.conf` or per-request via `options.draft_num_predict = 0`.
