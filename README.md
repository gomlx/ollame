# Ollame ("oh-lame")

> *"Mom, can we have Ollama?"*
> *"We have Ollama at home."*
> **Ollama at home:**

**Ollame** is a cheerful, shameless, pure-Go knockoff of [Ollama](https://ollama.com) built to show off [GoMLX](https://github.com/gomlx/gomlx) running real LLMs locally — on your CPU (`go` backend with SIMD/assembly) or NVIDIA GPU (`cuda` backend, pure Go, zero CGo!).

Inspired by the proud bootleg heritage of **Abibas** sneakers and **Mike** sportswear, Ollame speaks the Ollama HTTP protocol, copies the basic CLI commands you already know (or can learn in 30 seconds), pulls GGUF/SafeTensors models straight from Hugging Face and ModelScope, and adds a smart chunk-hashed RAM + disk KV-cache so your follow-up chat turns feel snappy.

Ultimately, it would be lovely to have GoMLX as an optional inference engine inside Ollama itself — until then, there is **Ollame**.

---

## Quick Start (Zero Ollama Experience Required)

### 1. Build `ollame`

You'll need Go 1.26+ (or the GoMLX workspace).

```bash
go install github.com/gomlx/ollame/cmd/ollame@latest
```

Or from a local checkout:

```bash
go build -o ollame ./cmd/ollame
```

### 2. Start the server

In one terminal, start the Ollame server (listens on `http://127.0.0.1:11434` by default — yes, the same port as Ollama, so stop Ollama first if it's running, or pass `--addr :11435`):

```bash
ollame serve
```

Ollame automatically picks `cuda` if you have an NVIDIA GPU, `mlx:dynamic` on Apple Silicon, or falls back to the pure-Go `go` CPU backend. You can force a backend anytime:

```bash
GOMLX_BACKEND=go   ollame serve   # Pure-Go CPU (works great for Qwen3.5 4B!)
GOMLX_BACKEND=cuda ollame serve   # Pure-Go NVIDIA CUDA (required for 30B models)
```

*(Note: Ollame intentionally skips the `xla` backend because XLA doesn't support dynamic shapes.)*

### 3. Chat with a model!

In another terminal:

```bash
# Small & fast (works on CPU or GPU — ~2.7 GB GGUF):
ollame run qwen3.5:4b

# Or ask a single one-shot question:
ollame run qwen3.5:4b "Explain why 'Abibas' is superior to 'Adidas' in two sentences."

# Bigger brain (~19 GB GGUF — use GOMLX_BACKEND=cuda!):
ollame run muse-glimmer:30b
```

You can also run **any** supported Hugging Face or ModelScope repo directly (no Modelfile required):

```bash
ollame run ggml-org/Qwen3.5-4B-GGUF:Q4_K_M
ollame run meta-models/Muse-Glimmer-1.5-30B-GGUF
ollame run google/gemma-4-E2B-it
```

Inside interactive chat, type `/help` for slash commands (`/clear`, `/info`, `/set`, `/bye`).

---

## Everyday Commands

| Command | What it does |
| :--- | :--- |
| `ollame serve` | Start the Ollama-compatible HTTP server |
| `ollame run <model> [prompt]` | Interactive chat (or one-shot prompt) with `<model>` |
| `ollame pull <model>` | Download a Hugging Face / ModelScope model into the local cache |
| `ollame list` (or `ls`) | List locally known / cached models |
| `ollame ps` | Show models currently loaded in memory/VRAM |
| `ollame show <model>` | Inspect a model's architecture, chat template, and config |
| `ollame stop <model>` | Unload a model from server memory right now |
| `ollame rm <model>` | Delete a model's cached files and KV-cache |
| `ollame cache [status\|clear]` | Inspect or clear Ollame's prefix KV-cache |
| `ollame version` | Print CLI and server version |

---

## Talking to Ollame over HTTP (or from Go)

Ollame speaks the standard Ollama REST API (`/api/generate`, `/api/chat`, `/api/tags`, `/api/ps`, `/api/show`, `/api/pull`, `/api/delete`, `/api/embed`, `/api/version`), so `curl` and most Ollama tools work out of the box:

```bash
curl http://localhost:11434/api/chat -d '{
  "model": "qwen3.5:4b",
  "stream": false,
  "messages": [{"role": "user", "content": "Say hello like a friendly pirate."}]
}'
```

There's also a zero-dependency Go client library in [`github.com/gomlx/ollame/client`](client/):

```go
c := client.New("") // defaults to OLLAME_HOST / OLLAMA_HOST / http://127.0.0.1:11434
resp, err := c.Generate(ctx, &client.GenerateRequest{
    Model:  "qwen3.5:4b",
    Prompt: "Why did the gopher cross the road?",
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

# Prefix KV-cache (chunk-hashed every 512 tokens, RAM + disk LRU)
kv_cache_block_size = 512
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

Prefix KV-caches are stored on disk under your platform's cache directory (e.g. `~/.cache/ollame/<model>/kvcache/`), while model weights share the standard `~/.cache/huggingface/hub/` cache so you never download the same weights twice.

---

## License

Apache License 2.0 — see [LICENSE](LICENSE).
