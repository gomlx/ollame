// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

// Command ollame is a lightweight, Ollama-compatible LLM server and CLI powered by GoMLX.
package main

import (
	"fmt"
	"os"
)

const version = "0.1.0-ollame"

func main() {
	if len(os.Args) < 2 {
		printUsage()
		os.Exit(0)
	}

	cmd := os.Args[1]
	args := os.Args[2:]

	var err error
	switch cmd {
	case "serve", "start":
		err = cmdServe(args)
	case "run":
		err = cmdRun(args)
	case "pull":
		err = cmdPull(args)
	case "list", "ls":
		err = cmdList(args)
	case "ps":
		err = cmdPS(args)
	case "show":
		err = cmdShow(args)
	case "rm", "delete":
		err = cmdRemove(args)
	case "stop":
		err = cmdStop(args)
	case "cache":
		err = cmdCache(args)
	case "version", "-v", "--version":
		err = cmdVersion(args)
	case "help", "-h", "--help":
		printUsage()
	default:
		fmt.Fprintf(os.Stderr, "Error: unknown command %q\n\n", cmd)
		printUsage()
		os.Exit(2)
	}

	if err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		os.Exit(1)
	}
}

func printUsage() {
	fmt.Print(`Ollame — a cheerful, pure-Go Ollama knockoff powered by GoMLX.

Usage:
  ollame <command> [flags] [arguments]

Commands:
  serve                Start the Ollama-compatible HTTP server
  run <model> [prompt] Run an interactive chat (or one-shot prompt) with a model
  pull <model>         Download a model from Hugging Face or ModelScope
  list (ls)            List locally available models
  ps                   List models currently loaded in memory/VRAM
  show <model>         Show metadata, chat template, and config for a model
  stop <model>         Unload a running model from memory
  rm <model>           Delete a cached model and its KV-cache
  cache [status|clear] Inspect or clear Ollame's prefix KV-cache
  version              Print client and server version
  help                 Show this help message

Starter model aliases:
  qwen3.5:4b           ggml-org/Qwen3.5-4B-GGUF:Q4_K_M  (works on go CPU & cuda)
  muse-glimmer:30b     meta-models/Muse-Glimmer-1.5-30B-GGUF (use GOMLX_BACKEND=cuda)

Environment variables:
  GOMLX_BACKEND        Compute backend override ("cuda", "go", "mlx:dynamic")
  OLLAME_HOST          Server listen/connect address (fallback: OLLAMA_HOST, default: 127.0.0.1:11434)
  OLLAME_CONFIG_DIR    Override config directory (default: ~/.config/ollame on Linux)
  OLLAME_CACHE_DIR     Override cache directory (default: ~/.cache/ollame on Linux)
  HF_TOKEN             Optional Hugging Face auth token for gated repos
`)
}
