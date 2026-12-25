// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package config

import (
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestSanitizeModelName(t *testing.T) {
	cases := []struct {
		in   string
		want string
	}{
		{"ggml-org/Qwen3.5-4B-GGUF:Q4_K_M", "ggml-org--Qwen3.5-4B-GGUF--Q4_K_M"},
		{"meta-models/Muse-Glimmer-1.5-30B-GGUF", "meta-models--Muse-Glimmer-1.5-30B-GGUF"},
		{"qwen3.5:4b", "qwen3.5--4b"},
		{"../evil/path", "__--evil--path"},
	}
	for _, tc := range cases {
		if got := SanitizeModelName(tc.in); got != tc.want {
			t.Errorf("SanitizeModelName(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
}

func TestParseByteSize(t *testing.T) {
	cases := []struct {
		in   string
		want int64
	}{
		{"0", 0},
		{"off", 0},
		{"512MiB", 512 << 20},
		{"2GiB", 2 << 30},
		{"16GB", 16_000_000_000},
		{"1.5G", int64(1.5 * float64(1<<30))},
		{"4096", 4096},
	}
	for _, tc := range cases {
		got, err := ParseByteSize(tc.in)
		if err != nil {
			t.Fatalf("ParseByteSize(%q) error: %v", tc.in, err)
		}
		if got != tc.want {
			t.Errorf("ParseByteSize(%q) = %d, want %d", tc.in, got, tc.want)
		}
	}
}

func TestLoadServerAndModelConfig(t *testing.T) {
	t.Setenv("OLLAME_HOST", "")
	t.Setenv("OLLAMA_HOST", "")
	t.Setenv("GOMLX_BACKEND", "")
	t.Setenv("OLLAME_KV_CACHE_TYPE", "")
	t.Setenv("OLLAMA_KV_CACHE_TYPE", "")

	tmp := t.TempDir()
	paths := Paths{
		ConfigDir: filepath.Join(tmp, "config"),
		CacheDir:  filepath.Join(tmp, "cache"),
	}
	if err := os.MkdirAll(paths.ConfigDir, 0o755); err != nil {
		t.Fatal(err)
	}

	serverConf := `
# Global config
host = 0.0.0.0:11435
backend = cuda
keep_alive = 10m
max_loaded_models = 2
default_num_ctx = 8192
default_kv_dtype = f16
kv_cache_block_size = 256
kv_cache_max_memory = 4GiB
kv_cache_max_disk = 32GiB

[aliases]
tiny = Qwen/Qwen3-0.6B
`
	if err := os.WriteFile(paths.ServerConfigPath(), []byte(serverConf), 0o644); err != nil {
		t.Fatal(err)
	}

	srv, err := LoadServerConfig(paths)
	if err != nil {
		t.Fatalf("LoadServerConfig failed: %v", err)
	}
	if srv.Host != "0.0.0.0:11435" || srv.Backend != "cuda" {
		t.Errorf("unexpected host/backend: %q / %q", srv.Host, srv.Backend)
	}
	if srv.KeepAlive != 10*time.Minute || srv.MaxLoadedModels != 2 || srv.DefaultNumCtx != 8192 || srv.DefaultKVDType != "f16" {
		t.Errorf("unexpected timing/limits/kv_dtype: %+v", srv)
	}
	if srv.KVCacheBlockSize != 256 || srv.KVCacheMaxMemory != 4<<30 || srv.KVCacheMaxDisk != 32<<30 {
		t.Errorf("unexpected kvcache settings: %+v", srv)
	}
	if srv.Aliases["tiny"] != "Qwen/Qwen3-0.6B" {
		t.Errorf("missing custom alias: %+v", srv.Aliases)
	}
	if srv.Aliases["qwen3.5:4b"] != "ggml-org/Qwen3.5-4B-GGUF:Q4_K_M" {
		t.Errorf("default alias lost: %+v", srv.Aliases)
	}

	modelConf := `
backend = go
kv_dtype = f16
temperature = 0.6
top_k = 40
top_p = 0.9
think = false
system = "You are concise."
`
	if err := os.WriteFile(paths.ModelConfigPath("qwen3.5:4b"), []byte(modelConf), 0o644); err != nil {
		t.Fatal(err)
	}
	mc, err := LoadModelConfig(paths, "qwen3.5:4b", "ggml-org/Qwen3.5-4B-GGUF:Q4_K_M")
	if err != nil {
		t.Fatalf("LoadModelConfig failed: %v", err)
	}
	if mc.Backend != "go" || mc.KVDType != "f16" || mc.System != "You are concise." || !mc.SystemSet {
		t.Errorf("unexpected model config: %+v", mc)
	}
	if mc.Temperature == nil || *mc.Temperature != 0.6 || mc.TopK == nil || *mc.TopK != 40 || mc.Think == nil || *mc.Think {
		t.Errorf("unexpected model sampling/think config: %+v", mc)
	}
}
