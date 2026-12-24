// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package registry

import (
	"path/filepath"
	"testing"

	"github.com/gomlx/ollame/internal/config"
)

func TestResolveAndSaveMeta(t *testing.T) {
	tmp := t.TempDir()
	paths := config.Paths{
		ConfigDir: filepath.Join(tmp, "config"),
		CacheDir:  filepath.Join(tmp, "cache"),
	}
	reg := New(paths, config.DefaultAliases())

	spec, display := reg.Resolve("qwen3.5:4b")
	if spec != "ggml-org/Qwen3.5-4B-GGUF:Q4_K_M" || display != "qwen3.5:4b" {
		t.Fatalf("Resolve(qwen3.5:4b) = (%q, %q)", spec, display)
	}
	spec2, _ := reg.Resolve("qwen3.5:latest")
	if spec2 != "ggml-org/Qwen3.5-4B-GGUF:Q4_K_M" {
		t.Fatalf("Resolve(qwen3.5:latest) = %q", spec2)
	}
	spec3, _ := reg.Resolve("google/gemma-4-E2B-it")
	if spec3 != "google/gemma-4-E2B-it" {
		t.Fatalf("Resolve(direct) = %q", spec3)
	}

	meta := ModelMeta{
		Name:              "qwen3.5:4b",
		RepoSpec:          spec,
		GGUFFile:          "Qwen3.5-4B-Q4_K_M.gguf",
		Size:              2_700_000_000,
		Architecture:      "qwen3_5",
		Format:            "gguf",
		ParameterSize:     "4B",
		QuantizationLevel: "Q4_K_M",
		ContextLength:     32768,
	}
	if err := reg.SaveMeta(meta); err != nil {
		t.Fatalf("SaveMeta failed: %v", err)
	}

	got, err := reg.Get("qwen3.5:4b")
	if err != nil {
		t.Fatalf("Get failed: %v", err)
	}
	if got.RepoSpec != spec || got.GGUFFile != meta.GGUFFile || got.Size != meta.Size {
		t.Fatalf("unexpected Get result: %+v", got)
	}
}
