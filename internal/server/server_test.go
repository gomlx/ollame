// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package server_test

import (
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"testing"

	"github.com/gomlx/ollame/client"
	"github.com/gomlx/ollame/internal/config"
	"github.com/gomlx/ollame/internal/engine"
	"github.com/gomlx/ollame/internal/registry"
	"github.com/gomlx/ollame/internal/server"
)

func TestServerAndClientEndpoints(t *testing.T) {
	tmp := t.TempDir()
	paths := config.Paths{
		ConfigDir: filepath.Join(tmp, "config"),
		CacheDir:  filepath.Join(tmp, "cache"),
	}
	cfg := config.DefaultServerConfig()
	cfg.Aliases = map[string]string{"demo": "org/demo-gguf:Q4_K_M"}

	eng := engine.New(paths, cfg)
	defer eng.Close()

	if err := eng.Registry().SaveMeta(registry.ModelMeta{
		Name:              "demo",
		RepoSpec:          "org/demo-gguf:Q4_K_M",
		Size:              123456,
		Architecture:      "qwen3_5",
		Format:            "gguf",
		QuantizationLevel: "Q4_K_M",
		ContextLength:     4096,
	}); err != nil {
		t.Fatal(err)
	}

	srv := server.New(eng, "0.1.0-test")
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	c := client.New(ts.URL)

	t.Run("Health", func(t *testing.T) {
		resp, err := http.Get(ts.URL + "/")
		if err != nil {
			t.Fatal(err)
		}
		defer resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status = %d, want 200", resp.StatusCode)
		}
	})

	t.Run("Version", func(t *testing.T) {
		v, err := c.Version(t.Context())
		if err != nil {
			t.Fatal(err)
		}
		if v != "0.1.0-test" {
			t.Fatalf("version = %q, want 0.1.0-test", v)
		}
	})

	t.Run("TagsAndShow", func(t *testing.T) {
		models, err := c.List(t.Context())
		if err != nil {
			t.Fatal(err)
		}
		if len(models) != 1 || models[0].Name != "demo" {
			t.Fatalf("unexpected models: %+v", models)
		}

		show, err := c.Show(t.Context(), "demo")
		if err != nil {
			t.Fatal(err)
		}
		if show.Details.QuantizationLevel != "Q4_K_M" {
			t.Fatalf("unexpected show details: %+v", show.Details)
		}
	})

	t.Run("PSAndCache", func(t *testing.T) {
		ps, err := c.PS(t.Context())
		if err != nil {
			t.Fatal(err)
		}
		if len(ps) != 0 {
			t.Fatalf("expected 0 running models, got %d", len(ps))
		}
		cs, err := c.CacheStats(t.Context())
		if err != nil {
			t.Fatal(err)
		}
		if len(cs.Models) != 0 {
			t.Fatalf("expected 0 cache entries, got %+v", cs)
		}
	})
}
