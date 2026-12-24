// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package server_test

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/gomlx/ollame/internal/config"
	"github.com/gomlx/ollame/internal/engine"
	"github.com/gomlx/ollame/internal/kvstore"
	"github.com/gomlx/ollame/internal/registry"
	"github.com/gomlx/ollame/internal/server"
)

type fakeTextRunner struct {
	meta         registry.ModelMeta
	lastGenerate engine.GenerateParams
	lastChat     engine.ChatParams
}

func (f *fakeTextRunner) Kind() engine.ModelKind   { return engine.KindLLM }
func (f *fakeTextRunner) Meta() registry.ModelMeta { return f.meta }
func (f *fakeTextRunner) BackendName() string      { return "fake" }
func (f *fakeTextRunner) MemoryBytes() int64       { return 1024 }
func (f *fakeTextRunner) ShowInfo() engine.ShowInfo {
	return engine.ShowInfo{Meta: f.meta, Capabilities: []string{"completion"}}
}
func (f *fakeTextRunner) Close()                     {}
func (f *fakeTextRunner) KVCacheStats() *kvstore.Stats { return nil }
func (f *fakeTextRunner) ClearKVCache() error        { return nil }

func (f *fakeTextRunner) Generate(_ context.Context, params engine.GenerateParams, onChunk func(engine.StreamChunk) bool) (*engine.GenerationStats, error) {
	f.lastGenerate = params
	onChunk(engine.StreamChunk{Content: "42"})
	onChunk(engine.StreamChunk{Content: "!"})
	return &engine.GenerationStats{
		PromptEvalCount:    10,
		CachedPromptTokens: 5,
		EvalCount:          2,
		DoneReason:         "stop",
		TotalDuration:      10 * time.Millisecond,
	}, nil
}

func (f *fakeTextRunner) Chat(_ context.Context, params engine.ChatParams, onChunk func(engine.StreamChunk) bool) (*engine.GenerationStats, error) {
	f.lastChat = params
	onChunk(engine.StreamChunk{Thinking: "thinking..."})
	onChunk(engine.StreamChunk{Content: "Hello "})
	onChunk(engine.StreamChunk{Content: "world"})
	return &engine.GenerationStats{
		PromptEvalCount: 12,
		EvalCount:       3,
		DoneReason:      "stop",
		TotalDuration:   15 * time.Millisecond,
	}, nil
}

func TestOpenAICompatibleEndpoints(t *testing.T) {
	tmp := t.TempDir()
	paths := config.Paths{
		ConfigDir: filepath.Join(tmp, "config"),
		CacheDir:  filepath.Join(tmp, "cache"),
	}
	cfg := config.DefaultServerConfig()
	cfg.Aliases = map[string]string{"demo": "org/demo-gguf:Q4_K_M"}

	eng := engine.New(paths, cfg)
	defer eng.Close()

	meta := registry.ModelMeta{
		Name:       "demo",
		RepoSpec:   "org/demo-gguf:Q4_K_M",
		ModifiedAt: time.Unix(1700000000, 0).UTC(),
	}
	if err := eng.Registry().SaveMeta(meta); err != nil {
		t.Fatal(err)
	}
	runner := &fakeTextRunner{meta: meta}
	eng.RegisterRunner("demo", runner)

	srv := server.New(eng, "0.1.0-test")
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	t.Run("ModelsListAndGet", func(t *testing.T) {
		resp, err := http.Get(ts.URL + "/v1/models")
		if err != nil {
			t.Fatal(err)
		}
		defer resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status = %d, want 200", resp.StatusCode)
		}
		var list struct {
			Object string `json:"object"`
			Data   []struct {
				ID string `json:"id"`
			} `json:"data"`
		}
		if err := json.NewDecoder(resp.Body).Decode(&list); err != nil {
			t.Fatal(err)
		}
		if list.Object != "list" || len(list.Data) != 1 || list.Data[0].ID != "demo" {
			t.Fatalf("unexpected models list: %+v", list)
		}
	})

	t.Run("CompletionsNonStreaming", func(t *testing.T) {
		body := `{"model":"demo","prompt":["Q1","Q2"],"max_tokens":64,"temperature":0,"stop":["Question:"],"seed":1234}`
		resp, err := http.Post(ts.URL+"/v1/completions", "application/json", strings.NewReader(body))
		if err != nil {
			t.Fatal(err)
		}
		defer resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status = %d, want 200", resp.StatusCode)
		}
		var out struct {
			Object  string `json:"object"`
			Model   string `json:"model"`
			Choices []struct {
				Index        int    `json:"index"`
				Text         string `json:"text"`
				FinishReason string `json:"finish_reason"`
			} `json:"choices"`
			Usage struct {
				PromptTokens     int `json:"prompt_tokens"`
				CompletionTokens int `json:"completion_tokens"`
				TotalTokens      int `json:"total_tokens"`
			} `json:"usage"`
		}
		if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
			t.Fatal(err)
		}
		if out.Object != "text_completion" || len(out.Choices) != 2 {
			t.Fatalf("unexpected response: %+v", out)
		}
		if out.Choices[0].Text != "42!" || out.Choices[1].Index != 1 || out.Choices[0].FinishReason != "stop" {
			t.Fatalf("unexpected choices: %+v", out.Choices)
		}
		if out.Usage.PromptTokens != 30 || out.Usage.CompletionTokens != 4 || out.Usage.TotalTokens != 34 {
			t.Fatalf("unexpected usage: %+v", out.Usage)
		}
		if !runner.lastGenerate.Raw || runner.lastGenerate.Options.NumPredict == nil || *runner.lastGenerate.Options.NumPredict != 64 {
			t.Fatalf("unexpected generate params: %+v", runner.lastGenerate)
		}
	})

	t.Run("CompletionsStreaming", func(t *testing.T) {
		body := `{"model":"demo","prompt":"Hello","stream":true,"stream_options":{"include_usage":true}}`
		resp, err := http.Post(ts.URL+"/v1/completions", "application/json", strings.NewReader(body))
		if err != nil {
			t.Fatal(err)
		}
		defer resp.Body.Close()
		if ct := resp.Header.Get("Content-Type"); !strings.HasPrefix(ct, "text/event-stream") {
			t.Fatalf("Content-Type = %q, want text/event-stream", ct)
		}
		var text strings.Builder
		var sawDone, sawUsage bool
		scanner := bufio.NewScanner(resp.Body)
		for scanner.Scan() {
			line := scanner.Text()
			if !strings.HasPrefix(line, "data: ") {
				continue
			}
			payload := strings.TrimPrefix(line, "data: ")
			if payload == "[DONE]" {
				sawDone = true
				continue
			}
			var chunk struct {
				Choices []struct {
					Text string `json:"text"`
				} `json:"choices"`
				Usage *struct {
					TotalTokens int `json:"total_tokens"`
				} `json:"usage"`
			}
			if err := json.Unmarshal([]byte(payload), &chunk); err != nil {
				t.Fatalf("unmarshal chunk %q: %v", payload, err)
			}
			for _, c := range chunk.Choices {
				text.WriteString(c.Text)
			}
			if chunk.Usage != nil && chunk.Usage.TotalTokens == 17 {
				sawUsage = true
			}
		}
		if text.String() != "42!" || !sawDone || !sawUsage {
			t.Fatalf("stream mismatch: text=%q sawDone=%v sawUsage=%v", text.String(), sawDone, sawUsage)
		}
	})

	t.Run("ChatCompletionsNonStreaming", func(t *testing.T) {
		payload := map[string]any{
			"model": "demo",
			"messages": []any{
				map[string]any{"role": "system", "content": "Be brief."},
				map[string]any{
					"role": "user",
					"content": []any{
						map[string]any{"type": "text", "text": "Hi"},
					},
				},
			},
			"max_completion_tokens": 128,
		}
		b, _ := json.Marshal(payload)
		resp, err := http.Post(ts.URL+"/v1/chat/completions", "application/json", bytes.NewReader(b))
		if err != nil {
			t.Fatal(err)
		}
		defer resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status = %d, want 200", resp.StatusCode)
		}
		var out struct {
			Object  string `json:"object"`
			Choices []struct {
				Message struct {
					Role      string `json:"role"`
					Content   string `json:"content"`
					Reasoning string `json:"reasoning"`
				} `json:"message"`
				FinishReason string `json:"finish_reason"`
			} `json:"choices"`
		}
		if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
			t.Fatal(err)
		}
		if out.Object != "chat.completion" || len(out.Choices) != 1 {
			t.Fatalf("unexpected chat response: %+v", out)
		}
		msg := out.Choices[0].Message
		if msg.Role != "assistant" || msg.Content != "Hello world" || msg.Reasoning != "thinking..." {
			t.Fatalf("unexpected chat message: %+v", msg)
		}
	})

	t.Run("ChatCompletionsStreaming", func(t *testing.T) {
		body := `{"model":"demo","messages":[{"role":"user","content":"Hi"}],"stream":true}`
		resp, err := http.Post(ts.URL+"/v1/chat/completions", "application/json", strings.NewReader(body))
		if err != nil {
			t.Fatal(err)
		}
		defer resp.Body.Close()
		var content, reasoning strings.Builder
		var sawDone bool
		scanner := bufio.NewScanner(resp.Body)
		for scanner.Scan() {
			line := scanner.Text()
			if !strings.HasPrefix(line, "data: ") {
				continue
			}
			payload := strings.TrimPrefix(line, "data: ")
			if payload == "[DONE]" {
				sawDone = true
				continue
			}
			var chunk struct {
				Choices []struct {
					Delta struct {
						Content   string `json:"content"`
						Reasoning string `json:"reasoning"`
					} `json:"delta"`
				} `json:"choices"`
			}
			if err := json.Unmarshal([]byte(payload), &chunk); err != nil {
				t.Fatal(err)
			}
			for _, c := range chunk.Choices {
				content.WriteString(c.Delta.Content)
				reasoning.WriteString(c.Delta.Reasoning)
			}
		}
		if content.String() != "Hello world" || reasoning.String() != "thinking..." || !sawDone {
			t.Fatalf("unexpected chat stream: content=%q reasoning=%q sawDone=%v", content.String(), reasoning.String(), sawDone)
		}
	})
}
