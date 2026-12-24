// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package client_test

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/gomlx/ollame/client"
)

func TestKeepAliveJSON(t *testing.T) {
	var ka client.KeepAlive
	if err := json.Unmarshal([]byte(`"5m"`), &ka); err != nil || ka.Duration != 5*time.Minute {
		t.Fatalf("unmarshal 5m: got %v, err=%v", ka, err)
	}
	if err := json.Unmarshal([]byte(`300`), &ka); err != nil || ka.Duration != 300*time.Second {
		t.Fatalf("unmarshal 300: got %v, err=%v", ka, err)
	}
	if err := json.Unmarshal([]byte(`-1`), &ka); err != nil || ka.Duration != -1 {
		t.Fatalf("unmarshal -1: got %v, err=%v", ka, err)
	}
}

func TestClientStreaming(t *testing.T) {
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/generate":
			w.Header().Set("Content-Type", "application/x-ndjson")
			enc := json.NewEncoder(w)
			_ = enc.Encode(client.GenerateResponse{Model: "m", Thinking: "hmm", Done: false})
			_ = enc.Encode(client.GenerateResponse{Model: "m", Response: "Hello ", Done: false})
			_ = enc.Encode(client.GenerateResponse{Model: "m", Response: "world!", Done: false})
			_ = enc.Encode(client.GenerateResponse{
				Model:           "m",
				Done:            true,
				DoneReason:      "stop",
				PromptEvalCount: 10,
				EvalCount:       2,
			})
		case "/api/chat":
			w.Header().Set("Content-Type", "application/x-ndjson")
			enc := json.NewEncoder(w)
			_ = enc.Encode(client.ChatResponse{
				Model:   "m",
				Message: client.Message{Role: "assistant", Content: "Hi there"},
				Done:    false,
			})
			_ = enc.Encode(client.ChatResponse{
				Model:      "m",
				Message:    client.Message{Role: "assistant"},
				Done:       true,
				DoneReason: "stop",
				EvalCount:  2,
			})
		default:
			http.NotFound(w, r)
		}
	}))
	defer ts.Close()

	c := client.New(ts.URL)

	genResp, err := c.GenerateStream(t.Context(), &client.GenerateRequest{Model: "m", Prompt: "hi"}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if genResp.Response != "Hello world!" || genResp.Thinking != "hmm" || genResp.EvalCount != 2 {
		t.Fatalf("unexpected generate stream result: %+v", genResp)
	}

	chatResp, err := c.ChatStream(t.Context(), &client.ChatRequest{
		Model:    "m",
		Messages: []client.Message{{Role: "user", Content: "hi"}},
	}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if chatResp.Message.Content != "Hi there" || !chatResp.Done {
		t.Fatalf("unexpected chat stream result: %+v", chatResp)
	}
}
