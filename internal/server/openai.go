// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package server

import (
	"encoding/json"
	"fmt"
	"log/slog"
	"net/http"
	"strings"
	"sync/atomic"
	"time"

	"github.com/gomlx/ollame/internal/engine"
)

var openAIReqSeq atomic.Uint64

func nextOpenAIID(prefix string) string {
	n := openAIReqSeq.Add(1)
	return fmt.Sprintf("%s-%d-%d", prefix, time.Now().Unix(), n)
}

type openAIErrorBody struct {
	Error openAIErrorDetail `json:"error"`
}

type openAIErrorDetail struct {
	Message string  `json:"message"`
	Type    string  `json:"type"`
	Code    *string `json:"code"`
}

func writeOpenAIError(w http.ResponseWriter, status int, errType, msg string) {
	writeJSON(w, status, openAIErrorBody{
		Error: openAIErrorDetail{
			Message: msg,
			Type:    errType,
		},
	})
}

type openAIModel struct {
	ID      string `json:"id"`
	Object  string `json:"object"`
	Created int64  `json:"created"`
	OwnedBy string `json:"owned_by"`
}

type openAIModelList struct {
	Object string        `json:"object"`
	Data   []openAIModel `json:"data"`
}

type openAIUsage struct {
	PromptTokens     int `json:"prompt_tokens"`
	CompletionTokens int `json:"completion_tokens"`
	TotalTokens      int `json:"total_tokens"`
}

type openAIStreamOptions struct {
	IncludeUsage bool `json:"include_usage"`
}

func (s *Server) handleOpenAIModels(w http.ResponseWriter, _ *http.Request) {
	metas, err := s.engine.Registry().List()
	if err != nil {
		writeOpenAIError(w, http.StatusInternalServerError, "server_error", err.Error())
		return
	}
	data := make([]openAIModel, 0, len(metas))
	for _, m := range metas {
		created := m.ModifiedAt.Unix()
		if created < 0 {
			created = 0
		}
		data = append(data, openAIModel{
			ID:      m.Name,
			Object:  "model",
			Created: created,
			OwnedBy: "ollame",
		})
	}
	writeJSON(w, http.StatusOK, openAIModelList{
		Object: "list",
		Data:   data,
	})
}

func (s *Server) handleOpenAIModel(w http.ResponseWriter, r *http.Request) {
	name := r.PathValue("model")
	if name == "" {
		writeOpenAIError(w, http.StatusBadRequest, "invalid_request_error", "model is required")
		return
	}
	info, err := s.engine.Show(r.Context(), name)
	if err != nil {
		writeOpenAIError(w, http.StatusNotFound, "invalid_request_error", err.Error())
		return
	}
	created := info.Meta.ModifiedAt.Unix()
	if created < 0 {
		created = 0
	}
	writeJSON(w, http.StatusOK, openAIModel{
		ID:      info.Meta.Name,
		Object:  "model",
		Created: created,
		OwnedBy: "ollame",
	})
}

// --- POST /v1/completions ---

type openAICompletionRequest struct {
	Model         string               `json:"model"`
	Prompt        json.RawMessage      `json:"prompt"`
	Suffix        string               `json:"suffix,omitempty"`
	MaxTokens     *int                 `json:"max_tokens,omitempty"`
	Temperature   *float64             `json:"temperature,omitempty"`
	TopP          *float64             `json:"top_p,omitempty"`
	Stop          json.RawMessage      `json:"stop,omitempty"`
	Seed          *int                 `json:"seed,omitempty"`
	Stream        bool                 `json:"stream,omitempty"`
	StreamOptions *openAIStreamOptions `json:"stream_options,omitempty"`
}

type openAICompletionChoice struct {
	Index        int     `json:"index"`
	Text         string  `json:"text"`
	Logprobs     any     `json:"logprobs"`
	FinishReason *string `json:"finish_reason"`
}

type openAICompletionResponse struct {
	ID      string                   `json:"id"`
	Object  string                   `json:"object"`
	Created int64                    `json:"created"`
	Model   string                   `json:"model"`
	Choices []openAICompletionChoice `json:"choices"`
	Usage   *openAIUsage             `json:"usage,omitempty"`
}

func (s *Server) handleOpenAICompletions(w http.ResponseWriter, r *http.Request) {
	var req openAICompletionRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeOpenAIError(w, http.StatusBadRequest, "invalid_request_error", "invalid JSON: "+err.Error())
		return
	}
	if req.Model == "" {
		writeOpenAIError(w, http.StatusBadRequest, "invalid_request_error", "model is required")
		return
	}
	prompts, err := decodeStringOrSlice(req.Prompt)
	if err != nil {
		writeOpenAIError(w, http.StatusBadRequest, "invalid_request_error", "invalid prompt: "+err.Error())
		return
	}
	if len(prompts) == 0 {
		prompts = []string{""}
	}
	stops, err := decodeStringOrSlice(req.Stop)
	if err != nil {
		writeOpenAIError(w, http.StatusBadRequest, "invalid_request_error", "invalid stop: "+err.Error())
		return
	}

	opts := engine.RuntimeOptions{
		NumPredict:  req.MaxTokens,
		Temperature: req.Temperature,
		TopP:        req.TopP,
		Seed:        req.Seed,
		Stop:        stops,
	}

	id := nextOpenAIID("cmpl")
	created := time.Now().Unix()

	if !req.Stream {
		choices := make([]openAICompletionChoice, 0, len(prompts))
		var totalPrompt, totalCompletion int
		modelLabel := req.Model

		for idx, prompt := range prompts {
			var buf strings.Builder
			params := engine.GenerateParams{
				Prompt:  prompt,
				Suffix:  req.Suffix,
				Raw:     true,
				Options: opts,
			}
			stats, meta, err := s.engine.Generate(r.Context(), req.Model, nil, params, func(ch engine.StreamChunk) bool {
				buf.WriteString(ch.Content)
				return true
			})
			if err != nil {
				slog.Error("openai completion failed", "model", req.Model, "error", err)
				writeOpenAIError(w, http.StatusInternalServerError, "server_error", err.Error())
				return
			}
			if meta.Name != "" {
				modelLabel = meta.Name
			}
			fr := openAIFinishReason(stats.DoneReason)
			choices = append(choices, openAICompletionChoice{
				Index:        idx,
				Text:         buf.String(),
				Logprobs:     nil,
				FinishReason: &fr,
			})
			totalPrompt += stats.PromptEvalCount + stats.CachedPromptTokens
			totalCompletion += stats.EvalCount
		}

		writeJSON(w, http.StatusOK, openAICompletionResponse{
			ID:      id,
			Object:  "text_completion",
			Created: created,
			Model:   modelLabel,
			Choices: choices,
			Usage: &openAIUsage{
				PromptTokens:     totalPrompt,
				CompletionTokens: totalCompletion,
				TotalTokens:      totalPrompt + totalCompletion,
			},
		})
		return
	}

	// Streaming SSE mode.
	flusher, _ := w.(http.Flusher)
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	w.WriteHeader(http.StatusOK)

	var totalPrompt, totalCompletion int
	modelLabel := req.Model
	includeUsage := req.StreamOptions != nil && req.StreamOptions.IncludeUsage

	for idx, prompt := range prompts {
		params := engine.GenerateParams{
			Prompt:  prompt,
			Suffix:  req.Suffix,
			Raw:     true,
			Options: opts,
		}
		stats, meta, err := s.engine.Generate(r.Context(), req.Model, nil, params, func(ch engine.StreamChunk) bool {
			if ch.Content == "" {
				return true
			}
			return writeSSEJSON(w, flusher, openAICompletionResponse{
				ID:      id,
				Object:  "text_completion",
				Created: created,
				Model:   req.Model,
				Choices: []openAICompletionChoice{
					{Index: idx, Text: ch.Content},
				},
			})
		})
		if err != nil {
			slog.Error("openai completion stream failed", "model", req.Model, "error", err)
			_ = writeSSEJSON(w, flusher, openAIErrorBody{
				Error: openAIErrorDetail{Message: err.Error(), Type: "server_error"},
			})
			break
		}
		if meta.Name != "" {
			modelLabel = meta.Name
		}
		fr := openAIFinishReason(stats.DoneReason)
		_ = writeSSEJSON(w, flusher, openAICompletionResponse{
			ID:      id,
			Object:  "text_completion",
			Created: created,
			Model:   modelLabel,
			Choices: []openAICompletionChoice{
				{Index: idx, Text: "", FinishReason: &fr},
			},
		})
		totalPrompt += stats.PromptEvalCount + stats.CachedPromptTokens
		totalCompletion += stats.EvalCount
	}

	if includeUsage {
		_ = writeSSEJSON(w, flusher, openAICompletionResponse{
			ID:      id,
			Object:  "text_completion",
			Created: created,
			Model:   modelLabel,
			Choices: []openAICompletionChoice{},
			Usage: &openAIUsage{
				PromptTokens:     totalPrompt,
				CompletionTokens: totalCompletion,
				TotalTokens:      totalPrompt + totalCompletion,
			},
		})
	}
	_, _ = w.Write([]byte("data: [DONE]\n\n"))
	if flusher != nil {
		flusher.Flush()
	}
}

// --- POST /v1/chat/completions ---

type openAIChatMessageInput struct {
	Role    string          `json:"role"`
	Content json.RawMessage `json:"content"`
}

type openAIChatCompletionRequest struct {
	Model               string                   `json:"model"`
	Messages            []openAIChatMessageInput `json:"messages"`
	MaxTokens           *int                     `json:"max_tokens,omitempty"`
	MaxCompletionTokens *int                     `json:"max_completion_tokens,omitempty"`
	Temperature         *float64                 `json:"temperature,omitempty"`
	TopP                *float64                 `json:"top_p,omitempty"`
	Stop                json.RawMessage          `json:"stop,omitempty"`
	Seed                *int                     `json:"seed,omitempty"`
	Stream              bool                     `json:"stream,omitempty"`
	StreamOptions       *openAIStreamOptions     `json:"stream_options,omitempty"`
}

type openAIChatMessage struct {
	Role      string `json:"role,omitempty"`
	Content   string `json:"content"`
	Reasoning string `json:"reasoning,omitempty"`
}

type openAIChatDelta struct {
	Role      string `json:"role,omitempty"`
	Content   string `json:"content,omitempty"`
	Reasoning string `json:"reasoning,omitempty"`
}

type openAIChatChoice struct {
	Index        int                `json:"index"`
	Message      *openAIChatMessage `json:"message,omitempty"`
	Delta        *openAIChatDelta   `json:"delta,omitempty"`
	FinishReason *string            `json:"finish_reason"`
}

type openAIChatCompletionResponse struct {
	ID      string             `json:"id"`
	Object  string             `json:"object"`
	Created int64              `json:"created"`
	Model   string             `json:"model"`
	Choices []openAIChatChoice `json:"choices"`
	Usage   *openAIUsage       `json:"usage,omitempty"`
}

func (s *Server) handleOpenAIChatCompletions(w http.ResponseWriter, r *http.Request) {
	var req openAIChatCompletionRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeOpenAIError(w, http.StatusBadRequest, "invalid_request_error", "invalid JSON: "+err.Error())
		return
	}
	if req.Model == "" {
		writeOpenAIError(w, http.StatusBadRequest, "invalid_request_error", "model is required")
		return
	}
	stops, err := decodeStringOrSlice(req.Stop)
	if err != nil {
		writeOpenAIError(w, http.StatusBadRequest, "invalid_request_error", "invalid stop: "+err.Error())
		return
	}

	msgs := make([]engine.ChatMessage, 0, len(req.Messages))
	for _, m := range req.Messages {
		text, err := decodeChatContent(m.Content)
		if err != nil {
			writeOpenAIError(w, http.StatusBadRequest, "invalid_request_error", "invalid message content: "+err.Error())
			return
		}
		msgs = append(msgs, engine.ChatMessage{
			Role:    m.Role,
			Content: text,
		})
	}

	maxToks := req.MaxTokens
	if req.MaxCompletionTokens != nil {
		maxToks = req.MaxCompletionTokens
	}
	params := engine.ChatParams{
		Messages: msgs,
		Options: engine.RuntimeOptions{
			NumPredict:  maxToks,
			Temperature: req.Temperature,
			TopP:        req.TopP,
			Seed:        req.Seed,
			Stop:        stops,
		},
	}

	id := nextOpenAIID("chatcmpl")
	created := time.Now().Unix()

	if !req.Stream {
		var contentBuf, thinkBuf strings.Builder
		stats, meta, err := s.engine.Chat(r.Context(), req.Model, nil, params, func(ch engine.StreamChunk) bool {
			contentBuf.WriteString(ch.Content)
			thinkBuf.WriteString(ch.Thinking)
			return true
		})
		if err != nil {
			slog.Error("openai chat completion failed", "model", req.Model, "error", err)
			writeOpenAIError(w, http.StatusInternalServerError, "server_error", err.Error())
			return
		}
		modelLabel := req.Model
		if meta.Name != "" {
			modelLabel = meta.Name
		}
		fr := openAIFinishReason(stats.DoneReason)
		promptToks := stats.PromptEvalCount + stats.CachedPromptTokens
		writeJSON(w, http.StatusOK, openAIChatCompletionResponse{
			ID:      id,
			Object:  "chat.completion",
			Created: created,
			Model:   modelLabel,
			Choices: []openAIChatChoice{
				{
					Index: 0,
					Message: &openAIChatMessage{
						Role:      "assistant",
						Content:   contentBuf.String(),
						Reasoning: thinkBuf.String(),
					},
					FinishReason: &fr,
				},
			},
			Usage: &openAIUsage{
				PromptTokens:     promptToks,
				CompletionTokens: stats.EvalCount,
				TotalTokens:      promptToks + stats.EvalCount,
			},
		})
		return
	}

	// Streaming SSE mode.
	flusher, _ := w.(http.Flusher)
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	w.WriteHeader(http.StatusOK)

	sentRole := false
	stats, meta, err := s.engine.Chat(r.Context(), req.Model, nil, params, func(ch engine.StreamChunk) bool {
		if ch.Content == "" && ch.Thinking == "" {
			return true
		}
		delta := &openAIChatDelta{
			Content:   ch.Content,
			Reasoning: ch.Thinking,
		}
		if !sentRole {
			delta.Role = "assistant"
			sentRole = true
		}
		return writeSSEJSON(w, flusher, openAIChatCompletionResponse{
			ID:      id,
			Object:  "chat.completion.chunk",
			Created: created,
			Model:   req.Model,
			Choices: []openAIChatChoice{
				{Index: 0, Delta: delta},
			},
		})
	})
	if err != nil {
		slog.Error("openai chat stream failed", "model", req.Model, "error", err)
		_ = writeSSEJSON(w, flusher, openAIErrorBody{
			Error: openAIErrorDetail{Message: err.Error(), Type: "server_error"},
		})
		_, _ = w.Write([]byte("data: [DONE]\n\n"))
		if flusher != nil {
			flusher.Flush()
		}
		return
	}

	modelLabel := req.Model
	if meta.Name != "" {
		modelLabel = meta.Name
	}
	fr := openAIFinishReason(stats.DoneReason)
	_ = writeSSEJSON(w, flusher, openAIChatCompletionResponse{
		ID:      id,
		Object:  "chat.completion.chunk",
		Created: created,
		Model:   modelLabel,
		Choices: []openAIChatChoice{
			{Index: 0, Delta: &openAIChatDelta{}, FinishReason: &fr},
		},
	})
	if req.StreamOptions != nil && req.StreamOptions.IncludeUsage {
		promptToks := stats.PromptEvalCount + stats.CachedPromptTokens
		_ = writeSSEJSON(w, flusher, openAIChatCompletionResponse{
			ID:      id,
			Object:  "chat.completion.chunk",
			Created: created,
			Model:   modelLabel,
			Choices: []openAIChatChoice{},
			Usage: &openAIUsage{
				PromptTokens:     promptToks,
				CompletionTokens: stats.EvalCount,
				TotalTokens:      promptToks + stats.EvalCount,
			},
		})
	}
	_, _ = w.Write([]byte("data: [DONE]\n\n"))
	if flusher != nil {
		flusher.Flush()
	}
}

func openAIFinishReason(doneReason string) string {
	if doneReason == "length" {
		return "length"
	}
	return "stop"
}

func writeSSEJSON(w http.ResponseWriter, flusher http.Flusher, v any) bool {
	b, err := json.Marshal(v)
	if err != nil {
		return false
	}
	if _, err := w.Write([]byte("data: ")); err != nil {
		return false
	}
	if _, err := w.Write(b); err != nil {
		return false
	}
	if _, err := w.Write([]byte("\n\n")); err != nil {
		return false
	}
	if flusher != nil {
		flusher.Flush()
	}
	return true
}

func decodeStringOrSlice(raw json.RawMessage) ([]string, error) {
	trimmed := strings.TrimSpace(string(raw))
	if trimmed == "" || trimmed == "null" {
		return nil, nil
	}
	var single string
	if err := json.Unmarshal(raw, &single); err == nil {
		return []string{single}, nil
	}
	var list []string
	if err := json.Unmarshal(raw, &list); err == nil {
		return list, nil
	}
	return nil, fmt.Errorf("expected string or array of strings")
}

func decodeChatContent(raw json.RawMessage) (string, error) {
	trimmed := strings.TrimSpace(string(raw))
	if trimmed == "" || trimmed == "null" {
		return "", nil
	}
	var single string
	if err := json.Unmarshal(raw, &single); err == nil {
		return single, nil
	}
	var parts []struct {
		Type string `json:"type"`
		Text string `json:"text"`
	}
	if err := json.Unmarshal(raw, &parts); err == nil {
		var sb strings.Builder
		for _, p := range parts {
			if p.Text != "" {
				sb.WriteString(p.Text)
			}
		}
		return sb.String(), nil
	}
	return "", fmt.Errorf("expected string or content-part array")
}
