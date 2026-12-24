// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

// Package server implements the Ollama-compatible HTTP API backed by Ollame's [engine.Engine].
package server

import (
	"encoding/json"
	"fmt"
	"log/slog"
	"net/http"
	"strings"
	"time"

	"github.com/gomlx/ollame/client"
	"github.com/gomlx/ollame/internal/engine"
	"github.com/gomlx/ollame/internal/registry"
)

// Server exposes an Ollama-compatible HTTP API.
type Server struct {
	engine  *engine.Engine
	version string
	mux     *http.ServeMux
}

// New constructs a Server handling all Ollama-compatible endpoints.
func New(eng *engine.Engine, version string) *Server {
	s := &Server{
		engine:  eng,
		version: version,
		mux:     http.NewServeMux(),
	}
	s.registerRoutes()
	return s
}

// Handler returns the http.Handler for this server.
func (s *Server) Handler() http.Handler {
	return s.mux
}

func (s *Server) registerRoutes() {
	// "GET /{$}" matches exact "/" for both GET and HEAD requests in Go 1.22+ ServeMux.
	s.mux.HandleFunc("GET /{$}", s.handleHealth)
	s.mux.HandleFunc("GET /api/version", s.handleVersion)
	s.mux.HandleFunc("GET /api/tags", s.handleTags)
	s.mux.HandleFunc("GET /api/ps", s.handlePS)
	s.mux.HandleFunc("POST /api/show", s.handleShow)
	s.mux.HandleFunc("POST /api/pull", s.handlePull)
	s.mux.HandleFunc("DELETE /api/delete", s.handleDelete)
	s.mux.HandleFunc("POST /api/generate", s.handleGenerate)
	s.mux.HandleFunc("POST /api/chat", s.handleChat)
	s.mux.HandleFunc("POST /api/embed", s.handleEmbed)
	s.mux.HandleFunc("POST /api/embeddings", s.handleEmbed)

	// Ollame-specific KV-cache management endpoints.
	s.mux.HandleFunc("GET /api/ollame/cache", s.handleCacheStats)
	s.mux.HandleFunc("DELETE /api/ollame/cache", s.handleCacheClear)

	// OpenAI-compatible API endpoints (used by lm_eval, OpenAI SDKs, etc.).
	s.mux.HandleFunc("GET /v1/models", s.handleOpenAIModels)
	s.mux.HandleFunc("GET /v1/models/{model...}", s.handleOpenAIModel)
	s.mux.HandleFunc("POST /v1/completions", s.handleOpenAICompletions)
	s.mux.HandleFunc("POST /v1/chat/completions", s.handleOpenAIChatCompletions)
}

func (s *Server) handleHealth(w http.ResponseWriter, r *http.Request) {
	if r.URL.Path != "/" {
		http.NotFound(w, r)
		return
	}
	w.Header().Set("Content-Type", "text/plain; charset=utf-8")
	w.WriteHeader(http.StatusOK)
	if r.Method != http.MethodHead {
		_, _ = w.Write([]byte("Ollame is running"))
	}
}

func (s *Server) handleVersion(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, client.VersionResponse{Version: s.version})
}

func (s *Server) handleTags(w http.ResponseWriter, _ *http.Request) {
	metas, err := s.engine.Registry().List()
	if err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}
	models := make([]client.ModelInfo, 0, len(metas))
	for _, m := range metas {
		models = append(models, metaToModelInfo(m))
	}
	writeJSON(w, http.StatusOK, client.TagsResponse{Models: models})
}

func (s *Server) handlePS(w http.ResponseWriter, _ *http.Request) {
	loaded := s.engine.LoadedModels()
	models := make([]client.RunningModel, 0, len(loaded))
	for _, lm := range loaded {
		models = append(models, client.RunningModel{
			Name:      lm.Meta.Name,
			Model:     lm.Meta.RepoSpec,
			Size:      lm.MemoryBytes,
			Digest:    lm.Meta.Digest,
			Details:   metaToDetails(lm.Meta),
			ExpiresAt: lm.ExpiresAt,
			SizeVRAM:  lm.VRAMBytes,
			Backend:   lm.BackendName,
		})
	}
	writeJSON(w, http.StatusOK, client.PSResponse{Models: models})
}

func (s *Server) handleShow(w http.ResponseWriter, r *http.Request) {
	var req client.ShowRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeError(w, http.StatusBadRequest, "invalid JSON: "+err.Error())
		return
	}
	modelName := req.Model
	if modelName == "" {
		modelName = req.Name
	}
	if modelName == "" {
		writeError(w, http.StatusBadRequest, "model is required")
		return
	}
	info, err := s.engine.Show(r.Context(), modelName)
	if err != nil {
		writeError(w, http.StatusNotFound, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, client.ShowResponse{
		Template:     info.Template,
		System:       info.System,
		Parameters:   info.Parameters,
		Details:      metaToDetails(info.Meta),
		ModelInfo:    info.ModelInfo,
		Capabilities: info.Capabilities,
	})
}

func (s *Server) handlePull(w http.ResponseWriter, r *http.Request) {
	var req client.PullRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeError(w, http.StatusBadRequest, "invalid JSON: "+err.Error())
		return
	}
	modelName := req.Model
	if modelName == "" {
		modelName = req.Name
	}
	if modelName == "" {
		writeError(w, http.StatusBadRequest, "model is required")
		return
	}
	stream := req.Stream == nil || *req.Stream

	if !stream {
		_, err := s.engine.Registry().Pull(r.Context(), modelName, nil)
		if err != nil {
			writeError(w, http.StatusInternalServerError, err.Error())
			return
		}
		writeJSON(w, http.StatusOK, client.PullProgress{Status: "success"})
		return
	}

	flusher, _ := w.(http.Flusher)
	w.Header().Set("Content-Type", "application/x-ndjson")
	w.WriteHeader(http.StatusOK)

	enc := json.NewEncoder(w)
	_, err := s.engine.Registry().Pull(r.Context(), modelName, func(status string, completed, total int64) {
		_ = enc.Encode(client.PullProgress{
			Status:    status,
			Completed: completed,
			Total:     total,
		})
		if flusher != nil {
			flusher.Flush()
		}
	})
	if err != nil {
		_ = enc.Encode(map[string]string{"error": err.Error()})
		if flusher != nil {
			flusher.Flush()
		}
	}
}

func (s *Server) handleDelete(w http.ResponseWriter, r *http.Request) {
	var req client.DeleteRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeError(w, http.StatusBadRequest, "invalid JSON: "+err.Error())
		return
	}
	modelName := req.Model
	if modelName == "" {
		modelName = req.Name
	}
	if modelName == "" {
		writeError(w, http.StatusBadRequest, "model is required")
		return
	}
	s.engine.Unload(modelName)
	if err := s.engine.Registry().Delete(modelName); err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}
	w.WriteHeader(http.StatusOK)
}

func (s *Server) handleGenerate(w http.ResponseWriter, r *http.Request) {
	var req client.GenerateRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeError(w, http.StatusBadRequest, "invalid JSON: "+err.Error())
		return
	}
	if req.Model == "" {
		writeError(w, http.StatusBadRequest, "model is required")
		return
	}

	stream := req.Stream == nil || *req.Stream
	var keepAlive *time.Duration
	if req.KeepAlive != nil {
		d := req.KeepAlive.Duration
		keepAlive = &d
	}
	params := engine.GenerateParams{
		Prompt:  req.Prompt,
		Suffix:  req.Suffix,
		System:  req.System,
		Raw:     req.Raw,
		Think:   req.Think,
		Options: toRuntimeOptions(req.Options),
	}

	if !stream {
		var respBuf, thinkBuf strings.Builder
		stats, meta, err := s.engine.Generate(r.Context(), req.Model, keepAlive, params, func(ch engine.StreamChunk) bool {
			respBuf.WriteString(ch.Content)
			thinkBuf.WriteString(ch.Thinking)
			return true
		})
		if err != nil {
			slog.Error("generate failed", "model", req.Model, "error", err)
			writeError(w, http.StatusInternalServerError, err.Error())
			return
		}
		writeJSON(w, http.StatusOK, buildFinalGenerateResponse(meta.Name, respBuf.String(), thinkBuf.String(), stats))
		return
	}

	flusher, _ := w.(http.Flusher)
	w.Header().Set("Content-Type", "application/x-ndjson")
	w.WriteHeader(http.StatusOK)
	enc := json.NewEncoder(w)

	stats, meta, err := s.engine.Generate(r.Context(), req.Model, keepAlive, params, func(ch engine.StreamChunk) bool {
		if ch.Content == "" && ch.Thinking == "" {
			return true
		}
		err := enc.Encode(client.GenerateResponse{
			Model:     req.Model,
			CreatedAt: time.Now().UTC(),
			Response:  ch.Content,
			Thinking:  ch.Thinking,
			Done:      false,
		})
		if err != nil {
			return false
		}
		if flusher != nil {
			flusher.Flush()
		}
		return true
	})
	if err != nil {
		slog.Error("generate failed", "model", req.Model, "error", err)
		_ = enc.Encode(map[string]string{"error": err.Error()})
		if flusher != nil {
			flusher.Flush()
		}
		return
	}

	modelLabel := req.Model
	if meta.Name != "" {
		modelLabel = meta.Name
	}
	_ = enc.Encode(buildFinalGenerateResponse(modelLabel, "", "", stats))
	if flusher != nil {
		flusher.Flush()
	}
}

func (s *Server) handleChat(w http.ResponseWriter, r *http.Request) {
	var req client.ChatRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeError(w, http.StatusBadRequest, "invalid JSON: "+err.Error())
		return
	}
	if req.Model == "" {
		writeError(w, http.StatusBadRequest, "model is required")
		return
	}

	stream := req.Stream == nil || *req.Stream
	var keepAlive *time.Duration
	if req.KeepAlive != nil {
		d := req.KeepAlive.Duration
		keepAlive = &d
	}

	msgs := make([]engine.ChatMessage, len(req.Messages))
	for i, m := range req.Messages {
		msgs[i] = engine.ChatMessage{Role: m.Role, Content: m.Content, Thinking: m.Thinking}
	}
	params := engine.ChatParams{
		Messages: msgs,
		Think:    req.Think,
		Options:  toRuntimeOptions(req.Options),
	}

	if !stream {
		var contentBuf, thinkBuf strings.Builder
		stats, meta, err := s.engine.Chat(r.Context(), req.Model, keepAlive, params, func(ch engine.StreamChunk) bool {
			contentBuf.WriteString(ch.Content)
			thinkBuf.WriteString(ch.Thinking)
			return true
		})
		if err != nil {
			slog.Error("chat failed", "model", req.Model, "error", err)
			writeError(w, http.StatusInternalServerError, err.Error())
			return
		}
		writeJSON(w, http.StatusOK, buildFinalChatResponse(meta.Name, contentBuf.String(), thinkBuf.String(), stats))
		return
	}

	flusher, _ := w.(http.Flusher)
	w.Header().Set("Content-Type", "application/x-ndjson")
	w.WriteHeader(http.StatusOK)
	enc := json.NewEncoder(w)

	stats, meta, err := s.engine.Chat(r.Context(), req.Model, keepAlive, params, func(ch engine.StreamChunk) bool {
		if ch.Content == "" && ch.Thinking == "" {
			return true
		}
		err := enc.Encode(client.ChatResponse{
			Model:     req.Model,
			CreatedAt: time.Now().UTC(),
			Message: client.Message{
				Role:     "assistant",
				Content:  ch.Content,
				Thinking: ch.Thinking,
			},
			Done: false,
		})
		if err != nil {
			return false
		}
		if flusher != nil {
			flusher.Flush()
		}
		return true
	})
	if err != nil {
		slog.Error("chat failed", "model", req.Model, "error", err)
		_ = enc.Encode(map[string]string{"error": err.Error()})
		if flusher != nil {
			flusher.Flush()
		}
		return
	}

	modelLabel := req.Model
	if meta.Name != "" {
		modelLabel = meta.Name
	}
	_ = enc.Encode(buildFinalChatResponse(modelLabel, "", "", stats))
	if flusher != nil {
		flusher.Flush()
	}
}

func (s *Server) handleEmbed(w http.ResponseWriter, r *http.Request) {
	var raw struct {
		Model     string            `json:"model"`
		Input     json.RawMessage   `json:"input"`
		Prompt    string            `json:"prompt"` // Legacy /api/embeddings field
		KeepAlive *client.KeepAlive `json:"keep_alive,omitempty"`
	}
	if err := json.NewDecoder(r.Body).Decode(&raw); err != nil {
		writeError(w, http.StatusBadRequest, "invalid JSON: "+err.Error())
		return
	}
	if raw.Model == "" {
		writeError(w, http.StatusBadRequest, "model is required")
		return
	}

	var inputs []string
	if len(raw.Input) > 0 {
		var single string
		if json.Unmarshal(raw.Input, &single) == nil {
			inputs = []string{single}
		} else if err := json.Unmarshal(raw.Input, &inputs); err != nil {
			writeError(w, http.StatusBadRequest, "input must be a string or array of strings")
			return
		}
	} else if raw.Prompt != "" {
		inputs = []string{raw.Prompt}
	}
	if len(inputs) == 0 {
		writeError(w, http.StatusBadRequest, "input is required")
		return
	}

	var keepAlive *time.Duration
	if raw.KeepAlive != nil {
		d := raw.KeepAlive.Duration
		keepAlive = &d
	}

	start := time.Now()
	vecs, loadDur, meta, err := s.engine.Embed(r.Context(), raw.Model, keepAlive, inputs)
	if err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, client.EmbedResponse{
		Model:         meta.Name,
		Embeddings:    vecs,
		TotalDuration: time.Since(start),
		LoadDuration:  loadDur,
	})
}

func (s *Server) handleCacheStats(w http.ResponseWriter, _ *http.Request) {
	raw := s.engine.CacheStats()
	models := make(map[string]client.CacheStatsEntry, len(raw))
	for name, st := range raw {
		models[name] = client.CacheStatsEntry{
			Dir:            st.Dir,
			BlockSize:      st.BlockSize,
			VRAMEntries:    st.VRAMEntries,
			VRAMBytes:      st.VRAMBytes,
			MaxVRAMBytes:   st.MaxVRAMBytes,
			MemoryEntries:  st.MemoryEntries,
			MemoryBytes:    st.MemoryBytes,
			MaxMemoryBytes: st.MaxMemoryBytes,
			DiskEntries:    st.DiskEntries,
			DiskBytes:      st.DiskBytes,
			MaxDiskBytes:   st.MaxDiskBytes,
			VRAMHits:       st.VRAMHits,
			MemoryHits:     st.MemoryHits,
			DiskHits:       st.DiskHits,
			Misses:         st.Misses,
		}
	}
	writeJSON(w, http.StatusOK, client.CacheStatsResponse{Models: models})
}

func (s *Server) handleCacheClear(w http.ResponseWriter, r *http.Request) {
	modelName := r.URL.Query().Get("model")
	if err := s.engine.ClearCache(modelName); err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, map[string]string{"status": "cleared"})
}

func toRuntimeOptions(opts *client.Options) engine.RuntimeOptions {
	if opts == nil {
		return engine.RuntimeOptions{}
	}
	return engine.RuntimeOptions{
		NumPredict:      opts.NumPredict,
		NumCtx:          opts.NumCtx,
		Temperature:     opts.Temperature,
		TopK:            opts.TopK,
		TopP:            opts.TopP,
		MinP:            opts.MinP,
		RepeatPenalty:   opts.RepeatPenalty,
		RepeatLastN:     opts.RepeatLastN,
		Seed:            opts.Seed,
		Stop:            opts.Stop,
		DraftNumPredict: opts.DraftNumPredict,
	}
}

func buildFinalGenerateResponse(model, resp, thinking string, st *engine.GenerationStats) client.GenerateResponse {
	return client.GenerateResponse{
		Model:              model,
		CreatedAt:          time.Now().UTC(),
		Response:           resp,
		Thinking:           thinking,
		Done:               true,
		DoneReason:         st.DoneReason,
		TotalDuration:      st.TotalDuration,
		LoadDuration:       st.LoadDuration,
		PromptEvalCount:    st.PromptEvalCount,
		PromptEvalDuration: st.PromptEvalDuration,
		EvalCount:          st.EvalCount,
		EvalDuration:       st.EvalDuration,
		CachedPromptTokens: st.CachedPromptTokens,
		KVCacheHitTier:     string(st.KVCacheHitTier),
	}
}

func buildFinalChatResponse(model, content, thinking string, st *engine.GenerationStats) client.ChatResponse {
	return client.ChatResponse{
		Model:     model,
		CreatedAt: time.Now().UTC(),
		Message: client.Message{
			Role:     "assistant",
			Content:  content,
			Thinking: thinking,
		},
		Done:               true,
		DoneReason:         st.DoneReason,
		TotalDuration:      st.TotalDuration,
		LoadDuration:       st.LoadDuration,
		PromptEvalCount:    st.PromptEvalCount,
		PromptEvalDuration: st.PromptEvalDuration,
		EvalCount:          st.EvalCount,
		EvalDuration:       st.EvalDuration,
		CachedPromptTokens: st.CachedPromptTokens,
		KVCacheHitTier:     string(st.KVCacheHitTier),
	}
}

func metaToDetails(m registry.ModelMeta) client.ModelDetails {
	var families []string
	if m.Family != "" {
		families = []string{m.Family}
	}
	return client.ModelDetails{
		Format:            m.Format,
		Family:            m.Family,
		Families:          families,
		ParameterSize:     m.ParameterSize,
		QuantizationLevel: m.QuantizationLevel,
	}
}

func metaToModelInfo(m registry.ModelMeta) client.ModelInfo {
	return client.ModelInfo{
		Name:       m.Name,
		Model:      m.RepoSpec,
		ModifiedAt: m.ModifiedAt,
		Size:       m.Size,
		Digest:     m.Digest,
		Details:    metaToDetails(m),
	}
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

func writeError(w http.ResponseWriter, status int, msg string) {
	writeJSON(w, status, map[string]string{"error": msg})
}

// ListenAndServeAddr normalizes Ollama-style host strings ("0.0.0.0", ":11434",
// "http://127.0.0.1:11434") into a net.Listen host:port address.
func ListenAndServeAddr(host string) string {
	host = strings.TrimSpace(host)
	host = strings.TrimPrefix(host, "http://")
	host = strings.TrimPrefix(host, "https://")
	host = strings.TrimRight(host, "/")
	if host == "" {
		return "127.0.0.1:11434"
	}
	if !strings.Contains(host, ":") {
		return fmt.Sprintf("%s:11434", host)
	}
	return host
}
