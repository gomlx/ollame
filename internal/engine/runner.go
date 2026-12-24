// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

// Package engine manages model loading, backend selection, keep-alive lifecycle,
// prefix KV-cache integration, and extensible execution runners for Ollame.
package engine

import (
	"context"
	"time"

	"github.com/gomlx/ollame/internal/kvstore"
	"github.com/gomlx/ollame/internal/registry"
)

// ModelKind classifies the modality of a loaded [ModelRunner], leaving room for future
// multimodal (vision/audio) and specialized model families alongside text LLMs.
type ModelKind string

const (
	KindLLM       ModelKind = "llm"
	KindEmbedding ModelKind = "embedding"
	KindVision    ModelKind = "vision"
	KindAudio     ModelKind = "audio"
)

// RuntimeOptions captures per-request sampling and context overrides (matching Ollama's options object).
type RuntimeOptions struct {
	NumPredict      *int
	NumCtx          *int
	Temperature     *float64
	TopK            *int
	TopP            *float64
	MinP            *float64
	RepeatPenalty   *float64
	RepeatLastN     *int
	Seed            *int
	Stop            []string
	DraftNumPredict *int
}

// GenerateParams configures a single /api/generate invocation.
type GenerateParams struct {
	Prompt  string
	Suffix  string
	System  string
	Raw     bool
	Think   *bool
	Options RuntimeOptions
}

// ChatParams configures a single /api/chat invocation.
type ChatParams struct {
	Messages []ChatMessage
	Think    *bool
	Options  RuntimeOptions
}

// StreamChunk represents one incremental piece of generated text/thinking.
type StreamChunk struct {
	Content  string
	Thinking string
}

// GenerationStats reports server-side timing and token counts (mapping directly to Ollama's JSON fields).
type GenerationStats struct {
	LoadDuration       time.Duration
	PromptEvalCount    int
	CachedPromptTokens int
	PromptEvalDuration time.Duration
	EvalCount          int
	EvalDuration       time.Duration
	TotalDuration      time.Duration
	DoneReason         string // "stop", "length", or "cancelled"
	KVCacheHitTier     kvstore.HitTier
	DraftAccepted      int
	DraftProposed      int
}

// ShowInfo returns human- and API-readable metadata for POST /api/show.
type ShowInfo struct {
	Meta         registry.ModelMeta
	Template     string
	System       string
	Parameters   string
	Capabilities []string
	ModelInfo    map[string]any
}

// ModelRunner is the core extensible abstraction for any loaded model in Ollame.
// Concrete runners implement one or more capability interfaces ([TextGenerator], [Embedder], etc.).
type ModelRunner interface {
	Kind() ModelKind
	Meta() registry.ModelMeta
	BackendName() string
	MemoryBytes() int64
	ShowInfo() ShowInfo
	Close()
}

// TextGenerator is implemented by autoregressive language models (and future VLMs).
type TextGenerator interface {
	ModelRunner
	Generate(ctx context.Context, params GenerateParams, onChunk func(StreamChunk) bool) (*GenerationStats, error)
	Chat(ctx context.Context, params ChatParams, onChunk func(StreamChunk) bool) (*GenerationStats, error)
	KVCacheStats() *kvstore.Stats
	ClearKVCache() error
}

// Embedder is implemented by models capable of producing dense text embeddings (/api/embed).
type Embedder interface {
	ModelRunner
	Embed(ctx context.Context, inputs []string) ([][]float32, error)
}
