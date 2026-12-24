// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

// Package client provides a zero-dependency Go HTTP client for the Ollame (and Ollama) REST API.
package client

import (
	"encoding/json"
	"fmt"
	"strconv"
	"time"
)

// KeepAlive represents an Ollama keep_alive duration, which may be serialized in JSON as
// either a duration string (e.g. "5m", "0", "-1") or a number of seconds (e.g. 300, 0, -1).
type KeepAlive struct {
	Duration time.Duration
}

// MarshalJSON encodes KeepAlive as a Go duration string (or "0" / "-1").
func (k KeepAlive) MarshalJSON() ([]byte, error) {
	if k.Duration < 0 {
		return []byte(`"-1"`), nil
	}
	if k.Duration == 0 {
		return []byte(`"0"`), nil
	}
	return json.Marshal(k.Duration.String())
}

// UnmarshalJSON decodes a string ("5m", "300", "0", "-1") or number (300, 0, -1).
func (k *KeepAlive) UnmarshalJSON(data []byte) error {
	var s string
	if err := json.Unmarshal(data, &s); err == nil {
		if secs, err := strconv.ParseInt(s, 10, 64); err == nil {
			if secs < 0 {
				k.Duration = -1
			} else {
				k.Duration = time.Duration(secs) * time.Second
			}
			return nil
		}
		d, err := time.ParseDuration(s)
		if err != nil {
			return fmt.Errorf("invalid keep_alive duration %q: %w", s, err)
		}
		k.Duration = d
		return nil
	}

	var f float64
	if err := json.Unmarshal(data, &f); err == nil {
		if f < 0 {
			k.Duration = -1
		} else {
			k.Duration = time.Duration(f * float64(time.Second))
		}
		return nil
	}
	return fmt.Errorf("keep_alive must be a duration string or number of seconds, got %s", string(data))
}

// Options mirrors Ollama's per-request runtime sampling and context options.
type Options struct {
	NumKeep         *int     `json:"num_keep,omitempty"`
	Seed            *int     `json:"seed,omitempty"`
	NumPredict      *int     `json:"num_predict,omitempty"`
	TopK            *int     `json:"top_k,omitempty"`
	TopP            *float64 `json:"top_p,omitempty"`
	MinP            *float64 `json:"min_p,omitempty"`
	Temperature     *float64 `json:"temperature,omitempty"`
	RepeatPenalty   *float64 `json:"repeat_penalty,omitempty"`
	RepeatLastN     *int     `json:"repeat_last_n,omitempty"`
	NumCtx          *int     `json:"num_ctx,omitempty"`
	DraftNumPredict *int     `json:"draft_num_predict,omitempty"`
	Stop            []string `json:"stop,omitempty"`
}

// GenerateRequest is the payload for POST /api/generate.
type GenerateRequest struct {
	Model     string     `json:"model"`
	Prompt    string     `json:"prompt"`
	Suffix    string     `json:"suffix,omitempty"`
	System    string     `json:"system,omitempty"`
	Template  string     `json:"template,omitempty"`
	Raw       bool       `json:"raw,omitempty"`
	Think     *bool      `json:"think,omitempty"`
	Stream    *bool      `json:"stream,omitempty"`
	KeepAlive *KeepAlive `json:"keep_alive,omitempty"`
	Options   *Options   `json:"options,omitempty"`
}

// GenerateResponse is returned by POST /api/generate (either once or as NDJSON chunks).
type GenerateResponse struct {
	Model              string        `json:"model"`
	CreatedAt          time.Time     `json:"created_at"`
	Response           string        `json:"response"`
	Thinking           string        `json:"thinking,omitempty"`
	Done               bool          `json:"done"`
	DoneReason         string        `json:"done_reason,omitempty"`
	TotalDuration      time.Duration `json:"total_duration,omitempty"`
	LoadDuration       time.Duration `json:"load_duration,omitempty"`
	PromptEvalCount    int           `json:"prompt_eval_count,omitempty"`
	PromptEvalDuration time.Duration `json:"prompt_eval_duration,omitempty"`
	EvalCount          int           `json:"eval_count,omitempty"`
	EvalDuration       time.Duration `json:"eval_duration,omitempty"`

	// Ollame-specific optional telemetry (ignored by standard Ollama clients).
	CachedPromptTokens int    `json:"cached_prompt_tokens,omitempty"`
	KVCacheHitTier     string `json:"kv_cache_hit_tier,omitempty"`

	// Client-side timing measurements (not serialized over HTTP).
	WallDuration time.Duration `json:"-"`
	TTFT         time.Duration `json:"-"`
}

// PrefillTokensPerSec returns prompt evaluation throughput in tokens/sec.
func (r *GenerateResponse) PrefillTokensPerSec() float64 {
	if r == nil || r.PromptEvalCount <= 0 || r.PromptEvalDuration <= 0 {
		return 0
	}
	return float64(r.PromptEvalCount) / r.PromptEvalDuration.Seconds()
}

// DecodeTokensPerSec returns token generation throughput in tokens/sec.
func (r *GenerateResponse) DecodeTokensPerSec() float64 {
	if r == nil || r.EvalCount <= 0 || r.EvalDuration <= 0 {
		return 0
	}
	return float64(r.EvalCount) / r.EvalDuration.Seconds()
}

// Message is a single chat turn in POST /api/chat.
type Message struct {
	Role     string `json:"role"`
	Content  string `json:"content"`
	Thinking string `json:"thinking,omitempty"`
}

// ChatRequest is the payload for POST /api/chat.
type ChatRequest struct {
	Model     string     `json:"model"`
	Messages  []Message  `json:"messages"`
	Think     *bool      `json:"think,omitempty"`
	Stream    *bool      `json:"stream,omitempty"`
	KeepAlive *KeepAlive `json:"keep_alive,omitempty"`
	Options   *Options   `json:"options,omitempty"`
}

// ChatResponse is returned by POST /api/chat (either once or as NDJSON chunks).
type ChatResponse struct {
	Model              string        `json:"model"`
	CreatedAt          time.Time     `json:"created_at"`
	Message            Message       `json:"message"`
	Done               bool          `json:"done"`
	DoneReason         string        `json:"done_reason,omitempty"`
	TotalDuration      time.Duration `json:"total_duration,omitempty"`
	LoadDuration       time.Duration `json:"load_duration,omitempty"`
	PromptEvalCount    int           `json:"prompt_eval_count,omitempty"`
	PromptEvalDuration time.Duration `json:"prompt_eval_duration,omitempty"`
	EvalCount          int           `json:"eval_count,omitempty"`
	EvalDuration       time.Duration `json:"eval_duration,omitempty"`

	// Ollame-specific optional telemetry.
	CachedPromptTokens int    `json:"cached_prompt_tokens,omitempty"`
	KVCacheHitTier     string `json:"kv_cache_hit_tier,omitempty"`

	// Client-side timing measurements.
	WallDuration time.Duration `json:"-"`
	TTFT         time.Duration `json:"-"`
}

// PrefillTokensPerSec returns prompt evaluation throughput in tokens/sec.
func (r *ChatResponse) PrefillTokensPerSec() float64 {
	if r == nil || r.PromptEvalCount <= 0 || r.PromptEvalDuration <= 0 {
		return 0
	}
	return float64(r.PromptEvalCount) / r.PromptEvalDuration.Seconds()
}

// DecodeTokensPerSec returns token generation throughput in tokens/sec.
func (r *ChatResponse) DecodeTokensPerSec() float64 {
	if r == nil || r.EvalCount <= 0 || r.EvalDuration <= 0 {
		return 0
	}
	return float64(r.EvalCount) / r.EvalDuration.Seconds()
}

// ModelDetails describes a model's format, family, size, and quantization.
type ModelDetails struct {
	ParentModel       string   `json:"parent_model,omitempty"`
	Format            string   `json:"format,omitempty"`
	Family            string   `json:"family,omitempty"`
	Families          []string `json:"families,omitempty"`
	ParameterSize     string   `json:"parameter_size,omitempty"`
	QuantizationLevel string   `json:"quantization_level,omitempty"`
}

// ModelInfo describes a locally available model returned by GET /api/tags.
type ModelInfo struct {
	Name       string       `json:"name"`
	Model      string       `json:"model"`
	ModifiedAt time.Time    `json:"modified_at"`
	Size       int64        `json:"size"`
	Digest     string       `json:"digest"`
	Details    ModelDetails `json:"details"`
}

// TagsResponse is returned by GET /api/tags.
type TagsResponse struct {
	Models []ModelInfo `json:"models"`
}

// RunningModel describes a model currently resident in memory/VRAM (GET /api/ps).
type RunningModel struct {
	Name      string       `json:"name"`
	Model     string       `json:"model"`
	Size      int64        `json:"size"`
	Digest    string       `json:"digest"`
	Details   ModelDetails `json:"details"`
	ExpiresAt time.Time    `json:"expires_at"`
	SizeVRAM  int64        `json:"size_vram"`
	Backend   string       `json:"backend,omitempty"`
}

// PSResponse is returned by GET /api/ps.
type PSResponse struct {
	Models []RunningModel `json:"models"`
}

// ShowRequest is the payload for POST /api/show.
type ShowRequest struct {
	Model   string `json:"model"`
	Name    string `json:"name,omitempty"` // Legacy Ollama alias for model
	Verbose bool   `json:"verbose,omitempty"`
}

// ShowResponse is returned by POST /api/show.
type ShowResponse struct {
	Modelfile    string         `json:"modelfile,omitempty"`
	Parameters   string         `json:"parameters,omitempty"`
	Template     string         `json:"template,omitempty"`
	System       string         `json:"system,omitempty"`
	Details      ModelDetails   `json:"details"`
	ModelInfo    map[string]any `json:"model_info,omitempty"`
	Capabilities []string       `json:"capabilities,omitempty"`
}

// PullRequest is the payload for POST /api/pull.
type PullRequest struct {
	Model  string `json:"model"`
	Name   string `json:"name,omitempty"`
	Stream *bool  `json:"stream,omitempty"`
}

// PullProgress is a status update emitted by POST /api/pull.
type PullProgress struct {
	Status    string `json:"status"`
	Digest    string `json:"digest,omitempty"`
	Total     int64  `json:"total,omitempty"`
	Completed int64  `json:"completed,omitempty"`
}

// DeleteRequest is the payload for DELETE /api/delete.
type DeleteRequest struct {
	Model string `json:"model"`
	Name  string `json:"name,omitempty"`
}

// EmbedRequest is the payload for POST /api/embed.
// Input may be a single string or a []string.
type EmbedRequest struct {
	Model     string     `json:"model"`
	Input     any        `json:"input"`
	KeepAlive *KeepAlive `json:"keep_alive,omitempty"`
}

// EmbedResponse is returned by POST /api/embed.
type EmbedResponse struct {
	Model           string        `json:"model"`
	Embeddings      [][]float32   `json:"embeddings"`
	TotalDuration   time.Duration `json:"total_duration,omitempty"`
	LoadDuration    time.Duration `json:"load_duration,omitempty"`
	PromptEvalCount int           `json:"prompt_eval_count,omitempty"`
}

// VersionResponse is returned by GET /api/version.
type VersionResponse struct {
	Version string `json:"version"`
}

// CacheStatsEntry mirrors kvstore.Stats for GET /api/ollame/cache.
type CacheStatsEntry struct {
	Dir            string `json:"dir,omitempty"`
	BlockSize      int    `json:"block_size"`
	VRAMEntries    int    `json:"vram_entries"`
	VRAMBytes      int64  `json:"vram_bytes"`
	MaxVRAMBytes   int64  `json:"max_vram_bytes"`
	MemoryEntries  int    `json:"memory_entries"`
	MemoryBytes    int64  `json:"memory_bytes"`
	MaxMemoryBytes int64  `json:"max_memory_bytes"`
	DiskEntries    int    `json:"disk_entries"`
	DiskBytes      int64  `json:"disk_bytes"`
	MaxDiskBytes   int64  `json:"max_disk_bytes"`
	VRAMHits       int64  `json:"vram_hits"`
	MemoryHits     int64  `json:"memory_hits"`
	DiskHits       int64  `json:"disk_hits"`
	Misses         int64  `json:"misses"`
}

// CacheStatsResponse is returned by GET /api/ollame/cache.
type CacheStatsResponse struct {
	Models map[string]CacheStatsEntry `json:"models"`
}
