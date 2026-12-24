// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package client

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"strings"
	"time"
)

// DefaultBaseURL is the default Ollame / Ollama server URL.
const DefaultBaseURL = "http://127.0.0.1:11434"

// Client communicates with an Ollame (or Ollama) HTTP server.
type Client struct {
	baseURL    string
	httpClient *http.Client
}

// New creates a new Client. If baseURL is empty, it checks OLLAME_HOST, then OLLAMA_HOST,
// falling back to DefaultBaseURL.
func New(baseURL string) *Client {
	if baseURL == "" {
		baseURL = strings.TrimSpace(os.Getenv("OLLAME_HOST"))
	}
	if baseURL == "" {
		baseURL = strings.TrimSpace(os.Getenv("OLLAMA_HOST"))
	}
	if baseURL == "" {
		baseURL = DefaultBaseURL
	}
	if !strings.HasPrefix(baseURL, "http://") && !strings.HasPrefix(baseURL, "https://") {
		baseURL = "http://" + baseURL
	}
	baseURL = strings.TrimRight(baseURL, "/")
	return &Client{
		baseURL:    baseURL,
		httpClient: &http.Client{},
	}
}

// WithHTTPClient overrides the underlying *http.Client.
func (c *Client) WithHTTPClient(hc *http.Client) *Client {
	if hc != nil {
		c.httpClient = hc
	}
	return c
}

// BaseURL returns the normalized base URL.
func (c *Client) BaseURL() string {
	return c.baseURL
}

// Version calls GET /api/version.
func (c *Client) Version(ctx context.Context) (string, error) {
	var out VersionResponse
	if err := c.doJSON(ctx, http.MethodGet, "/api/version", nil, &out); err != nil {
		return "", err
	}
	return out.Version, nil
}

// List calls GET /api/tags and returns all locally available models.
func (c *Client) List(ctx context.Context) ([]ModelInfo, error) {
	var out TagsResponse
	if err := c.doJSON(ctx, http.MethodGet, "/api/tags", nil, &out); err != nil {
		return nil, err
	}
	return out.Models, nil
}

// PS calls GET /api/ps and returns all currently loaded models.
func (c *Client) PS(ctx context.Context) ([]RunningModel, error) {
	var out PSResponse
	if err := c.doJSON(ctx, http.MethodGet, "/api/ps", nil, &out); err != nil {
		return nil, err
	}
	return out.Models, nil
}

// Show calls POST /api/show for model.
func (c *Client) Show(ctx context.Context, model string) (*ShowResponse, error) {
	var out ShowResponse
	if err := c.doJSON(ctx, http.MethodPost, "/api/show", &ShowRequest{Model: model, Verbose: true}, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

// Delete calls DELETE /api/delete for model.
func (c *Client) Delete(ctx context.Context, model string) error {
	return c.doJSON(ctx, http.MethodDelete, "/api/delete", &DeleteRequest{Model: model}, nil)
}

// Unload immediately unloads model from server memory using keep_alive=0.
func (c *Client) Unload(ctx context.Context, model string) error {
	stream := false
	req := &GenerateRequest{
		Model:     model,
		Stream:    &stream,
		KeepAlive: &KeepAlive{Duration: 0},
	}
	var out GenerateResponse
	return c.doJSON(ctx, http.MethodPost, "/api/generate", req, &out)
}

// Pull calls POST /api/pull and streams progress updates to onProgress.
func (c *Client) Pull(ctx context.Context, model string, onProgress func(PullProgress)) error {
	stream := true
	body, err := json.Marshal(&PullRequest{Model: model, Stream: &stream})
	if err != nil {
		return err
	}
	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, c.baseURL+"/api/pull", bytes.NewReader(body))
	if err != nil {
		return err
	}
	httpReq.Header.Set("Content-Type", "application/json")
	resp, err := c.httpClient.Do(httpReq)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if err := checkStatus(resp); err != nil {
		return err
	}

	scanner := newNDJSONScanner(resp.Body)
	for scanner.Scan() {
		line := bytes.TrimSpace(scanner.Bytes())
		if len(line) == 0 {
			continue
		}
		var errCheck struct {
			Error string `json:"error"`
		}
		if json.Unmarshal(line, &errCheck) == nil && errCheck.Error != "" {
			return fmt.Errorf("pull %q: %s", model, errCheck.Error)
		}
		var prog PullProgress
		if err := json.Unmarshal(line, &prog); err != nil {
			return fmt.Errorf("decoding pull progress: %w", err)
		}
		if onProgress != nil {
			onProgress(prog)
		}
	}
	return scanner.Err()
}

// Generate sends a non-streaming POST /api/generate request.
func (c *Client) Generate(ctx context.Context, req *GenerateRequest) (*GenerateResponse, error) {
	if req == nil {
		return nil, fmt.Errorf("generate request is nil")
	}
	payload := *req
	stream := false
	payload.Stream = &stream

	start := time.Now()
	var out GenerateResponse
	if err := c.doJSON(ctx, http.MethodPost, "/api/generate", &payload, &out); err != nil {
		return nil, err
	}
	out.WallDuration = time.Since(start)
	return &out, nil
}

// GenerateStream sends a streaming POST /api/generate request, invoking onChunk for each chunk.
func (c *Client) GenerateStream(ctx context.Context, req *GenerateRequest, onChunk func(GenerateResponse) bool) (*GenerateResponse, error) {
	if req == nil {
		return nil, fmt.Errorf("generate request is nil")
	}
	payload := *req
	stream := true
	payload.Stream = &stream

	body, err := json.Marshal(&payload)
	if err != nil {
		return nil, err
	}
	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, c.baseURL+"/api/generate", bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	httpReq.Header.Set("Content-Type", "application/json")

	start := time.Now()
	resp, err := c.httpClient.Do(httpReq)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if err := checkStatus(resp); err != nil {
		return nil, err
	}

	var (
		fullResp  strings.Builder
		fullThink strings.Builder
		final     GenerateResponse
		gotFirst  bool
	)
	scanner := newNDJSONScanner(resp.Body)
	for scanner.Scan() {
		line := bytes.TrimSpace(scanner.Bytes())
		if len(line) == 0 {
			continue
		}
		var errCheck struct {
			Error string `json:"error"`
		}
		if json.Unmarshal(line, &errCheck) == nil && errCheck.Error != "" {
			return nil, fmt.Errorf("generate: %s", errCheck.Error)
		}
		var chunk GenerateResponse
		if err := json.Unmarshal(line, &chunk); err != nil {
			return nil, fmt.Errorf("decoding generate chunk: %w", err)
		}
		if !gotFirst && (chunk.Response != "" || chunk.Thinking != "" || chunk.Done) {
			final.TTFT = time.Since(start)
			gotFirst = true
		}
		fullResp.WriteString(chunk.Response)
		fullThink.WriteString(chunk.Thinking)
		final.Model = chunk.Model
		final.CreatedAt = chunk.CreatedAt
		final.Done = chunk.Done
		final.DoneReason = chunk.DoneReason
		if chunk.Done {
			final.TotalDuration = chunk.TotalDuration
			final.LoadDuration = chunk.LoadDuration
			final.PromptEvalCount = chunk.PromptEvalCount
			final.PromptEvalDuration = chunk.PromptEvalDuration
			final.EvalCount = chunk.EvalCount
			final.EvalDuration = chunk.EvalDuration
			final.CachedPromptTokens = chunk.CachedPromptTokens
			final.KVCacheHitTier = chunk.KVCacheHitTier
		}
		if onChunk != nil && !onChunk(chunk) {
			break
		}
		if chunk.Done {
			break
		}
	}
	if err := scanner.Err(); err != nil {
		return nil, err
	}
	final.Response = fullResp.String()
	final.Thinking = fullThink.String()
	final.WallDuration = time.Since(start)
	return &final, nil
}

// Chat sends a non-streaming POST /api/chat request.
func (c *Client) Chat(ctx context.Context, req *ChatRequest) (*ChatResponse, error) {
	if req == nil {
		return nil, fmt.Errorf("chat request is nil")
	}
	payload := *req
	stream := false
	payload.Stream = &stream

	start := time.Now()
	var out ChatResponse
	if err := c.doJSON(ctx, http.MethodPost, "/api/chat", &payload, &out); err != nil {
		return nil, err
	}
	out.WallDuration = time.Since(start)
	return &out, nil
}

// ChatStream sends a streaming POST /api/chat request, invoking onChunk for each chunk.
func (c *Client) ChatStream(ctx context.Context, req *ChatRequest, onChunk func(ChatResponse) bool) (*ChatResponse, error) {
	if req == nil {
		return nil, fmt.Errorf("chat request is nil")
	}
	payload := *req
	stream := true
	payload.Stream = &stream

	body, err := json.Marshal(&payload)
	if err != nil {
		return nil, err
	}
	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, c.baseURL+"/api/chat", bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	httpReq.Header.Set("Content-Type", "application/json")

	start := time.Now()
	resp, err := c.httpClient.Do(httpReq)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if err := checkStatus(resp); err != nil {
		return nil, err
	}

	var (
		fullContent strings.Builder
		fullThink   strings.Builder
		final       ChatResponse
		gotFirst    bool
	)
	scanner := newNDJSONScanner(resp.Body)
	for scanner.Scan() {
		line := bytes.TrimSpace(scanner.Bytes())
		if len(line) == 0 {
			continue
		}
		var errCheck struct {
			Error string `json:"error"`
		}
		if json.Unmarshal(line, &errCheck) == nil && errCheck.Error != "" {
			return nil, fmt.Errorf("chat: %s", errCheck.Error)
		}
		var chunk ChatResponse
		if err := json.Unmarshal(line, &chunk); err != nil {
			return nil, fmt.Errorf("decoding chat chunk: %w", err)
		}
		if !gotFirst && (chunk.Message.Content != "" || chunk.Message.Thinking != "" || chunk.Done) {
			final.TTFT = time.Since(start)
			gotFirst = true
		}
		fullContent.WriteString(chunk.Message.Content)
		fullThink.WriteString(chunk.Message.Thinking)
		final.Model = chunk.Model
		final.CreatedAt = chunk.CreatedAt
		final.Message.Role = chunk.Message.Role
		final.Done = chunk.Done
		final.DoneReason = chunk.DoneReason
		if chunk.Done {
			final.TotalDuration = chunk.TotalDuration
			final.LoadDuration = chunk.LoadDuration
			final.PromptEvalCount = chunk.PromptEvalCount
			final.PromptEvalDuration = chunk.PromptEvalDuration
			final.EvalCount = chunk.EvalCount
			final.EvalDuration = chunk.EvalDuration
			final.CachedPromptTokens = chunk.CachedPromptTokens
			final.KVCacheHitTier = chunk.KVCacheHitTier
		}
		if onChunk != nil && !onChunk(chunk) {
			break
		}
		if chunk.Done {
			break
		}
	}
	if err := scanner.Err(); err != nil {
		return nil, err
	}
	if final.Message.Role == "" {
		final.Message.Role = "assistant"
	}
	final.Message.Content = fullContent.String()
	final.Message.Thinking = fullThink.String()
	final.WallDuration = time.Since(start)
	return &final, nil
}

// Embed calls POST /api/embed.
func (c *Client) Embed(ctx context.Context, req *EmbedRequest) (*EmbedResponse, error) {
	var out EmbedResponse
	if err := c.doJSON(ctx, http.MethodPost, "/api/embed", req, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

// CacheStats calls Ollame's GET /api/ollame/cache endpoint.
func (c *Client) CacheStats(ctx context.Context) (*CacheStatsResponse, error) {
	var out CacheStatsResponse
	if err := c.doJSON(ctx, http.MethodGet, "/api/ollame/cache", nil, &out); err != nil {
		return nil, err
	}
	return &out, nil
}

// ClearCache calls Ollame's DELETE /api/ollame/cache endpoint (optionally scoped to model).
func (c *Client) ClearCache(ctx context.Context, model string) error {
	path := "/api/ollame/cache"
	if model != "" {
		path += "?model=" + url.QueryEscape(model)
	}
	return c.doJSON(ctx, http.MethodDelete, path, nil, nil)
}

func (c *Client) doJSON(ctx context.Context, method, path string, reqBody any, out any) error {
	var bodyReader io.Reader
	if reqBody != nil {
		b, err := json.Marshal(reqBody)
		if err != nil {
			return err
		}
		bodyReader = bytes.NewReader(b)
	}
	httpReq, err := http.NewRequestWithContext(ctx, method, c.baseURL+path, bodyReader)
	if err != nil {
		return err
	}
	if reqBody != nil {
		httpReq.Header.Set("Content-Type", "application/json")
	}
	resp, err := c.httpClient.Do(httpReq)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if err := checkStatus(resp); err != nil {
		return err
	}
	if out != nil {
		return json.NewDecoder(resp.Body).Decode(out)
	}
	return nil
}

func checkStatus(resp *http.Response) error {
	if resp.StatusCode >= 200 && resp.StatusCode < 300 {
		return nil
	}
	bodyBytes, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
	var apiErr struct {
		Error string `json:"error"`
	}
	if json.Unmarshal(bodyBytes, &apiErr) == nil && apiErr.Error != "" {
		return fmt.Errorf("HTTP %d: %s", resp.StatusCode, apiErr.Error)
	}
	msg := strings.TrimSpace(string(bodyBytes))
	if msg == "" {
		msg = resp.Status
	}
	return fmt.Errorf("HTTP %d: %s", resp.StatusCode, msg)
}

func newNDJSONScanner(r io.Reader) *bufio.Scanner {
	s := bufio.NewScanner(r)
	s.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)
	return s
}
