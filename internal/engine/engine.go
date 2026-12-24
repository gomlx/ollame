// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package engine

import (
	"context"
	"fmt"
	"log/slog"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/gomlx/compute"
	"github.com/gomlx/ollame/internal/config"
	"github.com/gomlx/ollame/internal/kvstore"
	"github.com/gomlx/ollame/internal/registry"
)

// LoadedModelInfo describes a currently loaded model slot (returned by GET /api/ps).
type LoadedModelInfo struct {
	Meta        registry.ModelMeta
	BackendName string
	MemoryBytes int64
	VRAMBytes   int64
	ExpiresAt   time.Time
}

type loadedSlot struct {
	repoSpec  string
	runner    ModelRunner
	lastUsed  time.Time
	keepAlive time.Duration
	expiresAt time.Time
	inUse     int
}

// Engine coordinates backend creation, model loading/eviction, keep-alive expiration,
// and routing inference requests to the appropriate [ModelRunner].
type Engine struct {
	paths     config.Paths
	serverCfg *config.ServerConfig
	registry  *registry.Registry

	mu       sync.Mutex
	backends map[string]compute.Backend
	loaded   map[string]*loadedSlot
	stopCh   chan struct{}
	closed   bool
}

// New creates a new Engine and starts its background keep-alive reaper.
func New(paths config.Paths, serverCfg *config.ServerConfig) *Engine {
	if serverCfg == nil {
		serverCfg = config.DefaultServerConfig()
	}
	e := &Engine{
		paths:     paths,
		serverCfg: serverCfg,
		registry:  registry.New(paths, serverCfg.Aliases),
		backends:  make(map[string]compute.Backend),
		loaded:    make(map[string]*loadedSlot),
		stopCh:    make(chan struct{}),
	}
	go e.reapLoop()
	return e
}

// Registry returns the underlying model registry.
func (e *Engine) Registry() *registry.Registry {
	return e.registry
}

// ServerConfig returns the active server configuration.
func (e *Engine) ServerConfig() *config.ServerConfig {
	return e.serverCfg
}

// Close stops the reaper, unloads all models, and finalizes all compute backends.
func (e *Engine) Close() {
	e.mu.Lock()
	if e.closed {
		e.mu.Unlock()
		return
	}
	e.closed = true
	close(e.stopCh)

	runners := make([]ModelRunner, 0, len(e.loaded))
	for k, slot := range e.loaded {
		runners = append(runners, slot.runner)
		delete(e.loaded, k)
	}
	backends := make([]compute.Backend, 0, len(e.backends))
	for k, b := range e.backends {
		backends = append(backends, b)
		delete(e.backends, k)
	}
	e.mu.Unlock()

	for _, r := range runners {
		r.Close()
	}
	for _, b := range backends {
		b.Finalize()
	}
}

// LoadedModels returns metadata for every currently resident model (for GET /api/ps).
func (e *Engine) LoadedModels() []LoadedModelInfo {
	e.mu.Lock()
	defer e.mu.Unlock()

	out := make([]LoadedModelInfo, 0, len(e.loaded))
	for _, slot := range e.loaded {
		mem := slot.runner.MemoryBytes()
		var vram int64
		bn := slot.runner.BackendName()
		if strings.HasPrefix(bn, "cuda") || strings.HasPrefix(bn, "mlx") {
			vram = mem
		}
		out = append(out, LoadedModelInfo{
			Meta:        slot.runner.Meta(),
			BackendName: bn,
			MemoryBytes: mem,
			VRAMBytes:   vram,
			ExpiresAt:   slot.expiresAt,
		})
	}
	slices.SortFunc(out, func(a, b LoadedModelInfo) int {
		return strings.Compare(a.Meta.Name, b.Meta.Name)
	})
	return out
}

// Unload immediately unloads a resident model by alias or repo spec.
func (e *Engine) Unload(name string) bool {
	repoSpec, _ := e.registry.Resolve(name)
	e.mu.Lock()
	slot, ok := e.loaded[repoSpec]
	if !ok || slot.inUse > 0 {
		e.mu.Unlock()
		return false
	}
	delete(e.loaded, repoSpec)
	e.mu.Unlock()
	slot.runner.Close()
	slog.Info("unloaded model", "model", slot.runner.Meta().Name)
	return true
}

// RegisterRunner installs a pre-constructed [ModelRunner] under the given model name or alias
// (resolving through the registry). This is primarily intended for custom runners and unit tests.
func (e *Engine) RegisterRunner(name string, runner ModelRunner) {
	repoSpec, _ := e.registry.Resolve(name)
	now := time.Now()
	e.mu.Lock()
	defer e.mu.Unlock()
	e.loaded[repoSpec] = &loadedSlot{
		repoSpec:  repoSpec,
		runner:    runner,
		lastUsed:  now,
		keepAlive: -1, // Never auto-evict externally registered runners.
	}
}

// Generate executes a text completion request, loading the model on demand if needed.
func (e *Engine) Generate(
	ctx context.Context,
	modelName string,
	keepAlive *time.Duration,
	params GenerateParams,
	onChunk func(StreamChunk) bool,
) (*GenerationStats, registry.ModelMeta, error) {
	// Ollama convention: empty prompt with keep_alive == 0 unloads the model without generating.
	if params.Prompt == "" && keepAlive != nil && *keepAlive == 0 {
		e.Unload(modelName)
		meta, _ := e.registry.Get(modelName)
		var m registry.ModelMeta
		if meta != nil {
			m = *meta
		} else {
			m.Name = modelName
		}
		return &GenerationStats{DoneReason: "unload"}, m, nil
	}

	runner, loadDur, release, err := e.acquireRunner(ctx, modelName, keepAlive)
	if err != nil {
		return nil, registry.ModelMeta{}, err
	}
	defer release()

	if params.Prompt == "" {
		// Pre-warm only (Ollama convention when prompt is empty).
		return &GenerationStats{LoadDuration: loadDur, DoneReason: "load"}, runner.Meta(), nil
	}

	tg, ok := runner.(TextGenerator)
	if !ok {
		return nil, runner.Meta(), fmt.Errorf("model %q (kind=%s) does not support text generation", modelName, runner.Kind())
	}
	stats, err := tg.Generate(ctx, params, onChunk)
	if err != nil {
		return nil, runner.Meta(), err
	}
	stats.LoadDuration = loadDur
	stats.TotalDuration += loadDur
	return stats, runner.Meta(), nil
}

// Chat executes a multi-turn chat completion request, loading the model on demand if needed.
func (e *Engine) Chat(
	ctx context.Context,
	modelName string,
	keepAlive *time.Duration,
	params ChatParams,
	onChunk func(StreamChunk) bool,
) (*GenerationStats, registry.ModelMeta, error) {
	if len(params.Messages) == 0 && keepAlive != nil && *keepAlive == 0 {
		e.Unload(modelName)
		meta, _ := e.registry.Get(modelName)
		var m registry.ModelMeta
		if meta != nil {
			m = *meta
		} else {
			m.Name = modelName
		}
		return &GenerationStats{DoneReason: "unload"}, m, nil
	}

	runner, loadDur, release, err := e.acquireRunner(ctx, modelName, keepAlive)
	if err != nil {
		return nil, registry.ModelMeta{}, err
	}
	defer release()

	if len(params.Messages) == 0 {
		return &GenerationStats{LoadDuration: loadDur, DoneReason: "load"}, runner.Meta(), nil
	}

	tg, ok := runner.(TextGenerator)
	if !ok {
		return nil, runner.Meta(), fmt.Errorf("model %q (kind=%s) does not support chat", modelName, runner.Kind())
	}
	stats, err := tg.Chat(ctx, params, onChunk)
	if err != nil {
		return nil, runner.Meta(), err
	}
	stats.LoadDuration = loadDur
	stats.TotalDuration += loadDur
	return stats, runner.Meta(), nil
}

// Embed computes text embeddings for inputs using the specified model.
func (e *Engine) Embed(
	ctx context.Context,
	modelName string,
	keepAlive *time.Duration,
	inputs []string,
) ([][]float32, time.Duration, registry.ModelMeta, error) {
	runner, loadDur, release, err := e.acquireRunner(ctx, modelName, keepAlive)
	if err != nil {
		return nil, 0, registry.ModelMeta{}, err
	}
	defer release()

	emb, ok := runner.(Embedder)
	if !ok {
		return nil, 0, runner.Meta(), fmt.Errorf("model %q (kind=%s) does not support embeddings", modelName, runner.Kind())
	}
	vecs, err := emb.Embed(ctx, inputs)
	return vecs, loadDur, runner.Meta(), err
}

// Show returns model metadata for POST /api/show without forcing full weight loading if not loaded.
func (e *Engine) Show(ctx context.Context, modelName string) (*ShowInfo, error) {
	repoSpec, displayName := e.registry.Resolve(modelName)
	if repoSpec == "" {
		return nil, fmt.Errorf("model name is required")
	}

	e.mu.Lock()
	if slot, ok := e.loaded[repoSpec]; ok {
		info := slot.runner.ShowInfo()
		e.mu.Unlock()
		return &info, nil
	}
	e.mu.Unlock()

	meta, err := e.registry.Get(modelName)
	if err != nil {
		return nil, fmt.Errorf("model %q not found locally (run `ollame pull %s` first): %w", modelName, modelName, err)
	}
	mc, _ := config.LoadModelConfig(e.paths, displayName, repoSpec)
	info := &ShowInfo{
		Meta:         *meta,
		System:       mc.System,
		Capabilities: []string{"completion"},
		ModelInfo: map[string]any{
			"general.architecture": meta.Architecture,
			"general.file_type":    meta.QuantizationLevel,
			"llm.context_length":   meta.ContextLength,
			"ollame.repo_spec":     meta.RepoSpec,
		},
	}
	return info, nil
}

// CacheStats returns KV-cache statistics across all loaded models (and disk cache size).
func (e *Engine) CacheStats() map[string]kvstore.Stats {
	e.mu.Lock()
	defer e.mu.Unlock()
	out := make(map[string]kvstore.Stats, len(e.loaded))
	for _, slot := range e.loaded {
		if tg, ok := slot.runner.(TextGenerator); ok {
			if st := tg.KVCacheStats(); st != nil {
				out[slot.runner.Meta().Name] = *st
			}
		}
	}
	return out
}

// ClearCache clears prefix KV-cache for a specific model (or all models if modelName == "").
func (e *Engine) ClearCache(modelName string) error {
	e.mu.Lock()
	defer e.mu.Unlock()

	if modelName != "" {
		repoSpec, _ := e.registry.Resolve(modelName)
		if slot, ok := e.loaded[repoSpec]; ok {
			if tg, ok := slot.runner.(TextGenerator); ok {
				return tg.ClearKVCache()
			}
		}
		kvDir := e.paths.ModelKVCacheDir(repoSpec)
		if e.serverCfg.KVCacheDir != "" {
			kvDir = filepath.Join(e.serverCfg.KVCacheDir, config.SanitizeModelName(repoSpec), "kvcache")
		}
		return os.RemoveAll(kvDir)
	}

	var firstErr error
	for _, slot := range e.loaded {
		if tg, ok := slot.runner.(TextGenerator); ok {
			if err := tg.ClearKVCache(); err != nil && firstErr == nil {
				firstErr = err
			}
		}
	}
	// Also clear any on-disk kvcache directories for unloaded models.
	baseDir := e.paths.CacheDir
	if e.serverCfg.KVCacheDir != "" {
		baseDir = e.serverCfg.KVCacheDir
	}
	if entries, err := os.ReadDir(baseDir); err == nil {
		for _, de := range entries {
			if !de.IsDir() || de.Name() == "models" {
				continue
			}
			kvDir := filepath.Join(baseDir, de.Name(), "kvcache")
			if err := os.RemoveAll(kvDir); err != nil && firstErr == nil {
				firstErr = err
			}
		}
	}
	return firstErr
}

func (e *Engine) acquireRunner(
	ctx context.Context,
	modelName string,
	keepAliveOverride *time.Duration,
) (ModelRunner, time.Duration, func(), error) {
	repoSpec, displayName := e.registry.Resolve(modelName)
	if repoSpec == "" {
		return nil, 0, nil, fmt.Errorf("model name is required")
	}

	modelCfg, err := config.LoadModelConfig(e.paths, displayName, repoSpec)
	if err != nil {
		return nil, 0, nil, err
	}

	ka := e.serverCfg.KeepAlive
	if modelCfg.KeepAlive != nil {
		ka = *modelCfg.KeepAlive
	}
	if keepAliveOverride != nil {
		ka = *keepAliveOverride
	}

	e.mu.Lock()
	if e.closed {
		e.mu.Unlock()
		return nil, 0, nil, fmt.Errorf("engine is closed")
	}

	if slot, ok := e.loaded[repoSpec]; ok {
		slot.inUse++
		slot.lastUsed = time.Now()
		slot.keepAlive = ka
		slot.expiresAt = calcExpiresAt(slot.lastUsed, ka)
		runner := slot.runner
		e.mu.Unlock()
		return runner, 0, e.makeRelease(repoSpec, slot), nil
	}

	// Evict least-recently-used idle models if at max_loaded_models capacity.
	var toClose []ModelRunner
	for len(e.loaded) >= max(e.serverCfg.MaxLoadedModels, 1) {
		victimKey, victimSlot := e.findIdleLRULocked()
		if victimSlot == nil {
			break
		}
		delete(e.loaded, victimKey)
		toClose = append(toClose, victimSlot.runner)
	}
	e.mu.Unlock()

	for _, r := range toClose {
		slog.Info("evicting idle model to free capacity", "model", r.Meta().Name)
		r.Close()
	}

	// Resolve backend for this model.
	backendSpec := e.serverCfg.Backend
	if modelCfg.Backend != "" {
		backendSpec = modelCfg.Backend
	}
	backend, resolvedName, err := e.getOrCreateBackend(backendSpec)
	if err != nil {
		return nil, 0, nil, err
	}

	loadStart := time.Now()
	runner, err := loadLLMRunner(ctx, backend, resolvedName, e.paths, e.serverCfg, modelCfg, e.registry, displayName, repoSpec)
	if err != nil {
		return nil, 0, nil, err
	}
	loadDur := time.Since(loadStart)

	e.mu.Lock()
	if e.closed {
		e.mu.Unlock()
		runner.Close()
		return nil, 0, nil, fmt.Errorf("engine is closed")
	}
	// Handle race if another goroutine loaded the same model concurrently.
	if existing, ok := e.loaded[repoSpec]; ok {
		existing.inUse++
		existing.lastUsed = time.Now()
		existing.keepAlive = ka
		existing.expiresAt = calcExpiresAt(existing.lastUsed, ka)
		e.mu.Unlock()
		runner.Close()
		return existing.runner, loadDur, e.makeRelease(repoSpec, existing), nil
	}

	now := time.Now()
	slot := &loadedSlot{
		repoSpec:  repoSpec,
		runner:    runner,
		lastUsed:  now,
		keepAlive: ka,
		expiresAt: calcExpiresAt(now, ka),
		inUse:     1,
	}
	e.loaded[repoSpec] = slot
	e.mu.Unlock()
	return runner, loadDur, e.makeRelease(repoSpec, slot), nil
}

func (e *Engine) makeRelease(repoSpec string, slot *loadedSlot) func() {
	return func() {
		var unloadRunner ModelRunner
		e.mu.Lock()
		slot.inUse--
		slot.lastUsed = time.Now()
		slot.expiresAt = calcExpiresAt(slot.lastUsed, slot.keepAlive)
		if slot.inUse <= 0 && slot.keepAlive == 0 {
			if cur, ok := e.loaded[repoSpec]; ok && cur == slot {
				delete(e.loaded, repoSpec)
				unloadRunner = slot.runner
			}
		}
		e.mu.Unlock()
		if unloadRunner != nil {
			unloadRunner.Close()
		}
	}
}

func (e *Engine) findIdleLRULocked() (string, *loadedSlot) {
	var victimKey string
	var victim *loadedSlot
	for k, s := range e.loaded {
		if s.inUse > 0 {
			continue
		}
		if victim == nil || s.lastUsed.Before(victim.lastUsed) {
			victimKey = k
			victim = s
		}
	}
	return victimKey, victim
}

func (e *Engine) reapLoop() {
	ticker := time.NewTicker(15 * time.Second)
	defer ticker.Stop()
	for {
		select {
		case <-e.stopCh:
			return
		case now := <-ticker.C:
			var expired []ModelRunner
			e.mu.Lock()
			for k, s := range e.loaded {
				if s.inUse == 0 && s.keepAlive >= 0 && !s.expiresAt.IsZero() && now.After(s.expiresAt) {
					delete(e.loaded, k)
					expired = append(expired, s.runner)
				}
			}
			e.mu.Unlock()
			for _, r := range expired {
				slog.Info("unloading expired model", "model", r.Meta().Name)
				r.Close()
			}
		}
	}
}

func calcExpiresAt(now time.Time, ka time.Duration) time.Time {
	if ka < 0 {
		return time.Time{} // never expire
	}
	return now.Add(ka)
}

// getOrCreateBackend resolves and caches a compute.Backend.
// When spec is "" or "auto", it probes dynamic-shape accelerators in order:
// "cuda" -> "mlx:dynamic" -> "go". It never selects "xla".
func (e *Engine) getOrCreateBackend(spec string) (compute.Backend, string, error) {
	spec = strings.TrimSpace(spec)
	if strings.HasPrefix(strings.ToLower(spec), "xla") {
		return nil, "", fmt.Errorf("the 'xla' backend is not supported by ollame because it lacks dynamic shapes; use 'cuda', 'mlx:dynamic', or 'go'")
	}

	e.mu.Lock()
	defer e.mu.Unlock()

	if spec != "" && !strings.EqualFold(spec, "auto") {
		if b, ok := e.backends[spec]; ok && !b.IsFinalized() {
			return b, spec, nil
		}
		b, err := compute.NewWithConfig(spec)
		if err != nil {
			return nil, "", fmt.Errorf("initializing backend %q: %w", spec, err)
		}
		e.backends[spec] = b
		return b, spec, nil
	}

	// Auto-detect preferred dynamic-shape backend.
	for _, candidate := range []string{"cuda", "mlx:dynamic", "go"} {
		if b, ok := e.backends[candidate]; ok && !b.IsFinalized() {
			return b, candidate, nil
		}
		b, err := compute.NewWithConfig(candidate)
		if err == nil {
			slog.Info("auto-selected compute backend", "backend", candidate, "description", b.Description())
			e.backends[candidate] = b
			return b, candidate, nil
		}
	}
	return nil, "", fmt.Errorf("no supported compute backend registered (expected 'cuda', 'mlx', or 'go')")
}
