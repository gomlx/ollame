// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

// Package registry manages Ollame's model catalog, alias resolution, Hugging Face / ModelScope
// downloads via go-huggingface/hub, and per-model metadata JSON files stored under
// <cacheDir>/models/.
package registry

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/gomlx/go-huggingface/hub"
	"github.com/gomlx/go-huggingface/models/transformer"
	"github.com/gomlx/ollame/internal/config"
)

// ModelMeta holds cached metadata about a locally known model, persisted as JSON under
// <cacheDir>/models/<sanitized-spec>.json.
type ModelMeta struct {
	Name              string    `json:"name"`
	RepoSpec          string    `json:"repo_spec"`
	Aliases           []string  `json:"aliases,omitempty"`
	GGUFFile          string    `json:"gguf_file,omitempty"`
	DraftGGUFFile     string    `json:"draft_gguf_file,omitempty"`
	Size              int64     `json:"size"`
	Digest            string    `json:"digest"`
	Architecture      string    `json:"architecture,omitempty"`
	Family            string    `json:"family,omitempty"`
	Format            string    `json:"format,omitempty"`
	ParameterSize     string    `json:"parameter_size,omitempty"`
	QuantizationLevel string    `json:"quantization_level,omitempty"`
	ContextLength     int       `json:"context_length,omitempty"`
	ModifiedAt        time.Time `json:"modified_at"`
}

// ProgressFunc receives download/pull progress updates (matching Ollama's /api/pull stream).
type ProgressFunc func(status string, completed, total int64)

// Registry resolves aliases, manages per-model JSON metadata, and pulls/deletes models via hub.
type Registry struct {
	mu      sync.RWMutex
	paths   config.Paths
	aliases map[string]string
}

// New creates a Registry using the given platform paths and alias map.
func New(paths config.Paths, aliases map[string]string) *Registry {
	cp := make(map[string]string, len(aliases))
	for k, v := range aliases {
		cp[strings.ToLower(strings.TrimSpace(k))] = strings.TrimSpace(v)
	}
	return &Registry{
		paths:   paths,
		aliases: cp,
	}
}

// Resolve maps a user-supplied model name (such as "qwen3.5:4b", "qwen3.5:latest", or
// "ggml-org/Qwen3.5-4B-GGUF:Q4_K_M") to its canonical Hugging Face / ModelScope repo spec
// and preferred display name.
func (r *Registry) Resolve(name string) (repoSpec, displayName string) {
	trimmed := strings.TrimSpace(name)
	if trimmed == "" {
		return "", ""
	}
	r.mu.RLock()
	defer r.mu.RUnlock()

	lower := strings.ToLower(trimmed)
	if target, ok := r.aliases[lower]; ok {
		return target, trimmed
	}
	if base, ok := strings.CutSuffix(lower, ":latest"); ok {
		if target, ok := r.aliases[base]; ok {
			return target, base
		}
	}
	// If user passed the canonical repoSpec directly, prefer its shortest alias as displayName if any.
	return trimmed, trimmed
}

// AliasesFor returns all configured aliases that resolve to repoSpec.
func (r *Registry) AliasesFor(repoSpec string) []string {
	r.mu.RLock()
	defer r.mu.RUnlock()
	var out []string
	for alias, target := range r.aliases {
		if strings.EqualFold(target, repoSpec) {
			out = append(out, alias)
		}
	}
	slices.Sort(out)
	return out
}

// List returns all locally registered models plus any default/configured aliases whose
// underlying Hugging Face repository is already present in the local hub cache.
func (r *Registry) List() ([]ModelMeta, error) {
	bySpec := make(map[string]ModelMeta)

	// 1. Load persisted metadata JSON files from <cacheDir>/models/*.json.
	metaDir := r.paths.ModelsMetadataDir()
	if entries, err := os.ReadDir(metaDir); err == nil {
		for _, de := range entries {
			if de.IsDir() || !strings.HasSuffix(de.Name(), ".json") {
				continue
			}
			data, err := os.ReadFile(filepath.Join(metaDir, de.Name()))
			if err != nil {
				continue
			}
			var meta ModelMeta
			if json.Unmarshal(data, &meta) != nil || meta.RepoSpec == "" {
				continue
			}
			bySpec[meta.RepoSpec] = meta
		}
	}

	// 2. Auto-discover configured aliases whose repos already exist in the local HF cache.
	r.mu.RLock()
	aliasTargets := make(map[string][]string)
	for alias, spec := range r.aliases {
		aliasTargets[spec] = append(aliasTargets[spec], alias)
	}
	r.mu.RUnlock()

	for spec, aliases := range aliasTargets {
		if _, exists := bySpec[spec]; exists {
			continue
		}
		if meta, ok := probeLocalHubCache(spec, aliases); ok {
			bySpec[spec] = meta
		}
	}

	list := make([]ModelMeta, 0, len(bySpec))
	for _, m := range bySpec {
		list = append(list, m)
	}
	slices.SortFunc(list, func(a, b ModelMeta) int {
		if a.ModifiedAt.After(b.ModifiedAt) {
			return -1
		}
		if a.ModifiedAt.Before(b.ModifiedAt) {
			return 1
		}
		return strings.Compare(a.Name, b.Name)
	})
	return list, nil
}

// Get returns stored or auto-discovered metadata for name.
func (r *Registry) Get(name string) (*ModelMeta, error) {
	spec, _ := r.Resolve(name)
	if spec == "" {
		return nil, fmt.Errorf("empty model name")
	}
	path := r.paths.ModelMetadataPath(spec)
	if data, err := os.ReadFile(path); err == nil {
		var meta ModelMeta
		if err := json.Unmarshal(data, &meta); err == nil && meta.RepoSpec != "" {
			return &meta, nil
		}
	}
	if meta, ok := probeLocalHubCache(spec, r.AliasesFor(spec)); ok {
		return &meta, nil
	}
	return nil, os.ErrNotExist
}

// SaveMeta persists a ModelMeta JSON file under <cacheDir>/models/.
func (r *Registry) SaveMeta(meta ModelMeta) error {
	if meta.RepoSpec == "" {
		return fmt.Errorf("cannot save metadata with empty RepoSpec")
	}
	if meta.Name == "" {
		meta.Name = meta.RepoSpec
	}
	if meta.Digest == "" {
		meta.Digest = shortDigest(meta.RepoSpec)
	}
	if meta.ModifiedAt.IsZero() {
		meta.ModifiedAt = time.Now().UTC()
	}
	if len(meta.Aliases) == 0 {
		meta.Aliases = r.AliasesFor(meta.RepoSpec)
	}

	dir := r.paths.ModelsMetadataDir()
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return fmt.Errorf("creating models metadata dir %q: %w", dir, err)
	}
	data, err := json.MarshalIndent(meta, "", "  ")
	if err != nil {
		return err
	}
	path := r.paths.ModelMetadataPath(meta.RepoSpec)
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, data, 0o644); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

// Pull downloads the required model files (selected GGUF variant + optional companion DFlash
// draft GGUF, or SafeTensors shards + configs + tokenizer) via go-huggingface/hub and records
// per-model metadata under <cacheDir>/models/.
func (r *Registry) Pull(ctx context.Context, name string, onProgress ProgressFunc) (*ModelMeta, error) {
	spec, displayName := r.Resolve(name)
	if spec == "" {
		return nil, fmt.Errorf("model name is required")
	}
	report := func(status string, completed, total int64) {
		if onProgress != nil {
			onProgress(status, completed, total)
		}
	}

	report("pulling manifest", 0, 0)
	repo := hub.New(spec).WithProgressBar(false)
	if err := repo.DownloadInfo(false); err != nil {
		return nil, fmt.Errorf("fetching repo info for %q: %w", spec, err)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	hfModel, err := transformer.LoadModel(repo)
	if err != nil {
		return nil, fmt.Errorf("loading model config for %q: %w", spec, err)
	}

	var filesToFetch []string
	format := "safetensors"
	ggufFile := ""
	draftGGUF := ""

	if hfModel.IsGGUF() {
		format = "gguf"
		ggufFile = hfModel.GGUFFile()
		if ggufFile != "" {
			filesToFetch = append(filesToFetch, ggufFile)
		}
		if drafts := hfModel.DraftGGUFFiles(); len(drafts) > 0 {
			draftGGUF = drafts[0]
			filesToFetch = append(filesToFetch, draftGGUF)
		}
	} else {
		for fileName, iterErr := range repo.IterFileNames() {
			if iterErr != nil {
				return nil, fmt.Errorf("listing files for %q: %w", spec, iterErr)
			}
			if strings.HasSuffix(fileName, ".safetensors") || fileName == "model.safetensors.index.json" {
				filesToFetch = append(filesToFetch, fileName)
			}
		}
	}

	// Include tokenizer and chat template files if present.
	for _, sidecar := range []string{
		"config.json",
		"generation_config.json",
		"tokenizer.json",
		"tokenizer_config.json",
		"tokenizer.model",
		"chat_template.jinja",
		"vocab.json",
		"merges.txt",
		"special_tokens_map.json",
	} {
		if repo.HasFile(sidecar) {
			filesToFetch = append(filesToFetch, sidecar)
		}
	}

	var totalSize int64
	for i, f := range filesToFetch {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		report(fmt.Sprintf("pulling %s (%d/%d)", filepath.Base(f), i+1, len(filesToFetch)), int64(i), int64(len(filesToFetch)))
		localPath, err := repo.DownloadFile(f)
		if err != nil {
			return nil, fmt.Errorf("downloading %s from %q: %w", f, spec, err)
		}
		if info, statErr := os.Stat(localPath); statErr == nil {
			totalSize += info.Size()
		}
	}

	report("verifying model", int64(len(filesToFetch)), int64(len(filesToFetch)))
	meta := BuildMetaFromModel(displayName, spec, r.AliasesFor(spec), hfModel, totalSize, format, ggufFile, draftGGUF)
	if err := r.SaveMeta(meta); err != nil {
		return nil, err
	}
	report("success", 1, 1)
	return &meta, nil
}

// Delete removes per-model metadata, on-disk KV-cache, and the cached hub repository.
func (r *Registry) Delete(name string) error {
	spec, _ := r.Resolve(name)
	if spec == "" {
		return fmt.Errorf("model name is required")
	}
	metaPath := r.paths.ModelMetadataPath(spec)
	if err := os.Remove(metaPath); err != nil && !os.IsNotExist(err) {
		return fmt.Errorf("removing metadata %q: %w", metaPath, err)
	}
	kvDir := r.paths.ModelKVCacheDir(spec)
	if err := os.RemoveAll(filepath.Dir(kvDir)); err != nil && !os.IsNotExist(err) {
		return fmt.Errorf("removing kvcache dir for %q: %w", spec, err)
	}
	repo := hub.New(spec)
	if err := repo.DeleteCache(); err != nil && !os.IsNotExist(err) {
		return fmt.Errorf("deleting hub cache for %q: %w", spec, err)
	}
	return nil
}

// BuildMetaFromModel constructs a ModelMeta from a loaded transformer.Model.
func BuildMetaFromModel(
	displayName, repoSpec string,
	aliases []string,
	m *transformer.Model,
	size int64,
	format, ggufFile, draftGGUF string,
) ModelMeta {
	if displayName == "" {
		displayName = repoSpec
	}
	if len(aliases) > 0 && displayName == repoSpec {
		// Prefer shortest friendly alias if available.
		best := aliases[0]
		for _, a := range aliases[1:] {
			if len(a) > len(best) && strings.Contains(a, ":") {
				best = a
			}
		}
		displayName = best
	}

	arch := m.Config.ModelType
	if arch == "" && len(m.Config.Architectures) > 0 {
		arch = m.Config.Architectures[0]
	}
	quant := inferQuantization(repoSpec, ggufFile, m.Config.TorchDtype)
	return ModelMeta{
		Name:              displayName,
		RepoSpec:          repoSpec,
		Aliases:           aliases,
		GGUFFile:          ggufFile,
		DraftGGUFFile:     draftGGUF,
		Size:              size,
		Digest:            shortDigest(repoSpec + "|" + ggufFile),
		Architecture:      arch,
		Family:            arch,
		Format:            format,
		ParameterSize:     inferParamSize(repoSpec),
		QuantizationLevel: quant,
		ContextLength:     m.Config.MaxPositionEmbeddings,
		ModifiedAt:        time.Now().UTC(),
	}
}

func probeLocalHubCache(spec string, aliases []string) (ModelMeta, bool) {
	provider, repoID, _, variant := hub.ParseRepoSpecWithProvider(spec)
	if provider != hub.ProviderHuggingFace {
		return ModelMeta{}, false
	}
	dirName := "models" + hub.RepoIdSeparator + strings.ReplaceAll(repoID, "/", hub.RepoIdSeparator)
	repoDir := filepath.Join(hub.DefaultCacheDir(), dirName)
	info, err := os.Stat(repoDir)
	if err != nil || !info.IsDir() {
		return ModelMeta{}, false
	}

	// Estimate size from blobs directory without making any network calls.
	var totalSize int64
	blobsDir := filepath.Join(repoDir, "blobs")
	if blobs, err := os.ReadDir(blobsDir); err == nil {
		for _, b := range blobs {
			if bi, err := b.Info(); err == nil && !bi.IsDir() {
				totalSize += bi.Size()
			}
		}
	}

	displayName := spec
	if len(aliases) > 0 {
		// Prefer tagged alias (e.g. "qwen3.5:4b") over bare alias.
		displayName = aliases[0]
		for _, a := range aliases {
			if strings.Contains(a, ":") {
				displayName = a
				break
			}
		}
	}

	format := "safetensors"
	if strings.Contains(strings.ToUpper(repoID), "GGUF") {
		format = "gguf"
	}
	return ModelMeta{
		Name:              displayName,
		RepoSpec:          spec,
		Aliases:           aliases,
		Size:              totalSize,
		Digest:            shortDigest(spec),
		Format:            format,
		ParameterSize:     inferParamSize(spec),
		QuantizationLevel: inferQuantization(spec, variant, ""),
		ModifiedAt:        info.ModTime().UTC(),
	}, true
}

func inferQuantization(repoSpec, ggufFile, torchDType string) string {
	for _, candidate := range []string{ggufFile, repoSpec} {
		upper := strings.ToUpper(candidate)
		for _, tag := range []string{
			"Q4_K_M", "Q4_K_S", "Q4_K", "Q5_K_M", "Q5_K_S", "Q6_K", "Q8_0",
			"Q3_K_M", "Q2_K", "IQ4_NL", "NVFP4", "FP16", "F16", "BF16",
		} {
			if strings.Contains(upper, tag) {
				return tag
			}
		}
	}
	if torchDType != "" {
		return strings.ToUpper(torchDType)
	}
	return ""
}

func inferParamSize(spec string) string {
	upper := strings.ToUpper(spec)
	for _, token := range strings.FieldsFunc(upper, func(r rune) bool {
		return r == '-' || r == '_' || r == '/' || r == ':'
	}) {
		if len(token) >= 2 && (strings.HasSuffix(token, "B") || strings.HasSuffix(token, "M")) {
			head := token[:len(token)-1]
			isNum := true
			for _, c := range head {
				if (c < '0' || c > '9') && c != '.' && c != 'E' {
					isNum = false
					break
				}
			}
			if isNum && len(head) > 0 && head[len(head)-1] >= '0' && head[len(head)-1] <= '9' {
				return token
			}
		}
	}
	return ""
}

func shortDigest(s string) string {
	sum := sha256.Sum256([]byte(s))
	return hex.EncodeToString(sum[:16])
}
