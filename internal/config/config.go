// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

// Package config resolves platform-appropriate configuration and cache directories for Ollame
// and loads server-wide (server.conf) and per-model (<model>.conf) user configurations.
package config

import (
	"bufio"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"
)

const (
	// DefaultHost is the default HTTP listen address (same port as Ollama).
	DefaultHost = "127.0.0.1:11434"

	// DefaultKeepAlive is the default idle timeout before an inactive model is unloaded.
	DefaultKeepAlive = 5 * time.Minute

	// DefaultMaxLoadedModels caps how many models remain resident in memory/VRAM at once.
	DefaultMaxLoadedModels = 1

	// DefaultNumCtx is the default maximum context window (prompt + generated tokens).
	DefaultNumCtx = 4096

	// DefaultKVCacheBlockSize is the token chunk size N used for rolling KV-cache block hashes.
	DefaultKVCacheBlockSize = 512

	// DefaultKVCacheMaxVRAM is the default on-device VRAM budget for Tier 1 of the prefix KV-cache (512 MiB).
	DefaultKVCacheMaxVRAM = 512 << 20

	// DefaultKVCacheMaxMemory is the default host RAM budget for Tier 2 of the prefix KV-cache (2 GiB).
	DefaultKVCacheMaxMemory = 2 << 30

	// DefaultKVCacheMaxDisk is the default on-disk budget for Tier 3 of the prefix KV-cache (16 GiB).
	DefaultKVCacheMaxDisk = 16 << 30
)

// DefaultAliases maps short, friendly model names to canonical Hugging Face / ModelScope repo specs.
// Users can override or extend these in server.conf under the [aliases] section.
func DefaultAliases() map[string]string {
	return map[string]string{
		"qwen3.5":          "ggml-org/Qwen3.5-4B-GGUF:Q4_K_M",
		"qwen3.5:4b":       "ggml-org/Qwen3.5-4B-GGUF:Q4_K_M",
		"muse-glimmer":     "meta-models/Muse-Glimmer-1.5-30B-GGUF",
		"muse-glimmer:30b": "meta-models/Muse-Glimmer-1.5-30B-GGUF",
	}
}

// Paths computes platform-specific configuration and cache paths for Ollame.
type Paths struct {
	ConfigDir string
	CacheDir  string
}

// DefaultPaths returns platform-appropriate config and cache directories.
//
// Resolution order for ConfigDir:
//  1. $OLLAME_CONFIG_DIR
//  2. $XDG_CONFIG_HOME/ollame
//  3. os.UserConfigDir()/ollame (~/.config/ollame on Linux, ~/Library/Application Support/ollame on macOS, %AppData%\ollame on Windows)
//
// Resolution order for CacheDir:
//  1. $OLLAME_CACHE_DIR
//  2. $XDG_CACHE_HOME/ollame
//  3. os.UserCacheDir()/ollame (~/.cache/ollame on Linux, ~/Library/Caches/ollame on macOS, %LocalAppData%\ollame on Windows)
func DefaultPaths() Paths {
	return Paths{
		ConfigDir: resolveDir("OLLAME_CONFIG_DIR", "XDG_CONFIG_HOME", os.UserConfigDir, ".config"),
		CacheDir:  resolveDir("OLLAME_CACHE_DIR", "XDG_CACHE_HOME", os.UserCacheDir, ".cache"),
	}
}

func resolveDir(envOverride, xdgEnv string, stdFn func() (string, error), homeFallback string) string {
	if v := strings.TrimSpace(os.Getenv(envOverride)); v != "" {
		return expandTilde(v)
	}
	if v := strings.TrimSpace(os.Getenv(xdgEnv)); v != "" {
		return filepath.Join(expandTilde(v), "ollame")
	}
	if base, err := stdFn(); err == nil && base != "" {
		return filepath.Join(base, "ollame")
	}
	home, _ := os.UserHomeDir()
	return filepath.Join(home, homeFallback, "ollame")
}

func expandTilde(p string) string {
	if p == "~" || strings.HasPrefix(p, "~/") || strings.HasPrefix(p, `~\`) {
		if home, err := os.UserHomeDir(); err == nil && home != "" {
			return filepath.Join(home, p[1:])
		}
	}
	return p
}

// ServerConfigPath returns the path to server.conf.
func (p Paths) ServerConfigPath() string {
	return filepath.Join(p.ConfigDir, "server.conf")
}

// ModelConfigPath returns the path to <sanitized-model>.conf inside ConfigDir.
func (p Paths) ModelConfigPath(modelName string) string {
	return filepath.Join(p.ConfigDir, SanitizeModelName(modelName)+".conf")
}

// ModelsMetadataDir returns the directory storing per-model JSON metadata files.
func (p Paths) ModelsMetadataDir() string {
	return filepath.Join(p.CacheDir, "models")
}

// ModelMetadataPath returns the JSON metadata path for a given canonical model spec.
func (p Paths) ModelMetadataPath(modelKey string) string {
	return filepath.Join(p.ModelsMetadataDir(), SanitizeModelName(modelKey)+".json")
}

// ModelKVCacheDir returns the on-disk KV-cache directory for a given model:
// <CacheDir>/<sanitized-model>/kvcache.
func (p Paths) ModelKVCacheDir(modelKey string) string {
	return filepath.Join(p.CacheDir, SanitizeModelName(modelKey), "kvcache")
}

// SanitizeModelName turns a model alias or repo spec (e.g. "ggml-org/Qwen3.5-4B-GGUF:Q4_K_M")
// into a safe single path component ("ggml-org--Qwen3.5-4B-GGUF--Q4_K_M").
func SanitizeModelName(name string) string {
	name = strings.TrimSpace(name)
	if name == "" {
		return "unknown"
	}
	var sb strings.Builder
	sb.Grow(len(name) + 8)
	for _, r := range name {
		switch {
		case (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9') || r == '.' || r == '-' || r == '_':
			sb.WriteRune(r)
		case r == '/' || r == ':' || r == '@' || r == '\\':
			sb.WriteString("--")
		default:
			sb.WriteByte('_')
		}
	}
	out := sb.String()
	// Prevent dot-only or traversal names.
	out = strings.ReplaceAll(out, "..", "__")
	out = strings.Trim(out, ".")
	if out == "" {
		return "unknown"
	}
	return out
}

// ServerConfig holds global settings loaded from server.conf and environment variables.
type ServerConfig struct {
	Host             string
	Backend          string
	KeepAlive        time.Duration
	MaxLoadedModels  int
	DefaultNumCtx    int
	DefaultKVDType   string
	Draft            string
	KVCacheBlockSize int
	KVCacheMaxVRAM   int64
	KVCacheMaxMemory int64
	KVCacheMaxDisk   int64
	KVCacheDir       string
	Aliases          map[string]string
}

// DefaultServerConfig returns a ServerConfig populated with sensible defaults and env overrides.
func DefaultServerConfig() *ServerConfig {
	host := DefaultHost
	if v := strings.TrimSpace(os.Getenv("OLLAMA_HOST")); v != "" {
		host = v
	}
	if v := strings.TrimSpace(os.Getenv("OLLAME_HOST")); v != "" {
		host = v
	}
	backend := "auto"
	if v := strings.TrimSpace(os.Getenv("GOMLX_BACKEND")); v != "" {
		backend = v
	}
	kvDType := "auto"
	if v := strings.TrimSpace(os.Getenv("OLLAMA_KV_CACHE_TYPE")); v != "" {
		kvDType = v
	}
	if v := strings.TrimSpace(os.Getenv("OLLAME_KV_CACHE_TYPE")); v != "" {
		kvDType = v
	}
	return &ServerConfig{
		Host:             host,
		Backend:          backend,
		KeepAlive:        DefaultKeepAlive,
		MaxLoadedModels:  DefaultMaxLoadedModels,
		DefaultNumCtx:    DefaultNumCtx,
		DefaultKVDType:   kvDType,
		Draft:            "auto",
		KVCacheBlockSize: DefaultKVCacheBlockSize,
		KVCacheMaxVRAM:   DefaultKVCacheMaxVRAM,
		KVCacheMaxMemory: DefaultKVCacheMaxMemory,
		KVCacheMaxDisk:   DefaultKVCacheMaxDisk,
		Aliases:          DefaultAliases(),
	}
}

// LoadServerConfig loads <paths.ConfigDir>/server.conf (if present) on top of DefaultServerConfig.
// Missing files are not an error.
func LoadServerConfig(paths Paths) (*ServerConfig, error) {
	cfg := DefaultServerConfig()
	filePath := paths.ServerConfigPath()
	kv, sections, err := parseConfFile(filePath)
	if err != nil {
		if os.IsNotExist(err) {
			return cfg, nil
		}
		return nil, fmt.Errorf("loading %s: %w", filePath, err)
	}

	// Environment variables explicitly set (non-empty) take precedence over server.conf for host, backend & kv_dtype.
	envHostSet := strings.TrimSpace(os.Getenv("OLLAME_HOST")) != "" ||
		strings.TrimSpace(os.Getenv("OLLAMA_HOST")) != ""
	envBackendSet := strings.TrimSpace(os.Getenv("GOMLX_BACKEND")) != ""
	envKVDTypeSet := strings.TrimSpace(os.Getenv("OLLAME_KV_CACHE_TYPE")) != "" ||
		strings.TrimSpace(os.Getenv("OLLAMA_KV_CACHE_TYPE")) != ""

	for k, v := range kv {
		switch strings.ToLower(k) {
		case "host", "addr":
			if !envHostSet && v != "" {
				cfg.Host = v
			}
		case "backend":
			if !envBackendSet && v != "" {
				cfg.Backend = v
			}
		case "keep_alive":
			d, err := ParseDuration(v)
			if err != nil {
				return nil, fmt.Errorf("%s: invalid keep_alive %q: %w", filePath, v, err)
			}
			cfg.KeepAlive = d
		case "max_loaded_models":
			n, err := strconv.Atoi(v)
			if err != nil || n < 1 {
				return nil, fmt.Errorf("%s: invalid max_loaded_models %q", filePath, v)
			}
			cfg.MaxLoadedModels = n
		case "default_num_ctx", "num_ctx":
			n, err := strconv.Atoi(v)
			if err != nil || n < 64 {
				return nil, fmt.Errorf("%s: invalid %s %q", filePath, k, v)
			}
			cfg.DefaultNumCtx = n
		case "default_kv_dtype", "kv_dtype":
			if !envKVDTypeSet && v != "" {
				cfg.DefaultKVDType = v
			}
		case "draft":
			cfg.Draft = v
		case "kv_cache_block_size":
			n, err := strconv.Atoi(v)
			if err != nil || n < 16 {
				return nil, fmt.Errorf("%s: invalid kv_cache_block_size %q", filePath, v)
			}
			cfg.KVCacheBlockSize = n
		case "kv_cache_max_vram":
			b, err := ParseByteSize(v)
			if err != nil {
				return nil, fmt.Errorf("%s: invalid kv_cache_max_vram %q: %w", filePath, v, err)
			}
			cfg.KVCacheMaxVRAM = b
		case "kv_cache_max_memory":
			b, err := ParseByteSize(v)
			if err != nil {
				return nil, fmt.Errorf("%s: invalid kv_cache_max_memory %q: %w", filePath, v, err)
			}
			cfg.KVCacheMaxMemory = b
		case "kv_cache_max_disk":
			b, err := ParseByteSize(v)
			if err != nil {
				return nil, fmt.Errorf("%s: invalid kv_cache_max_disk %q: %w", filePath, v, err)
			}
			cfg.KVCacheMaxDisk = b
		case "kv_cache_dir":
			if v != "" {
				cfg.KVCacheDir = expandTilde(v)
			}
		}
	}

	if aliasSec, ok := sections["aliases"]; ok {
		maps.Copy(cfg.Aliases, aliasSec)
	}
	return cfg, nil
}

// ModelConfig holds optional per-model overrides loaded from <configDir>/<model>.conf.
type ModelConfig struct {
	Backend          string
	DType            string
	KVDType          string
	NumCtx           int
	Temperature      *float32
	TopK             *int
	TopP             *float32
	MinP             *float32
	RepeatPenalty    *float32
	System           string
	SystemSet        bool
	Draft            string
	DraftBlock       int
	Think            *bool
	KeepAlive        *time.Duration
	KVCacheBlockSize int
	KVCacheMaxVRAM   *int64
	KVCacheMaxMemory *int64
	KVCacheMaxDisk   *int64
}

// LoadModelConfig loads the first matching per-model config file among candidateNames
// (for example, an alias like "qwen3.5:4b" followed by the canonical repo spec).
// Missing files return an empty ModelConfig without error.
func LoadModelConfig(paths Paths, candidateNames ...string) (*ModelConfig, error) {
	cfg := &ModelConfig{System: "#auto"}
	seen := make(map[string]struct{}, len(candidateNames))
	for _, name := range candidateNames {
		if strings.TrimSpace(name) == "" {
			continue
		}
		filePath := paths.ModelConfigPath(name)
		if _, dup := seen[filePath]; dup {
			continue
		}
		seen[filePath] = struct{}{}

		kv, _, err := parseConfFile(filePath)
		if err != nil {
			if os.IsNotExist(err) {
				continue
			}
			return nil, fmt.Errorf("loading %s: %w", filePath, err)
		}
		if err := applyModelKV(cfg, kv, filePath); err != nil {
			return nil, err
		}
		return cfg, nil
	}
	return cfg, nil
}

func applyModelKV(cfg *ModelConfig, kv map[string]string, filePath string) error {
	for k, v := range kv {
		switch strings.ToLower(k) {
		case "backend":
			cfg.Backend = v
		case "dtype":
			cfg.DType = v
		case "kv_dtype":
			cfg.KVDType = v
		case "num_ctx":
			n, err := strconv.Atoi(v)
			if err != nil || n < 64 {
				return fmt.Errorf("%s: invalid num_ctx %q", filePath, v)
			}
			cfg.NumCtx = n
		case "temperature":
			f, err := strconv.ParseFloat(v, 32)
			if err != nil {
				return fmt.Errorf("%s: invalid temperature %q: %w", filePath, v, err)
			}
			f32 := float32(f)
			cfg.Temperature = &f32
		case "top_k":
			n, err := strconv.Atoi(v)
			if err != nil {
				return fmt.Errorf("%s: invalid top_k %q: %w", filePath, v, err)
			}
			cfg.TopK = &n
		case "top_p":
			f, err := strconv.ParseFloat(v, 32)
			if err != nil {
				return fmt.Errorf("%s: invalid top_p %q: %w", filePath, v, err)
			}
			f32 := float32(f)
			cfg.TopP = &f32
		case "min_p":
			f, err := strconv.ParseFloat(v, 32)
			if err != nil {
				return fmt.Errorf("%s: invalid min_p %q: %w", filePath, v, err)
			}
			f32 := float32(f)
			cfg.MinP = &f32
		case "repeat_penalty":
			f, err := strconv.ParseFloat(v, 32)
			if err != nil {
				return fmt.Errorf("%s: invalid repeat_penalty %q: %w", filePath, v, err)
			}
			f32 := float32(f)
			cfg.RepeatPenalty = &f32
		case "system", "system_prompt":
			cfg.System = v
			cfg.SystemSet = true
		case "draft":
			cfg.Draft = v
		case "draft_block":
			n, err := strconv.Atoi(v)
			if err != nil {
				return fmt.Errorf("%s: invalid draft_block %q: %w", filePath, v, err)
			}
			cfg.DraftBlock = n
		case "think":
			b, err := strconv.ParseBool(v)
			if err != nil {
				return fmt.Errorf("%s: invalid think %q: %w", filePath, v, err)
			}
			cfg.Think = &b
		case "keep_alive":
			d, err := ParseDuration(v)
			if err != nil {
				return fmt.Errorf("%s: invalid keep_alive %q: %w", filePath, v, err)
			}
			cfg.KeepAlive = &d
		case "kv_cache_block_size":
			n, err := strconv.Atoi(v)
			if err != nil || n < 16 {
				return fmt.Errorf("%s: invalid kv_cache_block_size %q", filePath, v)
			}
			cfg.KVCacheBlockSize = n
		case "kv_cache_max_vram":
			b, err := ParseByteSize(v)
			if err != nil {
				return fmt.Errorf("%s: invalid kv_cache_max_vram %q: %w", filePath, v, err)
			}
			cfg.KVCacheMaxVRAM = &b
		case "kv_cache_max_memory":
			b, err := ParseByteSize(v)
			if err != nil {
				return fmt.Errorf("%s: invalid kv_cache_max_memory %q: %w", filePath, v, err)
			}
			cfg.KVCacheMaxMemory = &b
		case "kv_cache_max_disk":
			b, err := ParseByteSize(v)
			if err != nil {
				return fmt.Errorf("%s: invalid kv_cache_max_disk %q: %w", filePath, v, err)
			}
			cfg.KVCacheMaxDisk = &b
		}
	}
	return nil
}

// ParseDuration parses Ollama-style duration strings such as "5m", "30s", "0", "-1" (never unload),
// or plain integer seconds like "300".
func ParseDuration(s string) (time.Duration, error) {
	s = strings.TrimSpace(s)
	if s == "" {
		return 0, fmt.Errorf("empty duration")
	}
	if secs, err := strconv.ParseInt(s, 10, 64); err == nil {
		if secs < 0 {
			return -1, nil
		}
		return time.Duration(secs) * time.Second, nil
	}
	d, err := time.ParseDuration(s)
	if err != nil {
		return 0, err
	}
	return d, nil
}

// ParseByteSize parses human-readable byte sizes such as "0", "512MiB", "2GiB", "16GB", "4G", "1024".
func ParseByteSize(s string) (int64, error) {
	raw := strings.TrimSpace(s)
	if raw == "" {
		return 0, fmt.Errorf("empty byte size")
	}
	upper := strings.ToUpper(raw)
	if upper == "0" || upper == "OFF" || upper == "NONE" {
		return 0, nil
	}

	type unit struct {
		suffix string
		mult   int64
	}
	units := []unit{
		{"TIB", 1 << 40}, {"TB", 1_000_000_000_000}, {"T", 1 << 40},
		{"GIB", 1 << 30}, {"GB", 1_000_000_000}, {"G", 1 << 30},
		{"MIB", 1 << 20}, {"MB", 1_000_000}, {"M", 1 << 20},
		{"KIB", 1 << 10}, {"KB", 1_000}, {"K", 1 << 10},
		{"B", 1},
	}
	for _, u := range units {
		if strings.HasSuffix(upper, u.suffix) {
			numStr := strings.TrimSpace(raw[:len(raw)-len(u.suffix)])
			f, err := strconv.ParseFloat(numStr, 64)
			if err != nil || f < 0 {
				return 0, fmt.Errorf("invalid byte size %q", s)
			}
			return int64(f * float64(u.mult)), nil
		}
	}
	n, err := strconv.ParseInt(raw, 10, 64)
	if err != nil || n < 0 {
		return 0, fmt.Errorf("invalid byte size %q", s)
	}
	return n, nil
}

// parseConfFile parses a simple INI-like key = value config file with optional [section] headers
// and '#' or ';' line comments.
func parseConfFile(filePath string) (map[string]string, map[string]map[string]string, error) {
	f, err := os.Open(filePath)
	if err != nil {
		return nil, nil, err
	}
	defer f.Close()

	root := make(map[string]string)
	sections := make(map[string]map[string]string)
	currentSection := ""

	scanner := bufio.NewScanner(f)
	lineNum := 0
	for scanner.Scan() {
		lineNum++
		line := strings.TrimSpace(scanner.Text())
		if line == "" || strings.HasPrefix(line, "#") || strings.HasPrefix(line, ";") {
			continue
		}
		if strings.HasPrefix(line, "[") && strings.HasSuffix(line, "]") {
			currentSection = strings.ToLower(strings.TrimSpace(line[1 : len(line)-1]))
			if _, ok := sections[currentSection]; !ok {
				sections[currentSection] = make(map[string]string)
			}
			continue
		}
		key, val, ok := strings.Cut(line, "=")
		if !ok {
			return nil, nil, fmt.Errorf("line %d: expected 'key = value', got %q", lineNum, line)
		}
		key = strings.TrimSpace(key)
		val = stripInlineCommentAndQuotes(strings.TrimSpace(val))
		if currentSection == "" {
			root[key] = val
		} else {
			sections[currentSection][key] = val
		}
	}
	if err := scanner.Err(); err != nil {
		return nil, nil, err
	}
	return root, sections, nil
}

func stripInlineCommentAndQuotes(v string) string {
	if len(v) >= 2 && ((v[0] == '"' && v[len(v)-1] == '"') || (v[0] == '\'' && v[len(v)-1] == '\'')) {
		if unq, err := strconv.Unquote(v); err == nil {
			return unq
		}
		return v[1 : len(v)-1]
	}
	if idx := strings.Index(v, " #"); idx >= 0 {
		v = strings.TrimSpace(v[:idx])
	}
	return v
}
