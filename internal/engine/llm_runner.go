// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package engine

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/go-huggingface/hub"
	"github.com/gomlx/go-huggingface/models/transformer"
	"github.com/gomlx/go-huggingface/tokenizers"
	tapi "github.com/gomlx/go-huggingface/tokenizers/api"
	"github.com/gomlx/gomlx/core/graph"
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/gomlx/gomlx/ml/layers"
	"github.com/gomlx/gomlx/ml/layers/attention"
	"github.com/gomlx/gomlx/ml/layers/attention/kvcache"
	"github.com/gomlx/gomlx/ml/model"
	"github.com/gomlx/gomlx/ml/zoo/transformer/dflash"
	"github.com/gomlx/gomlx/ml/zoo/transformer/generate"
	"github.com/gomlx/gomlx/ml/zoo/transformer/generate/draft"
	"github.com/gomlx/gomlx/ml/zoo/transformer/generate/sample"
	"github.com/gomlx/ollame/internal/config"
	"github.com/gomlx/ollame/internal/kvstore"
	"github.com/gomlx/ollame/internal/registry"
)

// Compile-time interface assertions.
var (
	_ ModelRunner   = (*LLMRunner)(nil)
	_ TextGenerator = (*LLMRunner)(nil)
	_ Embedder      = (*LLMRunner)(nil)
)

// LLMRunner runs autoregressive transformer LLMs (and optional sentence embeddings)
// backed by GoMLX's generate.Generator, optional DFlash2 speculative drafting, and
// Ollame's two-tier prefix kvstore.
type LLMRunner struct {
	mu sync.Mutex

	backend     compute.Backend
	backendName string
	store       *model.Store
	hfModel     *transformer.Model
	tokenizer   tokenizers.Tokenizer
	kvCfg           *kvcache.KVCache
	kvOnDevice      *kvcache.OnDeviceOps
	draftKVCfg      *kvcache.KVCache
	draftKVOnDevice *kvcache.OnDeviceOps
	gen             *generate.Generator
	drafter         draft.Drafter
	embedExec       *model.Exec
	kvStore         *kvstore.Store

	meta               registry.ModelMeta
	modelCfg           *config.ModelConfig
	template           ChatTemplate
	rawTemplate        string
	defaultSystem      string
	numCtx             int
	kvFingerprint      string
	draftKVFingerprint string
	stopTokenIDs       []int
	memoryBytes        int64
	loadDuration       time.Duration
}

func loadLLMRunner(
	ctx context.Context,
	backend compute.Backend,
	backendName string,
	paths config.Paths,
	serverCfg *config.ServerConfig,
	modelCfg *config.ModelConfig,
	reg *registry.Registry,
	displayName, repoSpec string,
) (*LLMRunner, error) {
	loadStart := time.Now()
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	repo := hub.New(repoSpec).WithProgressBar(false)
	if err := repo.DownloadInfo(false); err != nil {
		return nil, fmt.Errorf("loading repo metadata for %q: %w", repoSpec, err)
	}

	hfModel, err := transformer.LoadModel(repo)
	if err != nil {
		return nil, fmt.Errorf("loading transformer config for %q: %w", repoSpec, err)
	}

	hfModel.WithCausalMask(true).WithMMap(false).WithOnlyLastTokenLogits(true)
	if modelCfg.DType != "" {
		dt, err := parseFloatDType(modelCfg.DType)
		if err != nil {
			return nil, fmt.Errorf("model %q dtype: %w", displayName, err)
		}
		if dt != dtypes.InvalidDType {
			hfModel.WithDType(dt)
		}
	}
	kvDTypeSetting := strings.TrimSpace(modelCfg.KVDType)
	if kvDTypeSetting == "" {
		kvDTypeSetting = strings.TrimSpace(serverCfg.DefaultKVDType)
	}
	kvDTypeAuto := true
	if kvDTypeSetting != "" {
		dt, err := parseFloatDType(kvDTypeSetting)
		if err != nil {
			return nil, fmt.Errorf("model %q kv_dtype: %w", displayName, err)
		}
		if dt != dtypes.InvalidDType {
			hfModel.WithKVCacheDType(dt)
			kvDTypeAuto = false
		}
	}

	store := model.NewStore()
	store.SetParams(map[string]any{
		layers.ParamQuantizedMatmul: true,
	})
	// Preserve store variables across multiple compiled executors (pos-0 prefill, pos>0 KV-cache
	// resume prefill, decode, logits decode, and optional draft model) when donating weights!
	store.WithKeepUnusedOnDonate(true)

	slog.Info("loading model weights",
		"model", displayName,
		"repo", repoSpec,
		"backend", backend.Name(),
		"gguf", hfModel.GGUFFile(),
	)
	if err := hfModel.LoadStore(backend, store); err != nil {
		return nil, fmt.Errorf("loading weights for %q: %w", repoSpec, err)
	}

	var totalWeightBytes int64
	for v := range store.IterVariables() {
		totalWeightBytes += v.Shape().ByteSize()
	}
	if backend.Name() == "go" && totalWeightBytes > 10<<30 {
		slog.Warn("loading a large model on the CPU 'go' backend — consider GOMLX_BACKEND=cuda",
			"model", displayName,
			"weight_bytes", totalWeightBytes,
		)
	}

	// Optional speculative drafter: self-speculative loop_draft (e.g. Dory2.0) or DFlash / DFlash2.
	var (
		drafter           draft.Drafter
		draftTargetLayers []int
		draftGGUF         string
		useLinearVerify   bool
	)
	draftSetting := strings.TrimSpace(modelCfg.Draft)
	if draftSetting == "" {
		draftSetting = strings.TrimSpace(serverCfg.Draft)
	}
	draftLower := strings.ToLower(draftSetting)
	draftDisabled := draftSetting == "" || draftLower == "none" || draftLower == "off" || draftLower == "false"
	draftAuto := draftLower == "auto" || draftLower == "#auto"
	wantLoopDraft := draftLower == "loop_draft" || draftLower == "loop"

	// Populate KV cache config once to check compute dtype and whether linear-attention layers are present.
	kvCfg := hfModel.KVCacheConfig()
	tm := hfModel.CreateGoMLXModel(store.RootScope())
	if kvDTypeAuto && hfModel.IsGGUF() && tm.DType == dtypes.Float32 {
		// Match Ollama / llama.cpp's default f16 KV cache for Float32-compute (quantized) GGUF models,
		// while preserving native BFloat16/Float16 KV caches on unquantized half-precision models.
		hfModel.WithKVCacheDType(dtypes.Float16)
		tm = hfModel.CreateGoMLXModel(store.RootScope())
		kvCfg = hfModel.KVCacheConfig()
	}
	tm.PopulateKVCacheConfigs()

	// Determine effective context window before configuring drafter initial sequence capacity.
	numCtx := serverCfg.DefaultNumCtx
	if modelCfg.NumCtx > 0 {
		numCtx = modelCfg.NumCtx
	}
	if hfModel.Config.MaxPositionEmbeddings > 0 && numCtx > hfModel.Config.MaxPositionEmbeddings {
		numCtx = hfModel.Config.MaxPositionEmbeddings
	}
	if numCtx < 128 {
		numCtx = 4096
	}

	if !draftDisabled && (wantLoopDraft || (draftAuto && len(hfModel.DraftGGUFFiles()) == 0 && hfModel.CanLoopDraft() && hfModel.NumRecurrentLoops() > 1)) {
		if !hfModel.CanLoopDraft() {
			slog.Warn("loop_draft requested on unsupported model, continuing without drafting",
				"model", displayName, "architecture", hfModel.Config.ModelType, "loops", hfModel.NumRecurrentLoops())
		} else {
			store.WithKeepUnusedOnDonate(true)
			blockSize := 4 // 1 anchor + 3 speculated tokens (NVIDIA's recommended num_speculative_tokens=3)
			if modelCfg.DraftBlock >= 2 {
				blockSize = modelCfg.DraftBlock
			}
			initDraftSeqLen := min(numCtx, 4096)
			ld := hfModel.NewLoopDrafter(store, 1, blockSize).
				WithDonateStore(true).
				WithInitSeqLen(initDraftSeqLen)
			drafter = ld
			useLinearVerify = true
			draftGGUF = fmt.Sprintf("loop_draft(loops=1,block=%d)", blockSize)
			slog.Info("enabled self-speculative loop_draft drafter",
				"model", displayName,
				"draft_loops", 1,
				"target_loops", hfModel.NumRecurrentLoops(),
				"block_size", blockSize,
			)
		}
	} else if !draftDisabled && !kvCfg.HasLinearLayers() && (!draftAuto || len(hfModel.DraftGGUFFiles()) > 0) {
		var (
			dflashModel *transformer.DFlashModel
			dErr        error
		)
		switch {
		case draftAuto:
			dflashModel, dErr = hfModel.LoadDFlash(nil)
		case strings.HasSuffix(draftLower, ".gguf") && !strings.Contains(draftSetting, "/"):
			dflashModel, dErr = hfModel.LoadDFlash(nil, draftSetting)
		default:
			dflashModel, dErr = hfModel.LoadDFlash(hub.New(draftSetting).WithProgressBar(false))
		}
		if dErr != nil {
			slog.Warn("could not load speculative draft model, continuing without drafting",
				"model", displayName, "draft", draftSetting, "error", dErr)
		} else {
			if err := dflashModel.LoadStore(backend, store); err != nil {
				slog.Warn("failed loading draft weights, continuing without drafting",
					"model", displayName, "error", err)
			} else {
				store.WithKeepUnusedOnDonate(true)
				dflashGoMLX := dflashModel.CreateGoMLXModel(hfModel, store)
				blockSize := dflashModel.BlockSize()
				if modelCfg.DraftBlock >= 2 {
					blockSize = modelCfg.DraftBlock
					dflashGoMLX.WithBlockSize(blockSize)
				}
				// Reserve SlidingWindow + blockSize on LocalLayers so multi-token verify never wraps over live tokens.
				hfModel.WithDraftBlockSize(blockSize)
				// Refresh KV cache config with updated local sliding window cap.
				tm = hfModel.CreateGoMLXModel(store.RootScope())
				tm.PopulateKVCacheConfigs()
				kvCfg = hfModel.KVCacheConfig()

				drafter = dflash.NewDrafter(dflashGoMLX).WithDonateStore(true)
				draftTargetLayers = dflashModel.TargetLayerIDs()
				draftGGUF = dflashModel.GGUFFile
				slog.Info("loaded DFlash speculative drafter",
					"model", displayName, "draft", draftGGUF, "block_size", blockSize)
			}
		}
	}

	if int(attention.GlobalLayer) < len(kvCfg.MaxSeqLenPerLayerType) && kvCfg.MaxSeqLenPerLayerType[int(attention.GlobalLayer)] < numCtx {
		kvCfg.MaxSeqLenPerLayerType[int(attention.GlobalLayer)] = numCtx
	}

	finalizeDrafter := func() {
		if f, ok := drafter.(interface{ Finalize() }); ok {
			f.Finalize()
		}
	}

	tok, err := hfModel.GetTokenizer()
	if err != nil {
		finalizeDrafter()
		return nil, fmt.Errorf("loading tokenizer for %q: %w", repoSpec, err)
	}

	rawTmpl, _ := hfModel.ChatTemplate()
	chatTmpl := DetectChatTemplate(tok, rawTmpl)
	stopTokenIDs := chatTmpl.StopTokenIDs(tok)

	defaultSystem := resolveDefaultSystem(modelCfg, hfModel)

	// Build GoMLX generate.Generator wrapping hfModel.
	var gen *generate.Generator
	if drafter != nil && useLinearVerify {
		linearVerifyFn := generate.KVCacheLinearVerifyModelFn(func(
			scope *model.Scope,
			newTokens, position *graph.Node,
			cache kvcache.KVCacheNodes,
			commitIdx *graph.Node,
			onlyLastTokenLogits bool,
		) (*graph.Node, kvcache.KVCacheNodes) {
			logits, _, updatedCache := hfModel.ForwardSpeculative(
				scope, newTokens, position, nil, nil, cache, commitIdx, nil, onlyLastTokenLogits,
			)
			return logits, updatedCache
		})
		gen = generate.New(linearVerifyFn).WithDrafter(drafter)
	} else if drafter != nil {
		hiddenFn := generate.KVCacheHiddenModelFn(func(
			scope *model.Scope,
			newTokens, position *graph.Node,
			cache kvcache.KVCacheNodes,
			onlyLastTokenLogits bool,
		) (*graph.Node, *graph.Node, kvcache.KVCacheNodes) {
			return hfModel.ForwardWithHiddenStates(
				scope, newTokens, position, nil, nil, cache, draftTargetLayers, onlyLastTokenLogits,
			)
		})
		gen = generate.New(hiddenFn).WithDrafter(drafter)
	} else {
		cacheFn := generate.KVCacheModelFn(func(
			scope *model.Scope,
			newTokens, position *graph.Node,
			cache kvcache.KVCacheNodes,
		) (*graph.Node, kvcache.KVCacheNodes) {
			return hfModel.Forward(scope, newTokens, position, nil, nil, cache)
		})
		gen = generate.New(cacheFn)
	}
	gen.WithKVCache(kvCfg, tm.NumKVHeads, tm.HeadDim, tm.DType).
		WithMaxLength(numCtx).
		WithStrategy(sample.StrategyGreedy).
		WithDonateStore(true)
	if len(stopTokenIDs) > 0 {
		gen.WithStopTokens(stopTokenIDs...)
	}

	// Set up per-model three-tier prefix KV-cache store (VRAM → RAM → Disk).
	kvDir := paths.ModelKVCacheDir(repoSpec)
	if serverCfg.KVCacheDir != "" {
		kvDir = filepath.Join(serverCfg.KVCacheDir, config.SanitizeModelName(repoSpec), "kvcache")
	}
	blockSize := serverCfg.KVCacheBlockSize
	if modelCfg.KVCacheBlockSize > 0 {
		blockSize = modelCfg.KVCacheBlockSize
	}
	maxVRAM := serverCfg.KVCacheMaxVRAM
	if modelCfg.KVCacheMaxVRAM != nil {
		maxVRAM = *modelCfg.KVCacheMaxVRAM
	}
	maxMem := serverCfg.KVCacheMaxMemory
	if modelCfg.KVCacheMaxMemory != nil {
		maxMem = *modelCfg.KVCacheMaxMemory
	}
	maxDisk := serverCfg.KVCacheMaxDisk
	if modelCfg.KVCacheMaxDisk != nil {
		maxDisk = *modelCfg.KVCacheMaxDisk
	}
	var (
		kvOnDevice         *kvcache.OnDeviceOps
		draftKVCfg         *kvcache.KVCache
		draftKVOnDevice    *kvcache.OnDeviceOps
		draftKVFingerprint string
		kvs                *kvstore.Store
	)
	// History-buffered linear states (HistorySlots > 1 for speculative loop_draft) track a
	// dynamic commit slot across verify rounds that kvstore prefix restore does not yet compact,
	// so skip prefix kvstore when useLinearVerify is active on hybrid linear-attention models.
	if !(useLinearVerify && kvCfg.HasLinearLayers()) {
		kvOnDevice = kvcache.NewOnDeviceOps(backend, kvCfg)
		if dflashDrafter, ok := drafter.(*dflash.Drafter); ok {
			draftKVCfg = dflashDrafter.KVCacheConfig()
			draftKVOnDevice = kvcache.NewOnDeviceOps(backend, draftKVCfg)
			dm := dflashDrafter.Model()
			draftKVFingerprint = fmt.Sprintf("v1|draft=%s|dtype=%s|kvdtype=%s|blk=%d|sw=%d",
				draftGGUF, dm.DType, draftKVCfg.EffectiveDType(dm.DType), dm.BlockSize, dm.SlidingWindow)
		}
		kvs, err = kvstore.New(kvstore.Options{
			Dir:              kvDir,
			BlockSize:        blockSize,
			MaxVRAMBytes:     maxVRAM,
			MaxMemoryBytes:   maxMem,
			MaxDiskBytes:     maxDisk,
			OnDeviceOps:      kvOnDevice,
			DraftOnDeviceOps: draftKVOnDevice,
		})
		if err != nil {
			if draftKVOnDevice != nil {
				draftKVOnDevice.Finalize()
			}
			if kvOnDevice != nil {
				kvOnDevice.Finalize()
			}
			gen.Finalize()
			finalizeDrafter()
			return nil, fmt.Errorf("initializing kvstore for %q: %w", displayName, err)
		}
	}

	format := "safetensors"
	if hfModel.IsGGUF() {
		format = "gguf"
	}
	meta := registry.BuildMetaFromModel(
		displayName, repoSpec, reg.AliasesFor(repoSpec), hfModel,
		totalWeightBytes, format, hfModel.GGUFFile(), draftGGUF,
	)
	_ = reg.SaveMeta(meta)

	kvFingerprint := fmt.Sprintf("v1|repo=%s|gguf=%s|dtype=%s|kvdtype=%s|ctx=%d",
		repoSpec, hfModel.GGUFFile(), tm.DType, kvCfg.EffectiveDType(tm.DType), numCtx)

	loadDur := time.Since(loadStart)
	slog.Info("model ready",
		"model", displayName,
		"backend", backend.Description(),
		"template", chatTmpl.Name,
		"num_ctx", numCtx,
		"kv_dtype", kvCfg.EffectiveDType(tm.DType),
		"load_time", loadDur.Round(time.Millisecond),
	)

	return &LLMRunner{
		backend:            backend,
		backendName:        backendName,
		store:              store,
		hfModel:            hfModel,
		tokenizer:          tok,
		kvCfg:              kvCfg,
		kvOnDevice:         kvOnDevice,
		draftKVCfg:         draftKVCfg,
		draftKVOnDevice:    draftKVOnDevice,
		gen:                gen,
		drafter:            drafter,
		kvStore:            kvs,
		meta:               meta,
		modelCfg:           modelCfg,
		template:           chatTmpl,
		rawTemplate:        rawTmpl,
		defaultSystem:      defaultSystem,
		numCtx:             numCtx,
		kvFingerprint:      kvFingerprint,
		draftKVFingerprint: draftKVFingerprint,
		stopTokenIDs:       stopTokenIDs,
		memoryBytes:        totalWeightBytes,
		loadDuration:       loadDur,
	}, nil
}

func resolveDefaultSystem(mc *config.ModelConfig, hfModel *transformer.Model) string {
	if mc != nil && mc.SystemSet {
		if mc.System != "#auto" {
			return mc.System
		}
	}
	prompt, err := hfModel.DefaultSystemPrompt(tokenizers.DefaultSystemPromptOptions{Date: time.Now()})
	if err != nil {
		if !errors.Is(err, tokenizers.ErrNoChatTemplate) {
			slog.Debug("could not extract default system prompt", "error", err)
		}
		return ""
	}
	return prompt
}

func (r *LLMRunner) Kind() ModelKind          { return KindLLM }
func (r *LLMRunner) Meta() registry.ModelMeta { return r.meta }
func (r *LLMRunner) BackendName() string      { return r.backendName }
func (r *LLMRunner) MemoryBytes() int64       { return r.memoryBytes }

func (r *LLMRunner) ShowInfo() ShowInfo {
	caps := []string{"completion"}
	if r.template.SupportsThinking {
		caps = append(caps, "thinking")
	}
	info := map[string]any{
		"general.architecture":      r.meta.Architecture,
		"general.file_type":         r.meta.QuantizationLevel,
		"llm.context_length":        r.numCtx,
		"llm.block_count":           r.hfModel.Config.NumHiddenLayers,
		"llm.embedding_length":      r.hfModel.Config.HiddenSize,
		"llm.attention.head_count":  r.hfModel.Config.NumAttentionHeads,
		"llm.attention.head_count_kv": r.hfModel.Config.NumKeyValueHeads,
		"ollame.repo_spec":          r.meta.RepoSpec,
		"ollame.backend":            r.backend.Description(),
		"ollame.chat_template_kind": r.template.Name,
		"ollame.kv_cache_sliceable": r.kvCfg.IsSliceable(1),
	}
	if r.drafter != nil {
		info["ollame.draft_model"] = r.meta.DraftGGUFFile
		info["ollame.draft_block_size"] = r.drafter.BlockSize()
	}
	tmpl := r.rawTemplate
	if tmpl == "" {
		tmpl = r.template.Name
	}
	return ShowInfo{
		Meta:         r.meta,
		Template:     tmpl,
		System:       r.defaultSystem,
		Capabilities: caps,
		ModelInfo:    info,
	}
}

func (r *LLMRunner) KVCacheStats() *kvstore.Stats {
	if r.kvStore == nil {
		return nil
	}
	st := r.kvStore.Stats()
	return &st
}

func (r *LLMRunner) ClearKVCache() error {
	if r.kvStore == nil {
		return nil
	}
	return r.kvStore.Clear()
}

func (r *LLMRunner) Close() {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.gen != nil {
		r.gen.Finalize()
		r.gen = nil
	}
	if r.drafter != nil {
		if f, ok := r.drafter.(interface{ Finalize() }); ok {
			f.Finalize()
		}
		r.drafter = nil
	}
	if r.embedExec != nil {
		r.embedExec.Finalize()
		r.embedExec = nil
	}
	if r.kvStore != nil {
		r.kvStore.Close()
		r.kvStore = nil
	}
	if r.draftKVOnDevice != nil {
		r.draftKVOnDevice.Finalize()
		r.draftKVOnDevice = nil
	}
	if r.kvOnDevice != nil {
		r.kvOnDevice.Finalize()
		r.kvOnDevice = nil
	}
	if r.store != nil {
		r.store.Finalize()
		r.store = nil
	}
}

func (r *LLMRunner) Generate(ctx context.Context, params GenerateParams, onChunk func(StreamChunk) bool) (*GenerationStats, error) {
	var formatted string
	if params.Raw {
		formatted = params.Prompt
	} else {
		sys := r.defaultSystem
		if params.System != "" {
			sys = params.System
		}
		think := params.Think
		if think == nil && r.modelCfg != nil {
			think = r.modelCfg.Think
		}
		formatted = r.template.FormatSinglePrompt(sys, params.Prompt, think)
	}
	return r.runPrompt(ctx, formatted, params.Raw, params.Think, params.Options, onChunk)
}

func (r *LLMRunner) Chat(ctx context.Context, params ChatParams, onChunk func(StreamChunk) bool) (*GenerationStats, error) {
	think := params.Think
	if think == nil && r.modelCfg != nil {
		think = r.modelCfg.Think
	}
	formatted := r.template.FormatChat(params.Messages, r.defaultSystem, think)
	return r.runPrompt(ctx, formatted, false, think, params.Options, onChunk)
}

func (r *LLMRunner) runPrompt(
	ctx context.Context,
	formattedPrompt string,
	raw bool,
	think *bool,
	rtOpts RuntimeOptions,
	onChunk func(StreamChunk) bool,
) (*GenerationStats, error) {
	r.mu.Lock()
	defer r.mu.Unlock()

	if r.gen == nil {
		return nil, fmt.Errorf("model %q is closed", r.meta.Name)
	}

	totalStart := time.Now()
	promptIDs := r.encodePrompt(formattedPrompt, raw)
	if len(promptIDs) == 0 {
		return nil, fmt.Errorf("prompt tokenized to 0 tokens")
	}

	effectiveCtx := r.numCtx
	if rtOpts.NumCtx != nil && *rtOpts.NumCtx > 0 && *rtOpts.NumCtx < effectiveCtx {
		effectiveCtx = *rtOpts.NumCtx
	}
	if len(promptIDs) >= effectiveCtx {
		// Truncate leading tokens to leave room for at least 1 generated token (matching Ollama).
		keep := max(effectiveCtx-1, 1)
		promptIDs = promptIDs[len(promptIDs)-keep:]
	}

	maxNew := effectiveCtx - len(promptIDs)
	if rtOpts.NumPredict != nil && *rtOpts.NumPredict > 0 && *rtOpts.NumPredict < maxNew {
		maxNew = *rtOpts.NumPredict
	}

	// Look up reusable prefix in three-tier KV-cache (VRAM → RAM → Disk), including
	// decoupled restoration of speculative DFlash/DFlash2 drafter KV-cache when compatible.
	var (
		initKV       kvcache.KVCacheTensors
		initPos      int
		initDraftKV  kvcache.KVCacheTensors
		initDraftPos int
		hitTier      kvstore.HitTier
		lookupErr    error
	)
	targetSeqLen := effectiveCtx
	if targetSeqLen > 4096 {
		targetSeqLen = len(promptIDs) + 16
	}
	if r.kvStore != nil {
		var draftReq *kvstore.DraftLookupRequest
		if kvd, ok := r.drafter.(draft.KVCacheDrafter); ok && r.draftKVCfg != nil {
			draftReq = &kvstore.DraftLookupRequest{
				KVCache:      r.draftKVCfg,
				Fingerprint:  r.draftKVFingerprint,
				TargetSeqLen: kvd.TargetSeqLen(targetSeqLen),
				MaxGapTokens: r.drafter.BlockSize(),
			}
		}
		var lookupRes kvstore.LookupResult
		lookupRes, lookupErr = r.kvStore.LookupWithDraft(r.kvCfg, r.kvFingerprint, promptIDs, targetSeqLen, draftReq)
		if lookupErr != nil {
			slog.Warn("kvstore lookup error, falling back to full prefill", "error", lookupErr)
			initKV = nil
			initPos = 0
			initDraftKV = nil
			initDraftPos = 0
			hitTier = kvstore.HitNone
		} else {
			initKV = lookupRes.TargetKV
			initPos = lookupRes.PrefixLen
			initDraftKV = lookupRes.DraftKV
			initDraftPos = lookupRes.DraftContextLen
			hitTier = lookupRes.Tier
			slog.Debug("kvstore lookup",
				"model", r.meta.Name,
				"prompt_tokens", len(promptIDs),
				"cached_prefix", initPos,
				"cached_draft_prefix", initDraftPos,
				"tier", hitTier,
			)
		}
	}

	decodeOpts := r.buildDecodeOptions(effectiveCtx, maxNew, rtOpts)
	decodeOpts.InitialKVCache = initKV
	decodeOpts.InitialPosition = initPos
	decodeOpts.InitialDraftKVCache = initDraftKV
	decodeOpts.InitialDraftPosition = initDraftPos

	var (
		capturedDraftKV  kvcache.KVCacheTensors
		capturedDraftLen int
	)
	defer func() {
		for _, t := range capturedDraftKV {
			if t != nil {
				t.FinalizeAll()
			}
		}
	}()
	if r.kvStore != nil {
		if r.drafter != nil && r.draftKVCfg != nil {
			decodeOpts.OnFinalDraftKVCache = func(committedTokens []int32, draftKV kvcache.KVCacheTensors) bool {
				for _, t := range capturedDraftKV {
					if t != nil {
						t.FinalizeAll()
					}
				}
				capturedDraftKV = draftKV
				capturedDraftLen = len(committedTokens)
				return true
			}
		}
		// Transfer ownership of the final live on-device KV caches (target + optional DFlash2 draft)
		// directly into Tier 1 (VRAM) without copying to host or blocking on disk I/O.
		decodeOpts.OnFinalKVCache = func(committedTokens []int32, kv kvcache.KVCacheTensors) bool {
			draftKV := capturedDraftKV
			draftLen := capturedDraftLen
			capturedDraftKV = nil
			capturedDraftLen = 0
			var draftMeta *kvstore.DraftMeta
			if kvd, ok := r.drafter.(draft.KVCacheDrafter); ok && r.draftKVCfg != nil && len(draftKV) > 0 && draftLen > 0 {
				draftMeta = &kvstore.DraftMeta{
					KVCache:       r.draftKVCfg,
					Fingerprint:   r.draftKVFingerprint,
					ContextLen:    draftLen,
					Sliceable:     kvd.IsSliceable(draftLen),
					CompactSeqLen: kvd.CompactSeqLen(draftLen),
				}
			}
			accepted := r.kvStore.PutOwnedOnDeviceWithDraft(r.kvCfg, r.kvFingerprint, committedTokens, kv, draftMeta, draftKV)
			if !accepted {
				for _, t := range draftKV {
					if t != nil {
						t.FinalizeAll()
					}
				}
			}
			return accepted
		}
		// Only enable mid-prefill chunking on long uncached prompts (> 2048 tokens) so short/medium
		// prompts run in a single fast Const(0) FlashAttention pass without reading weights multiple times.
		uncachedLen := len(promptIDs) - initPos
		chunkThreshold := max(2048, r.kvStore.BlockSize()*4)
		if uncachedLen > chunkThreshold {
			decodeOpts.PrefillChunkSize = r.kvStore.BlockSize()
			decodeOpts.OnKVCacheCheckpoint = func(committedTokens []int32, kv kvcache.KVCacheTensors) {
				if err := r.kvStore.Put(r.kvCfg, r.kvFingerprint, committedTokens, kv); err != nil {
					slog.Warn("kvstore checkpoint put failed", "model", r.meta.Name, "tokens", len(committedTokens), "error", err)
				}
			}
		}
	}

	// Streaming pipeline: token ID -> StreamDecoder -> StopBuffer -> ThinkParser -> onChunk.
	stopSet := make(map[int]bool, len(r.stopTokenIDs))
	for _, id := range r.stopTokenIDs {
		stopSet[id] = true
	}
	decoder := NewStreamDecoder(r.tokenizer)
	stopBuf := NewStopBuffer(rtOpts.Stop)
	var thinkParser *ThinkParser
	if !raw && r.template.SupportsThinking && (think == nil || *think) {
		thinkParser = NewThinkParser(r.template.ThinkOpenTag, r.template.ThinkCloseTag)
	}

	stoppedByString := false
	emitText := func(delta string) bool {
		if delta == "" {
			return true
		}
		var content, thinking string
		if thinkParser != nil {
			content, thinking = thinkParser.Push(delta)
		} else {
			content = delta
		}
		if (content != "" || thinking != "") && onChunk != nil {
			return onChunk(StreamChunk{Content: content, Thinking: thinking})
		}
		return true
	}

	decodeOpts.OnToken = func(tok int) bool {
		if stopSet[tok] {
			return false
		}
		textDelta := decoder.Push(tok)
		if textDelta == "" {
			return true
		}
		safe, hitStop := stopBuf.Push(textDelta)
		if !emitText(safe) {
			return false
		}
		if hitStop {
			stoppedByString = true
			return false
		}
		return true
	}

	res, err := r.gen.Generate(ctx, r.backend, r.store.RootScope(), promptIDs, decodeOpts)
	if err != nil {
		return nil, fmt.Errorf("generating with %q: %w", r.meta.Name, err)
	}

	// Flush remaining buffered UTF-8 / stop-buffer / think-parser bytes.
	if !stoppedByString && !res.Cancelled {
		tail := decoder.Flush()
		if tail != "" {
			safe, hitStop := stopBuf.Push(tail)
			emitText(safe)
			if hitStop {
				stoppedByString = true
			}
		}
		if !stoppedByString {
			if rem := stopBuf.Flush(); rem != "" {
				emitText(rem)
			}
		}
		if thinkParser != nil {
			c, th := thinkParser.Flush()
			if (c != "" || th != "") && onChunk != nil {
				onChunk(StreamChunk{Content: c, Thinking: th})
			}
		}
	}

	doneReason := "length"
	switch {
	case res.StoppedOnEOS || stoppedByString:
		doneReason = "stop"
	case res.Cancelled:
		doneReason = "cancelled"
	}

	return &GenerationStats{
		PromptEvalCount:    res.PromptTokens - res.CachedPromptTokens,
		CachedPromptTokens: res.CachedPromptTokens,
		PromptEvalDuration: res.PrefillDuration,
		EvalCount:          res.GeneratedTokens,
		EvalDuration:       res.DecodeDuration,
		TotalDuration:      time.Since(totalStart),
		DoneReason:         doneReason,
		KVCacheHitTier:     hitTier,
		DraftAccepted:      res.DraftStats.TokensAccepted,
		DraftProposed:      res.DraftStats.TokensProposed,
	}, nil
}

func (r *LLMRunner) encodePrompt(text string, raw bool) []int32 {
	// Avoid duplicating BOS when the chat template already prepended an explicit BOS token.
	addSpecial := raw || r.template.BOSPrefix == ""
	_ = r.tokenizer.With(tapi.EncodeOptions{AddSpecialTokens: addSpecial})
	ids := r.tokenizer.Encode(text)
	_ = r.tokenizer.With(tapi.EncodeOptions{AddSpecialTokens: true})

	// Some models (e.g. Gemma 4) require a leading BOS token for raw completions, but their
	// tokenizer.json TemplateProcessing post_processor does not insert one automatically.
	// Prepend BOSPrefix's token ID when raw=true and the encoded sequence does not already start with it.
	if raw && r.template.BOSPrefix != "" {
		if ttid, ok := r.tokenizer.(tokenIDLookup); ok {
			if bosID, ok := ttid.TokenToID(r.template.BOSPrefix); ok {
				if len(ids) == 0 || ids[0] != bosID {
					ids = append([]int{bosID}, ids...)
				}
			}
		}
	}

	out := make([]int32, len(ids))
	for i, id := range ids {
		out[i] = int32(id)
	}
	return out
}

func (r *LLMRunner) buildDecodeOptions(effectiveCtx, maxNew int, rt RuntimeOptions) *generate.DecodeOptions {
	opts := &generate.DecodeOptions{
		MaxLength:    effectiveCtx,
		MaxNewTokens: maxNew,
	}

	// Start with per-model config defaults, then overlay per-request RuntimeOptions.
	if r.modelCfg != nil {
		if r.modelCfg.Temperature != nil {
			t := *r.modelCfg.Temperature
			opts.Temperature = &t
		}
		if r.modelCfg.TopK != nil {
			k := *r.modelCfg.TopK
			opts.TopK = &k
		}
		if r.modelCfg.TopP != nil {
			p := *r.modelCfg.TopP
			opts.TopP = &p
		}
		if r.modelCfg.MinP != nil {
			opts.MinP = *r.modelCfg.MinP
		}
		if r.modelCfg.RepeatPenalty != nil {
			opts.RepeatPenalty = *r.modelCfg.RepeatPenalty
		}
	}

	if rt.Temperature != nil {
		t := float32(*rt.Temperature)
		opts.Temperature = &t
	}
	if rt.TopK != nil {
		k := *rt.TopK
		opts.TopK = &k
	}
	if rt.TopP != nil {
		p := float32(*rt.TopP)
		opts.TopP = &p
	}
	if rt.MinP != nil {
		opts.MinP = float32(*rt.MinP)
	}
	if rt.RepeatPenalty != nil {
		opts.RepeatPenalty = float32(*rt.RepeatPenalty)
	}
	if rt.RepeatLastN != nil {
		opts.RepeatLastN = *rt.RepeatLastN
	}
	if rt.Seed != nil {
		s := uint64(*rt.Seed)
		opts.Seed = &s
	}

	// Resolve strategy from temperature/top-p/top-k when not explicitly greedy.
	if opts.Temperature != nil {
		if *opts.Temperature <= 0 {
			s := sample.StrategyGreedy
			opts.Strategy = &s
		} else if opts.TopP != nil && *opts.TopP > 0 && *opts.TopP < 1.0 {
			s := sample.StrategyTopP
			opts.Strategy = &s
		} else if opts.TopK != nil && *opts.TopK > 0 {
			s := sample.StrategyTopK
			opts.Strategy = &s
		} else {
			s := sample.StrategyTemperature
			opts.Strategy = &s
		}
	}
	return opts
}

// Embed computes dense sentence embeddings for each input string (supporting /api/embed).
func (r *LLMRunner) Embed(ctx context.Context, inputs []string) ([][]float32, error) {
	r.mu.Lock()
	defer r.mu.Unlock()

	if r.store == nil {
		return nil, fmt.Errorf("model %q is closed", r.meta.Name)
	}
	if r.embedExec == nil {
		exec, err := r.hfModel.SingleSentenceEmbeddingExec(r.backend, r.store.RootScope())
		if err != nil {
			return nil, fmt.Errorf("creating embedding executor for %q: %w", r.meta.Name, err)
		}
		r.embedExec = exec
	}

	results := make([][]float32, len(inputs))
	for i, text := range inputs {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		ids := r.tokenizer.Encode(text)
		if len(ids) == 0 {
			ids = []int{0}
		}
		i32 := make([]int32, len(ids))
		for j, id := range ids {
			i32[j] = int32(id)
		}
		tokT := tensors.FromFlatDataAndDimensions(i32, 1, len(i32))
		seqLenT := tensors.FromValue([]int32{int32(len(i32))})
		outs, err := r.embedExec.Call(tokT, seqLenT)
		tokT.FinalizeAll()
		seqLenT.FinalizeAll()
		if err != nil {
			return nil, fmt.Errorf("embedding input %d: %w", i, err)
		}
		vec, err := tensors.CopyFlatData[float32](outs[0])
		outs[0].FinalizeAll()
		if err != nil {
			return nil, err
		}
		results[i] = vec
	}
	return results, nil
}

func parseFloatDType(s string) (dtypes.DType, error) {
	switch strings.ToLower(strings.TrimSpace(s)) {
	case "", "auto":
		return dtypes.InvalidDType, nil
	case "f32", "fp32", "float32":
		return dtypes.Float32, nil
	case "f16", "fp16", "float16":
		return dtypes.Float16, nil
	case "bf16", "bfloat16":
		return dtypes.BFloat16, nil
	default:
		return dtypes.InvalidDType, fmt.Errorf("unsupported dtype %q (expected f32, f16, or bf16)", s)
	}
}
