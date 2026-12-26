// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package kvstore

import (
	"bufio"
	"encoding/binary"
	"io"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/gomlx/compute"
	_ "github.com/gomlx/compute/gobackend"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/gomlx/gomlx/ml/layers/attention"
	"github.com/gomlx/gomlx/ml/layers/attention/kvcache"
)

func makeTestKVCache(linear bool) (*kvcache.KVCache, kvcache.KVCacheTensors) {
	cfg := kvcache.NewKVCache().
		WithLayout(attention.LayoutBSHD).
		WithSinkPositions(0).
		WithMaxSeqLenPerLayerType([]int{1024, 64}).
		WithMinSeqLenPerLayerType([]int{8, 8})
	if linear {
		cfg.WithOrderedScopes([]string{"/layer_0/linear_attn", "/layer_1/self_attn"}).
			WithLayerTypes(map[string]attention.LayerType{
				"/layer_0/linear_attn": attention.LinearLayer,
				"/layer_1/self_attn":   attention.GlobalLayer,
			}).
			WithLinearStateConfig(kvcache.LinearStateConfig{
				ConvDim:        8,
				ConvKernelSize: 4,
				NumVHeads:      2,
				KeyHeadDim:     4,
				ValueHeadDim:   4,
			})
	} else {
		cfg.WithOrderedScopes([]string{"/layer_0/self_attn"}).
			WithLayerTypes(map[string]attention.LayerType{
				"/layer_0/self_attn": attention.GlobalLayer,
			})
	}
	kv := cfg.InitializeTensors(1, 2, 4, dtypes.Float32, 32)
	keyPath := "/layer_0/self_attn" + kvcache.KeySuffix
	if linear {
		keyPath = "/layer_1/self_attn" + kvcache.KeySuffix
	}
	_ = kv[keyPath].MutableFlatData(func(flatAny any) {
		flat := flatAny.([]float32)
		for s := range 32 {
			for i := range 8 {
				flat[s*8+i] = float32(s*10 + i)
			}
		}
	})
	return cfg, kv
}

func TestStoreThreeTierVRAMRAMDisk(t *testing.T) {
	backend, err := compute.NewWithConfig("go")
	if err != nil {
		t.Fatal(err)
	}
	defer backend.Finalize()

	dir := t.TempDir()
	cfg, kv := makeTestKVCache(false)
	defer finalizeTensors(kv)

	ops := kvcache.NewOnDeviceOps(backend, cfg)
	if ops == nil {
		t.Fatal("expected non-nil OnDeviceOps for go backend")
	}
	defer ops.Finalize()

	// Compacted 10-token entry = 2 * 10 * 2 * 4 * 4 = 640 bytes.
	// Allow 1 entry in VRAM (700 bytes), multiple in RAM (1 MiB), and disk persistence (4 MiB).
	store, err := New(Options{
		Dir:             dir,
		BlockSize:       4,
		MinPrefixTokens: 1,
		MaxVRAMBytes:    700,
		MaxMemoryBytes:  1 << 20,
		MaxDiskBytes:    4 << 20,
		OnDeviceOps:     ops,
	})
	if err != nil {
		t.Fatal(err)
	}

	fp := "model=three-tier|dtype=f32"
	tokensA := []int32{10, 20, 30, 40, 50, 60, 70, 80, 90, 100}
	if err := store.Put(cfg, fp, tokensA, kv); err != nil {
		t.Fatalf("Put(A) failed: %v", err)
	}

	// 1. Tier-1 (VRAM) hit with on-device slicing & padding to targetSeqLen=16!
	promptA := []int32{10, 20, 30, 40, 50, 60, 70, 999, 888}
	gotKV, prefixLen, tier, err := store.LookupForInference(cfg, fp, promptA, 16)
	if err != nil {
		t.Fatalf("LookupForInference(A) failed: %v", err)
	}
	if tier != HitVRAM || prefixLen != 7 {
		t.Fatalf("got (tier=%q, prefixLen=%d), want (vram, 7)", tier, prefixLen)
	}
	kTensor := gotKV["/layer_0/self_attn"+kvcache.KeySuffix]
	if gotSeq := kTensor.Shape().Dimensions[1]; gotSeq != 16 {
		t.Fatalf("expected on-device padded seqLen=16, got %d", gotSeq)
	}
	kVals, err := tensors.CopyFlatData[float32](kTensor)
	finalizeTensors(gotKV)
	if err != nil {
		t.Fatal(err)
	}
	if kVals[6*8] != 60 {
		t.Fatalf("unexpected slot6 value after on-device slice+pad: got %v, want 60", kVals[6*8])
	}

	// 2. Inserting a second 10-token entry evicts A from Tier-1 VRAM and demotes A to Tier-2 RAM!
	tokensB := []int32{1, 2, 3, 4, 5, 6, 7, 8, 9, 11}
	ownedKV, err := ops.Clone(kv)
	if err != nil {
		t.Fatal(err)
	}
	if !store.PutOwnedOnDevice(cfg, fp, tokensB, ownedKV) {
		t.Fatal("expected PutOwnedOnDevice to accept ownership")
	}

	stats := store.Stats()
	if stats.VRAMEntries != 1 || stats.MemoryEntries != 1 {
		t.Fatalf("expected 1 VRAM + 1 RAM entry after demotion, got %+v", stats)
	}

	// B hits Tier-1 VRAM, while demoted A hits Tier-2 RAM!
	kvB, pB, tierB, err := store.LookupForInference(cfg, fp, []int32{1, 2, 3, 4, 5, 6, 777}, 16)
	if err != nil {
		t.Fatal(err)
	}
	finalizeTensors(kvB)
	if tierB != HitVRAM || pB != 6 {
		t.Fatalf("B: got (tier=%q, prefixLen=%d), want (vram, 6)", tierB, pB)
	}

	kvA, pA, tierA, err := store.LookupForInference(cfg, fp, promptA, 16)
	if err != nil {
		t.Fatal(err)
	}
	finalizeTensors(kvA)
	if tierA != HitMemory || pA != 7 {
		t.Fatalf("demoted A: got (tier=%q, prefixLen=%d), want (memory, 7)", tierA, pA)
	}

	// 3. Close flushes Tier-1 & async disk writes; reopened store serves both A & B from Tier-3 Disk!
	store.Close()

	reopened, err := New(Options{
		Dir:             dir,
		BlockSize:       4,
		MinPrefixTokens: 1,
		MaxVRAMBytes:    700,
		MaxMemoryBytes:  1 << 20,
		MaxDiskBytes:    4 << 20,
		OnDeviceOps:     ops,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer reopened.Close()

	diskKV, diskPrefix, diskTier, err := reopened.Lookup(cfg, fp, promptA)
	if err != nil {
		t.Fatalf("Disk Lookup failed: %v", err)
	}
	finalizeTensors(diskKV)
	if diskTier != HitDisk || diskPrefix != 7 {
		t.Fatalf("reopened A: got (tier=%q, prefixLen=%d), want (disk, 7)", diskTier, diskPrefix)
	}

	// Second lookup hits promoted Tier-2 RAM.
	ramKV, _, tier2, err := reopened.Lookup(cfg, fp, promptA)
	if err != nil {
		t.Fatal(err)
	}
	finalizeTensors(ramKV)
	if tier2 != HitMemory {
		t.Fatalf("expected promoted hit in memory, got %q", tier2)
	}
}

func TestStoreMinPrefixThreshold(t *testing.T) {
	dir := t.TempDir()
	cfg, kv := makeTestKVCache(false)
	defer finalizeTensors(kv)

	store, err := New(Options{
		Dir:             dir,
		BlockSize:       4,
		MinPrefixTokens: 6,
		MaxMemoryBytes:  1 << 20,
		MaxDiskBytes:    0,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()

	fp := "model=thresh"
	if err := store.Put(cfg, fp, []int32{1, 2, 3, 4, 5, 6, 7, 8}, kv); err != nil {
		t.Fatal(err)
	}

	// 3 matching tokens (< MinPrefixTokens=6) must miss!
	gotKV, prefix, tier, err := store.Lookup(cfg, fp, []int32{1, 2, 3, 99, 98, 97, 96})
	if err != nil {
		t.Fatal(err)
	}
	if gotKV != nil || prefix != 0 || tier != HitNone {
		t.Fatalf("expected miss below MinPrefixTokens, got (tier=%q, prefix=%d)", tier, prefix)
	}

	// 6 matching tokens (>= MinPrefixTokens=6) must hit!
	gotKV, prefix, tier, err = store.Lookup(cfg, fp, []int32{1, 2, 3, 4, 5, 6, 99})
	if err != nil {
		t.Fatal(err)
	}
	finalizeTensors(gotKV)
	if tier != HitMemory || prefix != 6 {
		t.Fatalf("expected hit at prefix=6, got (tier=%q, prefix=%d)", tier, prefix)
	}
}

func TestStoreNonSliceableCheckpoints(t *testing.T) {
	dir := t.TempDir()
	cfg, kv := makeTestKVCache(true)
	defer finalizeTensors(kv)

	store, err := New(Options{
		Dir:             dir,
		BlockSize:       4,
		MinPrefixTokens: 1,
		MaxMemoryBytes:  1 << 20,
		MaxDiskBytes:    4 << 20,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()

	fp := "model=qwen35"
	full := []int32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}
	for _, n := range []int{4, 8, 10} {
		if err := store.Put(cfg, fp, full[:n], kv); err != nil {
			t.Fatalf("Put(%d) failed: %v", n, err)
		}
	}

	gotKV, prefixLen, tier, err := store.Lookup(cfg, fp, []int32{1, 2, 3, 4, 5, 6, 7, 8, 9, 99})
	if err != nil {
		t.Fatal(err)
	}
	finalizeTensors(gotKV)
	if tier != HitMemory || prefixLen != 8 {
		t.Fatalf("got (tier=%q, prefixLen=%d), want (memory, 8)", tier, prefixLen)
	}

	gotKV2, prefixLen2, _, err := store.Lookup(cfg, fp, []int32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12})
	if err != nil {
		t.Fatal(err)
	}
	finalizeTensors(gotKV2)
	if prefixLen2 != 10 {
		t.Fatalf("got prefixLen=%d, want 10", prefixLen2)
	}
}

func TestStoreLRUEviction(t *testing.T) {
	dir := t.TempDir()
	cfg, kv := makeTestKVCache(false)
	defer finalizeTensors(kv)

	store, err := New(Options{
		Dir:             dir,
		BlockSize:       4,
		MinPrefixTokens: 1,
		MaxMemoryBytes:  300, // fits only 1 entry in RAM
		MaxDiskBytes:    0,   // RAM only
	})
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()

	fp := "model=evict"
	if err := store.Put(cfg, fp, []int32{1, 2, 3, 4}, kv); err != nil {
		t.Fatal(err)
	}
	if err := store.Put(cfg, fp, []int32{5, 6, 7, 8}, kv); err != nil {
		t.Fatal(err)
	}

	stats := store.Stats()
	if stats.MemoryEntries != 1 {
		t.Fatalf("expected 1 entry in RAM after eviction, got %d", stats.MemoryEntries)
	}
	_, p1, _, _ := store.Lookup(cfg, fp, []int32{1, 2, 3, 4, 99})
	if p1 != 0 {
		t.Fatalf("expected evicted entry [1,2,3,4] to miss, got prefix=%d", p1)
	}
	gotKV, p2, _, _ := store.Lookup(cfg, fp, []int32{5, 6, 7, 8, 99})
	finalizeTensors(gotKV)
	if p2 != 4 {
		t.Fatalf("expected [5,6,7,8] to hit, got prefix=%d", p2)
	}
}

func makeTestDraftKVCache(slidingWindow, blockSize int) (*kvcache.KVCache, kvcache.KVCacheTensors) {
	cfg := kvcache.NewKVCache().
		WithLayout(attention.LayoutBSHD).
		WithSinkPositions(0).
		WithOrderedScopes([]string{"/dflash/layer_0/self_attn"})
	seqLen := 32
	if slidingWindow > 0 {
		totalCap := slidingWindow + 2*blockSize
		cfg.WithLayerTypes(map[string]attention.LayerType{
			"/dflash/layer_0/self_attn": attention.LocalLayer,
		}).WithMaxSeqLenPerLayerType([]int{1024, totalCap}).
			WithMinSeqLenPerLayerType([]int{8, 8})
		seqLen = totalCap
	} else {
		cfg.WithLayerTypes(map[string]attention.LayerType{
			"/dflash/layer_0/self_attn": attention.GlobalLayer,
		}).WithMaxSeqLenPerLayerType([]int{1024, 64}).
			WithMinSeqLenPerLayerType([]int{8, 8})
	}
	kv := cfg.InitializeTensors(1, 1, 4, dtypes.Float32, seqLen)
	keyPath := "/dflash/layer_0/self_attn" + kvcache.KeySuffix
	_ = kv[keyPath].MutableFlatData(func(flatAny any) {
		flat := flatAny.([]float32)
		for s := range seqLen {
			for i := range 4 {
				flat[s*4+i] = float32(1000 + s*10 + i)
			}
		}
	})
	return cfg, kv
}

func TestStoreDraftThreeTierVRAMRAMDisk(t *testing.T) {
	backend, err := compute.NewWithConfig("go")
	if err != nil {
		t.Fatal(err)
	}
	defer backend.Finalize()

	dir := t.TempDir()
	targetCfg, targetKV := makeTestKVCache(false)
	defer finalizeTensors(targetKV)
	draftCfg, draftKV := makeTestDraftKVCache(0, 4)
	defer finalizeTensors(draftKV)

	targetOps := kvcache.NewOnDeviceOps(backend, targetCfg)
	defer targetOps.Finalize()
	draftOps := kvcache.NewOnDeviceOps(backend, draftCfg)
	defer draftOps.Finalize()

	// Target 10 tokens = 640 bytes; draft 10 tokens = 2 * 10 * 1 * 4 * 4 = 320 bytes; total = 960 bytes.
	// Set MaxVRAMBytes = 1000 so 1 combined entry fits in VRAM and inserting a 2nd demotes the 1st to RAM.
	store, err := New(Options{
		Dir:              dir,
		BlockSize:        4,
		MinPrefixTokens:  1,
		MaxVRAMBytes:     1000,
		MaxMemoryBytes:   1 << 20,
		MaxDiskBytes:     4 << 20,
		OnDeviceOps:      targetOps,
		DraftOnDeviceOps: draftOps,
	})
	if err != nil {
		t.Fatal(err)
	}

	fp := "model=muse-30b"
	draftFp := "draft=dflash2|blk=4|sw=0"
	tokensA := []int32{10, 20, 30, 40, 50, 60, 70, 80, 90, 100}
	dmA := &DraftMeta{
		KVCache:       draftCfg,
		Fingerprint:   draftFp,
		ContextLen:    10,
		Sliceable:     true,
		CompactSeqLen: 10,
	}
	if err := store.PutWithDraft(targetCfg, fp, tokensA, targetKV, dmA, draftKV); err != nil {
		t.Fatalf("PutWithDraft(A) failed: %v", err)
	}

	draftReq := &DraftLookupRequest{
		KVCache:      draftCfg,
		Fingerprint:  draftFp,
		TargetSeqLen: 20,
		MaxGapTokens: 4,
	}
	promptA := []int32{10, 20, 30, 40, 50, 60, 70, 999}

	checkHit := func(label string, res LookupResult, wantTier HitTier, wantPrefix int) {
		t.Helper()
		defer finalizeTensors(res.TargetKV)
		defer finalizeTensors(res.DraftKV)
		if res.Tier != wantTier || res.PrefixLen != wantPrefix {
			t.Fatalf("%s: got (tier=%q, prefix=%d), want (%q, %d)", label, res.Tier, res.PrefixLen, wantTier, wantPrefix)
		}
		if res.DraftKV == nil || res.DraftContextLen != wantPrefix {
			t.Fatalf("%s: expected restored DraftKV at contextLen=%d, got len=%d nil=%v", label, wantPrefix, res.DraftContextLen, res.DraftKV == nil)
		}
		dk := res.DraftKV["/dflash/layer_0/self_attn"+kvcache.KeySuffix]
		if gotSeq := dk.Shape().Dimensions[1]; gotSeq < 20 {
			t.Fatalf("%s: expected draft padded seqLen >= 20, got %d", label, gotSeq)
		}
		vals, err := tensors.CopyFlatData[float32](dk)
		if err != nil {
			t.Fatal(err)
		}
		if vals[6*4] != 1060 {
			t.Fatalf("%s: unexpected draft slot6 value: got %v, want 1060", label, vals[6*4])
		}
	}

	// 1. Tier-1 (VRAM) hit restores both target & draft on-device.
	resVRAM, err := store.LookupWithDraft(targetCfg, fp, promptA, 16, draftReq)
	if err != nil {
		t.Fatal(err)
	}
	checkHit("VRAM", resVRAM, HitVRAM, 7)

	// 2. Insert entry B via PutOwnedOnDeviceWithDraft -> evicts A from VRAM and demotes A (target + draft) to RAM!
	tokensB := []int32{1, 2, 3, 4, 5, 6, 7, 8, 9, 11}
	ownedTarget, err := targetOps.Clone(targetKV)
	if err != nil {
		t.Fatal(err)
	}
	ownedDraft, err := draftOps.Clone(draftKV)
	if err != nil {
		finalizeTensors(ownedTarget)
		t.Fatal(err)
	}
	if !store.PutOwnedOnDeviceWithDraft(targetCfg, fp, tokensB, ownedTarget, dmA, ownedDraft) {
		t.Fatal("expected PutOwnedOnDeviceWithDraft to accept ownership")
	}

	resRAM, err := store.LookupWithDraft(targetCfg, fp, promptA, 16, draftReq)
	if err != nil {
		t.Fatal(err)
	}
	checkHit("RAM", resRAM, HitMemory, 7)

	// 3. Close flushes disk; reopened store restores both target & draft from Tier-3 Disk and promotes to RAM!
	store.Close()

	reopened, err := New(Options{
		Dir:              dir,
		BlockSize:        4,
		MinPrefixTokens:  1,
		MaxVRAMBytes:     1000,
		MaxMemoryBytes:   1 << 20,
		MaxDiskBytes:     4 << 20,
		OnDeviceOps:      targetOps,
		DraftOnDeviceOps: draftOps,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer reopened.Close()

	resDisk, err := reopened.LookupWithDraft(targetCfg, fp, promptA, 16, draftReq)
	if err != nil {
		t.Fatal(err)
	}
	checkHit("Disk", resDisk, HitDisk, 7)

	resPromoted, err := reopened.LookupWithDraft(targetCfg, fp, promptA, 16, draftReq)
	if err != nil {
		t.Fatal(err)
	}
	checkHit("PromotedRAM", resPromoted, HitMemory, 7)
}

// TestStoreDraftSlidingWindowRewindPreservesTarget verifies decoupled target/draft restoration
// (guarding against ollama/ollama#20517): when a sliding-window draft KV cache has wrapped and
// cannot be sliced back to a shorter prefix, the target prefix KV cache MUST still be restored
// while only the draft KV cache is skipped. Conversely, exact matches (including multi-turn
// alignment across the small trailing verify gap <= MaxGapTokens) restore both target and draft.
func TestStoreDraftSlidingWindowRewindPreservesTarget(t *testing.T) {
	backend, err := compute.NewWithConfig("go")
	if err != nil {
		t.Fatal(err)
	}
	defer backend.Finalize()

	dir := t.TempDir()
	targetCfg, targetKV := makeTestKVCache(false)
	defer finalizeTensors(targetKV)
	const (
		slidingWin = 8
		blockSize  = 4
		totalCap   = slidingWin + 2*blockSize // 16
		ctxCap     = slidingWin + blockSize   // 12
	)
	draftCfg, draftKV := makeTestDraftKVCache(slidingWin, blockSize)
	defer finalizeTensors(draftKV)

	targetOps := kvcache.NewOnDeviceOps(backend, targetCfg)
	defer targetOps.Finalize()
	draftOps := kvcache.NewOnDeviceOps(backend, draftCfg)
	defer draftOps.Finalize()

	fp := "model=muse-sw"
	draftFp := "draft=dflash2|blk=4|sw=8"
	// Target committed 20 tokens (sliceable); draft reached 18 tokens (> slidingWin=8 -> wrapped, NOT sliceable!).
	tokens := make([]int32, 20)
	for i := range tokens {
		tokens[i] = int32(100 + i)
	}
	dm := &DraftMeta{
		KVCache:       draftCfg,
		Fingerprint:   draftFp,
		ContextLen:    18,
		Sliceable:     false,  // wrapped past SlidingWindow=8
		CompactSeqLen: ctxCap, // keep full 12-slot ring buffer, strip 4-slot ephemeral tail
	}
	draftReq := &DraftLookupRequest{
		KVCache:      draftCfg,
		Fingerprint:  draftFp,
		TargetSeqLen: totalCap,
		MaxGapTokens: blockSize,
	}

	// Verify behavior across Tier 1 (VRAM), Tier 2 (RAM), and Tier 3 (Disk).
	tiers := []struct {
		name      string
		setup     func(t *testing.T) *Store
		wantTier  HitTier
	}{
		{
			name: "VRAM",
			setup: func(t *testing.T) *Store {
				st, err := New(Options{
					BlockSize:        4,
					MinPrefixTokens:  1,
					MaxVRAMBytes:     1 << 20,
					MaxMemoryBytes:   1 << 20,
					OnDeviceOps:      targetOps,
					DraftOnDeviceOps: draftOps,
				})
				if err != nil {
					t.Fatal(err)
				}
				if err := st.PutWithDraft(targetCfg, fp, tokens, targetKV, dm, draftKV); err != nil {
					t.Fatal(err)
				}
				return st
			},
			wantTier: HitVRAM,
		},
		{
			name: "RAM",
			setup: func(t *testing.T) *Store {
				st, err := New(Options{
					BlockSize:       4,
					MinPrefixTokens: 1,
					MaxVRAMBytes:    0,
					MaxMemoryBytes:  1 << 20,
				})
				if err != nil {
					t.Fatal(err)
				}
				if err := st.PutWithDraft(targetCfg, fp, tokens, targetKV, dm, draftKV); err != nil {
					t.Fatal(err)
				}
				return st
			},
			wantTier: HitMemory,
		},
		{
			name: "Disk",
			setup: func(t *testing.T) *Store {
				subDir := filepath.Join(dir, "disk_tier")
				st1, err := New(Options{
					Dir:             subDir,
					BlockSize:       4,
					MinPrefixTokens: 1,
					MaxMemoryBytes:  1 << 20,
					MaxDiskBytes:    4 << 20,
				})
				if err != nil {
					t.Fatal(err)
				}
				if err := st1.PutWithDraft(targetCfg, fp, tokens, targetKV, dm, draftKV); err != nil {
					t.Fatal(err)
				}
				st1.Close()

				st2, err := New(Options{
					Dir:              subDir,
					BlockSize:        4,
					MinPrefixTokens:  1,
					MaxMemoryBytes:   0, // force every lookup from Disk
					MaxDiskBytes:     4 << 20,
					OnDeviceOps:      targetOps,
					DraftOnDeviceOps: draftOps,
				})
				if err != nil {
					t.Fatal(err)
				}
				return st2
			},
			wantTier: HitDisk,
		},
	}

	for _, tc := range tiers {
		t.Run(tc.name, func(t *testing.T) {
			st := tc.setup(t)
			defer st.Close()

			// 1. Rewind past wrapped draft sliding window (match 14 < draftContextLen=18):
			//    Target MUST still restore at prefixLen=14; ONLY DraftKV is skipped!
			rewindPrompt := append(append([]int32(nil), tokens[:14]...), 999, 998)
			resRewind, err := st.LookupWithDraft(targetCfg, fp, rewindPrompt, 32, draftReq)
			if err != nil {
				t.Fatalf("rewind lookup failed: %v", err)
			}
			defer finalizeTensors(resRewind.TargetKV)
			defer finalizeTensors(resRewind.DraftKV)
			if resRewind.Tier != tc.wantTier || resRewind.PrefixLen != 14 || resRewind.TargetKV == nil {
				t.Fatalf("rewind: expected target hit at (tier=%q, prefix=14), got (tier=%q, prefix=%d, nilTarget=%v)",
					tc.wantTier, resRewind.Tier, resRewind.PrefixLen, resRewind.TargetKV == nil)
			}
			if resRewind.DraftKV != nil || resRewind.DraftContextLen != 0 {
				t.Fatalf("rewind: expected DraftKV skipped on wrapped rewind, got len=%d nil=%v",
					resRewind.DraftContextLen, resRewind.DraftKV == nil)
			}

			// 2. Multi-turn continuation matching all 20 tokens + new user message:
			//    Trailing gap (20 - 18 = 2 <= MaxGapTokens=4) aligns target prefix to 18 so BOTH
			//    target AND wrapped draft restore cleanly at exact contextLen=18!
			contPrompt := append(append([]int32(nil), tokens...), 500, 501, 502)
			resExact, err := st.LookupWithDraft(targetCfg, fp, contPrompt, 32, draftReq)
			if err != nil {
				t.Fatalf("continuation lookup failed: %v", err)
			}
			defer finalizeTensors(resExact.TargetKV)
			defer finalizeTensors(resExact.DraftKV)
			if resExact.Tier != tc.wantTier || resExact.PrefixLen != 18 || resExact.TargetKV == nil {
				t.Fatalf("continuation: expected aligned hit at (tier=%q, prefix=18), got (tier=%q, prefix=%d)",
					tc.wantTier, resExact.Tier, resExact.PrefixLen)
			}
			if resExact.DraftKV == nil || resExact.DraftContextLen != 18 {
				t.Fatalf("continuation: expected exact post-wrap DraftKV restore at 18, got len=%d nil=%v",
					resExact.DraftContextLen, resExact.DraftKV == nil)
			}
			dk := resExact.DraftKV["/dflash/layer_0/self_attn"+kvcache.KeySuffix]
			if gotSeq := dk.Shape().Dimensions[1]; gotSeq != totalCap {
				t.Fatalf("continuation: expected draft padded to totalCap=%d, got %d", totalCap, gotSeq)
			}

			// 3. Draft fingerprint mismatch: target still hits at full 20, only draft is skipped.
			badDraftReq := *draftReq
			badDraftReq.Fingerprint = "draft=different-model"
			resMismatch, err := st.LookupWithDraft(targetCfg, fp, contPrompt, 32, &badDraftReq)
			if err != nil {
				t.Fatal(err)
			}
			defer finalizeTensors(resMismatch.TargetKV)
			defer finalizeTensors(resMismatch.DraftKV)
			if resMismatch.PrefixLen != 20 || resMismatch.TargetKV == nil {
				t.Fatalf("mismatch: expected full target hit at 20, got prefix=%d", resMismatch.PrefixLen)
			}
			if resMismatch.DraftKV != nil {
				t.Fatalf("mismatch: expected nil DraftKV on fingerprint mismatch")
			}
		})
	}
}

func TestStoreV1DiskBackwardCompatibility(t *testing.T) {
	dir := t.TempDir()
	cfg, kv := makeTestKVCache(false)
	defer finalizeTensors(kv)
	draftCfg, _ := makeTestDraftKVCache(0, 4)

	fp := "model=legacy-v1"
	tokens := []int32{1, 2, 3, 4, 5, 6, 7, 8}
	compacted, err := cfg.CompactTensors(kv, len(tokens))
	if err != nil {
		t.Fatal(err)
	}
	defer finalizeTensors(compacted)

	key, _ := computeKeys(fp, tokens, 4, true)
	path := filepath.Join(dir, key+".kvcache")
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	bw := bufio.NewWriter(f)
	// Write a genuine v1 header + tensor map.
	_, _ = io.WriteString(bw, fileMagic)
	_ = binary.Write(bw, binary.LittleEndian, fileVersionV1)
	_ = writeString(bw, fp)
	_ = binary.Write(bw, binary.LittleEndian, uint32(len(tokens)))
	_ = binary.Write(bw, binary.LittleEndian, uint8(1))
	_ = binary.Write(bw, binary.LittleEndian, uint32(len(compacted)))
	for _, tok := range tokens {
		_ = binary.Write(bw, binary.LittleEndian, tok)
	}
	if err := writeTensorMap(bw, compacted); err != nil {
		t.Fatal(err)
	}
	if err := bw.Flush(); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}

	store, err := New(Options{
		Dir:             dir,
		BlockSize:       4,
		MinPrefixTokens: 1,
		MaxMemoryBytes:  1 << 20,
		MaxDiskBytes:    4 << 20,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()

	res, err := store.LookupWithDraft(cfg, fp, []int32{1, 2, 3, 4, 5, 6, 99}, 0, &DraftLookupRequest{
		KVCache:      draftCfg,
		Fingerprint:  "draft=any",
		TargetSeqLen: 16,
	})
	if err != nil {
		t.Fatalf("v1 disk lookup failed: %v", err)
	}
	defer finalizeTensors(res.TargetKV)
	defer finalizeTensors(res.DraftKV)
	if res.Tier != HitDisk || res.PrefixLen != 6 || res.TargetKV == nil {
		t.Fatalf("expected v1 disk hit at prefix=6, got (tier=%q, prefix=%d)", res.Tier, res.PrefixLen)
	}
	if res.DraftKV != nil || res.DraftContextLen != 0 {
		t.Fatalf("expected nil DraftKV for legacy v1 file, got len=%d", res.DraftContextLen)
	}
}

func TestTier2HostRAMReleasesOnDeviceBuffers(t *testing.T) {
	backend, err := compute.NewWithConfig("go")
	if err != nil {
		t.Fatalf("failed creating go backend: %v", err)
	}
	defer backend.Finalize()

	cfg, kvA := makeTestKVCache(false)
	_, kvB := makeTestKVCache(false)
	defer finalizeTensors(kvA)
	defer finalizeTensors(kvB)

	draftCfg, draftKV := makeTestDraftKVCache(0, 4)
	defer finalizeTensors(draftKV)

	targetOps := kvcache.NewOnDeviceOps(backend, cfg)
	draftOps := kvcache.NewOnDeviceOps(backend, draftCfg)
	defer targetOps.Finalize()
	defer draftOps.Finalize()

	const (
		fp      = "test-fp-tier2-hostonly"
		draftFp = "draft=test-v1"
	)
	tokensA := []int32{1, 2, 3, 4, 5, 6, 7, 8}
	tokensB := []int32{9, 10, 11, 12, 13, 14, 15, 16}

	assertAllMemEntriesHostOnly := func(t *testing.T, s *Store, phase string, requireDetached bool) {
		t.Helper()
		s.mu.Lock()
		defer s.mu.Unlock()
		if s.memLRU.Len() == 0 {
			t.Fatalf("%s: expected at least one Tier-2 RAM entry", phase)
		}
		for el := s.memLRU.Front(); el != nil; el = el.Next() {
			me := el.Value.(*memEntry)
			for k, ten := range me.kv {
				if ten == nil {
					continue
				}
				if !ten.IsLocal() {
					t.Fatalf("%s: Tier-2 target tensor %q missing local storage", phase, k)
				}
				if requireDetached && ten.IsOnDevice(0) {
					t.Fatalf("%s: Tier-2 target tensor %q still attached to device", phase, k)
				}
				if !ten.IsShared() && ten.IsOnDevice(0) {
					t.Fatalf("%s: Tier-2 target tensor %q still pinned in discrete device VRAM", phase, k)
				}
			}
			for k, ten := range me.draftKV {
				if ten == nil {
					continue
				}
				if !ten.IsLocal() {
					t.Fatalf("%s: Tier-2 draft tensor %q missing local storage", phase, k)
				}
				if requireDetached && ten.IsOnDevice(0) {
					t.Fatalf("%s: Tier-2 draft tensor %q still attached to device", phase, k)
				}
				if !ten.IsShared() && ten.IsOnDevice(0) {
					t.Fatalf("%s: Tier-2 draft tensor %q still pinned in discrete device VRAM", phase, k)
				}
			}
		}
	}

	dir := t.TempDir()
	// Compacted 8-token entry: target = 8*2*4*4*2 = 512 B, draft = 8*2*4*4*2 = 512 B (1024 B total).
	// Size Tier-1 VRAM to hold exactly 1 entry so inserting B demotes A to Tier-2 RAM.
	store, err := New(Options{
		Dir:              dir,
		BlockSize:        4,
		MinPrefixTokens:  4,
		MaxVRAMBytes:     1200,
		MaxMemoryBytes:   1 << 20,
		MaxDiskBytes:     4 << 20,
		OnDeviceOps:      targetOps,
		DraftOnDeviceOps: draftOps,
	})
	if err != nil {
		t.Fatalf("New store failed: %v", err)
	}

	draftMeta := &DraftMeta{
		KVCache:       draftCfg,
		Fingerprint:   draftFp,
		ContextLen:    8,
		Sliceable:     true,
		CompactSeqLen: 8,
	}
	if err := store.PutWithDraft(cfg, fp, tokensA, kvA, draftMeta, draftKV); err != nil {
		t.Fatalf("PutWithDraft(A) failed: %v", err)
	}
	if err := store.PutWithDraft(cfg, fp, tokensB, kvB, draftMeta, draftKV); err != nil {
		t.Fatalf("PutWithDraft(B) failed: %v", err)
	}
	store.FlushDisk()

	// 1. After Tier-1 -> Tier-2 demotion, A's target and draft tensors must be completely detached local tensors.
	assertAllMemEntriesHostOnly(t, store, "after-demotion", true)

	// 2. Tier-2 RAM hit using on-device SliceAndPadForInference + PrepareForInference must
	//    immediately release any temporary on-device copies on the cached Tier-2 tensors.
	promptA := append(slices.Clone(tokensA), 99)
	resMem, err := store.LookupWithDraft(cfg, fp, promptA, 16, &DraftLookupRequest{
		KVCache:      draftCfg,
		Fingerprint:  draftFp,
		TargetSeqLen: 16,
	})
	if err != nil {
		t.Fatalf("Tier-2 LookupWithDraft(A) failed: %v", err)
	}
	defer finalizeTensors(resMem.TargetKV)
	defer finalizeTensors(resMem.DraftKV)
	if resMem.Tier != HitMemory || resMem.PrefixLen != 8 || resMem.DraftKV == nil {
		t.Fatalf("expected Tier-2 RAM hit with draft, got tier=%q prefix=%d draft=%v", resMem.Tier, resMem.PrefixLen, resMem.DraftKV != nil)
	}
	assertAllMemEntriesHostOnly(t, store, "after-tier2-hit", false)
	store.Close()

	// 3. Tier-3 Disk hit promoted into Tier-2 RAM with onDeviceOps must also be host-only.
	reopened, err := New(Options{
		Dir:              dir,
		BlockSize:        4,
		MinPrefixTokens:  4,
		MaxVRAMBytes:     0,
		MaxMemoryBytes:   1 << 20,
		MaxDiskBytes:     4 << 20,
		OnDeviceOps:      targetOps,
		DraftOnDeviceOps: draftOps,
	})
	if err != nil {
		t.Fatalf("reopen store failed: %v", err)
	}
	defer reopened.Close()

	resDisk, err := reopened.LookupWithDraft(cfg, fp, promptA, 16, &DraftLookupRequest{
		KVCache:      draftCfg,
		Fingerprint:  draftFp,
		TargetSeqLen: 16,
	})
	if err != nil {
		t.Fatalf("Tier-3 LookupWithDraft(A) failed: %v", err)
	}
	defer finalizeTensors(resDisk.TargetKV)
	defer finalizeTensors(resDisk.DraftKV)
	if resDisk.Tier != HitDisk || resDisk.PrefixLen != 8 || resDisk.DraftKV == nil {
		t.Fatalf("expected Tier-3 Disk hit with draft, got tier=%q prefix=%d draft=%v", resDisk.Tier, resDisk.PrefixLen, resDisk.DraftKV != nil)
	}
	assertAllMemEntriesHostOnly(t, reopened, "after-tier3-promote", false)
}
