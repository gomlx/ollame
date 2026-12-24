// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package kvstore

import (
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
