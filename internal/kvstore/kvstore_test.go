// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package kvstore

import (
	"testing"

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

func TestStoreSliceableRAMAndDiskPersistence(t *testing.T) {
	dir := t.TempDir()
	cfg, kv := makeTestKVCache(false)
	defer finalizeTensors(kv)

	store, err := New(Options{
		Dir:            dir,
		BlockSize:      4,
		MaxMemoryBytes: 1 << 20,
		MaxDiskBytes:   4 << 20,
	})
	if err != nil {
		t.Fatal(err)
	}

	fp := "model=test|dtype=f32"
	tokens := []int32{10, 20, 30, 40, 50, 60, 70, 80, 90, 100}
	if err := store.Put(cfg, fp, tokens, kv); err != nil {
		t.Fatalf("Put failed: %v", err)
	}

	// 1. RAM hit with slicing: prompt shares 7 tokens [10..70] then diverges.
	prompt := []int32{10, 20, 30, 40, 50, 60, 70, 999, 888}
	gotKV, prefixLen, tier, err := store.Lookup(cfg, fp, prompt)
	if err != nil {
		t.Fatalf("Lookup failed: %v", err)
	}
	if tier != HitMemory || prefixLen != 7 {
		t.Fatalf("got (tier=%q, prefixLen=%d), want (memory, 7)", tier, prefixLen)
	}
	kVals, err := tensors.CopyFlatData[float32](gotKV["/layer_0/self_attn"+kvcache.KeySuffix])
	finalizeTensors(gotKV)
	if err != nil {
		t.Fatal(err)
	}
	if len(kVals) != 7*8 || kVals[6*8] != 60 {
		t.Fatalf("unexpected sliced tensor values: len=%d, slot6=%v", len(kVals), kVals[6*8])
	}

	// 2. Always leave at least 1 trailing token uncached even on exact full prompt match.
	exactKV, exactPrefix, _, err := store.Lookup(cfg, fp, tokens)
	if err != nil {
		t.Fatal(err)
	}
	finalizeTensors(exactKV)
	if exactPrefix != len(tokens)-1 {
		t.Fatalf("expected max prefix len(tokens)-1=%d, got %d", len(tokens)-1, exactPrefix)
	}

	// 3. Reopen store from disk (empty RAM) and verify disk hit + slicing + RAM promotion!
	store.Close()
	reopened, err := New(Options{
		Dir:            dir,
		BlockSize:      4,
		MaxMemoryBytes: 1 << 20,
		MaxDiskBytes:   4 << 20,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer reopened.Close()

	diskKV, diskPrefix, diskTier, err := reopened.Lookup(cfg, fp, prompt)
	if err != nil {
		t.Fatalf("Disk Lookup failed: %v", err)
	}
	finalizeTensors(diskKV)
	if diskTier != HitDisk || diskPrefix != 7 {
		t.Fatalf("got (tier=%q, prefixLen=%d), want (disk, 7)", diskTier, diskPrefix)
	}

	// Second lookup after promotion must hit RAM.
	_, _, tier2, err := reopened.Lookup(cfg, fp, prompt)
	if err != nil {
		t.Fatal(err)
	}
	if tier2 != HitMemory {
		t.Fatalf("expected promoted hit in memory, got %q", tier2)
	}
}

func TestStoreNonSliceableCheckpoints(t *testing.T) {
	dir := t.TempDir()
	cfg, kv := makeTestKVCache(true)
	defer finalizeTensors(kv)

	store, err := New(Options{
		Dir:            dir,
		BlockSize:      4,
		MaxMemoryBytes: 1 << 20,
		MaxDiskBytes:   4 << 20,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()

	fp := "model=qwen35"
	// Save checkpoints at 4, 8, and 10 tokens (like chunked prefill + final turn).
	full := []int32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}
	for _, n := range []int{4, 8, 10} {
		if err := store.Put(cfg, fp, full[:n], kv); err != nil {
			t.Fatalf("Put(%d) failed: %v", n, err)
		}
	}

	// Prompt matching first 9 tokens cannot slice 10 -> must hit exact checkpoint 8!
	gotKV, prefixLen, tier, err := store.Lookup(cfg, fp, []int32{1, 2, 3, 4, 5, 6, 7, 8, 9, 99})
	if err != nil {
		t.Fatal(err)
	}
	finalizeTensors(gotKV)
	if tier != HitMemory || prefixLen != 8 {
		t.Fatalf("got (tier=%q, prefixLen=%d), want (memory, 8)", tier, prefixLen)
	}

	// Continuation of full turn (10 tokens + 2 new user tokens) -> must hit exact checkpoint 10!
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

	// Compacted 4-token entry for 1 layer, 2 heads, 4 dim, K+V float32 = 2 * 4 * 2 * 4 * 4 = 256 bytes.
	store, err := New(Options{
		Dir:            dir,
		BlockSize:      4,
		MaxMemoryBytes: 300, // fits only 1 entry in RAM
		MaxDiskBytes:   0,   // RAM only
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
