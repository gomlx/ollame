// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

// Package kvstore implements a three-tier (on-device VRAM LRU → host RAM LRU → on-disk LRU)
// prefix KV-cache for LLM inference, including optional decoupled caching of speculative
// drafter KV-caches (such as DFlash / DFlash2).
//
// How prefix caching works:
//   - Token sequences are hashed in chained blocks of BlockSize tokens (default 512) using
//     SHA-256, salted with a model configuration fingerprint (model spec, GGUF file, dtypes,
//     context size) so incompatible snapshots never collide.
//   - Tier 1 (On-Device VRAM): holds compacted on-device KVCacheTensors (using
//     [kvcache.OnDeviceOps] to compact, slice, clone, and pad entirely on-device via small
//     GoMLX graphs — zero GPU↔host transfers on hits!).
//   - Tier 2 (Host RAM): holds host-compacted KVCacheTensors demoted from Tier 1 (or stored
//     directly when Tier 1 is disabled / on static-shape backends).
//   - Tier 3 (Disk): persists entries asynchronously via a background writer goroutine under
//     <cacheDir>/<model>/kvcache/<hash>.kvcache so disk I/O never blocks inference.
//   - Lookup scans Tier 1 → Tier 2 → Tier 3, requires at least MinPrefixTokens matching tokens
//     (default 64) to avoid tiny micro-hit overhead, and always leaves at least 1 trailing
//     prompt token uncached so the final prefill pass produces fresh next-token logits.
//   - Speculative drafter KV-caches (e.g. DFlash / DFlash2) are stored alongside target entries
//     across all 3 tiers and restored independently: if a prefix rewind can slice the target
//     KV-cache but cannot slice a wrapped sliding-window draft KV-cache, the target prefix cache
//     is still restored while only the draft KV-cache is skipped (avoiding dropping target state).
package kvstore

import (
	"container/list"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"log/slog"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/gomlx/gomlx/ml/layers/attention/kvcache"
)

// DefaultMinPrefixTokens is the minimum number of matching leading tokens required before
// Lookup reuses a cached prefix (avoids paying cache restore overhead for 2–3 token matches
// like "<bos>Question:").
const DefaultMinPrefixTokens = 64

// Options configures a three-tier prefix KV-cache [Store].
type Options struct {
	// Dir is the on-disk persistence directory (e.g. ~/.cache/ollame/<model>/kvcache).
	// If empty or MaxDiskBytes <= 0, disk persistence is disabled.
	Dir string
	// BlockSize is the token chunk interval N for rolling prefix block hashes (default 512).
	BlockSize int
	// MinPrefixTokens is the minimum matching prefix length required for a hit.
	// If <= 0, defaults to DefaultMinPrefixTokens (64).
	MinPrefixTokens int
	// MaxVRAMBytes bounds total on-device tensor bytes kept in Tier 1 (VRAM LRU).
	// 0 disables Tier 1 on-device caching.
	MaxVRAMBytes int64
	// MaxMemoryBytes bounds total host-memory tensor bytes kept in Tier 2 (RAM LRU).
	MaxMemoryBytes int64
	// MaxDiskBytes bounds total bytes stored in Dir for Tier 3 (Disk LRU; 0 disables disk).
	MaxDiskBytes int64
	// OnDeviceOps enables Tier 1 on-device compact/slice/pad/clone via compiled GoMLX graphs
	// for target model KV-cache tensors. If nil, Tier 1 is bypassed and entries go directly
	// to Tier 2 (RAM) / Tier 3 (Disk).
	OnDeviceOps *kvcache.OnDeviceOps
	// DraftOnDeviceOps optionally enables Tier 1 on-device compact/pad/clone for speculative
	// drafter KV-cache tensors (such as DFlash / DFlash2).
	DraftOnDeviceOps *kvcache.OnDeviceOps
}

// DraftMeta describes optional speculative drafter KV-cache metadata when storing an entry.
type DraftMeta struct {
	KVCache       *kvcache.KVCache
	Fingerprint   string
	ContextLen    int  // Number of leading target tokens covered by the draft KV snapshot.
	Sliceable     bool // False once a sliding-window draft ring buffer has wrapped.
	CompactSeqLen int  // Persistent sequence slots to keep on compacting (excluding ephemeral tail).
}

// DraftLookupRequest configures optional speculative drafter KV-cache restoration during Lookup.
type DraftLookupRequest struct {
	KVCache      *kvcache.KVCache
	Fingerprint  string
	TargetSeqLen int // Minimum KV tensor sequence length expected by the drafter on restore.
	// MaxGapTokens, if > 0, allows rewinding a sliceable target prefix hit by up to MaxGapTokens
	// (typically the drafter's BlockSize) so it aligns with the cached draftContextLen from the
	// previous turn's final verify block, enabling exact draft reuse even after draft wrap.
	MaxGapTokens int
}

// LookupResult holds target (and optional speculative drafter) KV-cache tensors returned on a hit.
type LookupResult struct {
	TargetKV        kvcache.KVCacheTensors
	PrefixLen       int
	Tier            HitTier
	DraftKV         kvcache.KVCacheTensors
	DraftContextLen int
}

// Stats summarizes current occupancy and hit/miss counters across all 3 tiers.
type Stats struct {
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

// HitTier identifies which cache tier served a prefix match.
type HitTier string

const (
	HitNone   HitTier = ""
	HitVRAM   HitTier = "vram"
	HitMemory HitTier = "memory"
	HitDisk   HitTier = "disk"
)

type vramEntry struct {
	key                string
	fingerprint        string
	tokens             []int32
	sliceable          bool
	kv                 kvcache.KVCacheTensors
	draftCfg           *kvcache.KVCache
	draftKV            kvcache.KVCacheTensors
	draftFingerprint   string
	draftContextLen    int
	draftSliceable     bool
	draftCompactSeqLen int
	bytes              int64
	blockHashes        []string
	lastUsed           time.Time
}

type memEntry struct {
	key              string
	fingerprint      string
	tokens           []int32
	sliceable        bool
	kv               kvcache.KVCacheTensors
	draftKV          kvcache.KVCacheTensors
	draftFingerprint string
	draftContextLen  int
	draftSliceable   bool
	bytes            int64
	blockHashes      []string
	lastUsed         time.Time
}

type diskEntry struct {
	key              string
	path             string
	fingerprint      string
	tokens           []int32
	sliceable        bool
	draftFingerprint string
	draftContextLen  int
	draftSliceable   bool
	bytes            int64
	blockHashes      []string
	lastUsed         time.Time
}

type diskWriteJob struct {
	flushDone        chan struct{} // If non-nil, acts as a synchronous barrier for FlushDisk.
	key              string
	fingerprint      string
	tokens           []int32
	sliceable        bool
	blockHashes      []string
	kv               kvcache.KVCacheTensors // owned host-backed tensors; finalized by writer goroutine
	draftFingerprint string
	draftContextLen  int
	draftSliceable   bool
	draftKV          kvcache.KVCacheTensors // optional owned host-backed draft tensors
}

// Store is a goroutine-safe three-tier (VRAM → RAM → Disk) prefix KV-cache store.
type Store struct {
	mu               sync.Mutex
	dir              string
	blockSize        int
	minPrefixTokens  int
	maxVRAMBytes     int64
	maxMemoryBytes   int64
	maxDiskBytes     int64
	onDeviceOps      *kvcache.OnDeviceOps
	draftOnDeviceOps *kvcache.OnDeviceOps

	// Tier 1: On-device VRAM (front = most recently used).
	vramLRU     *list.List
	vramByKey   map[string]*list.Element
	vramByBlock map[string]map[string]struct{}
	vramBytes   int64

	// Tier 2: Host RAM (front = most recently used).
	memLRU     *list.List
	memByKey   map[string]*list.Element
	memByBlock map[string]map[string]struct{}
	memBytes   int64

	// Tier 3: Disk (front = most recently used).
	diskLRU     *list.List
	diskByKey   map[string]*list.Element
	diskByBlock map[string]map[string]struct{}
	diskBytes   int64

	// Async background disk writer (non-blocking on inference hot path).
	diskCh     chan diskWriteJob
	diskDone   chan struct{}
	diskClosed bool

	vramHits int64
	memHits  int64
	diskHits int64
	misses   int64
}

// New creates a Store and, if disk persistence is enabled, indexes any existing
// *.kvcache files in opts.Dir by reading only their lightweight headers and starts
// the background async disk writer goroutine.
func New(opts Options) (*Store, error) {
	blockSize := opts.BlockSize
	if blockSize <= 0 {
		blockSize = 512
	}
	minPrefix := opts.MinPrefixTokens
	if minPrefix <= 0 {
		minPrefix = DefaultMinPrefixTokens
	}
	s := &Store{
		dir:              opts.Dir,
		blockSize:        blockSize,
		minPrefixTokens:  minPrefix,
		maxVRAMBytes:     max(opts.MaxVRAMBytes, 0),
		maxMemoryBytes:   max(opts.MaxMemoryBytes, 0),
		maxDiskBytes:     max(opts.MaxDiskBytes, 0),
		onDeviceOps:      opts.OnDeviceOps,
		draftOnDeviceOps: opts.DraftOnDeviceOps,
		vramLRU:          list.New(),
		vramByKey:        make(map[string]*list.Element),
		vramByBlock:      make(map[string]map[string]struct{}),
		memLRU:           list.New(),
		memByKey:         make(map[string]*list.Element),
		memByBlock:       make(map[string]map[string]struct{}),
		diskLRU:          list.New(),
		diskByKey:        make(map[string]*list.Element),
		diskByBlock:      make(map[string]map[string]struct{}),
	}

	if s.diskEnabled() {
		if err := os.MkdirAll(s.dir, 0o755); err != nil {
			return nil, fmt.Errorf("creating kvcache dir %q: %w", s.dir, err)
		}
		if err := s.scanDisk(); err != nil {
			return nil, err
		}
		s.diskCh = make(chan diskWriteJob, 16)
		s.diskDone = make(chan struct{})
		go s.diskWriterLoop()
	}
	return s, nil
}

func (s *Store) vramEnabled() bool {
	return s.maxVRAMBytes > 0 && s.onDeviceOps != nil
}

func (s *Store) diskEnabled() bool {
	return s.dir != "" && s.maxDiskBytes > 0
}

// BlockSize returns the configured chunk-hash block size N.
func (s *Store) BlockSize() int {
	return s.blockSize
}

// Close flushes pending async disk writes (demoting hot VRAM entries if disk is enabled)
// and releases all VRAM and RAM tensors held by the store.
func (s *Store) Close() {
	s.mu.Lock()
	var toPersist []diskWriteJob
	for s.vramLRU.Len() > 0 {
		el := s.vramLRU.Front()
		e := s.vramLRU.Remove(el).(*vramEntry)
		delete(s.vramByKey, e.key)
		removeBlockIndex(s.vramByBlock, e.blockHashes, e.key)
		s.vramBytes -= e.bytes
		if s.diskEnabled() {
			if _, onDisk := s.diskByKey[e.key]; !onDisk {
				// Snapshot to host for persistence across restarts before finalizing device buffers.
				if hostKV, err := cloneHostMap(e.kv); err == nil {
					job := diskWriteJob{
						key:         e.key,
						fingerprint: e.fingerprint,
						tokens:      e.tokens,
						sliceable:   e.sliceable,
						blockHashes: e.blockHashes,
						kv:          hostKV,
					}
					if len(e.draftKV) > 0 && e.draftContextLen > 0 {
						if hostDraft, dErr := cloneHostMap(e.draftKV); dErr == nil {
							job.draftFingerprint = e.draftFingerprint
							job.draftContextLen = e.draftContextLen
							job.draftSliceable = e.draftSliceable
							job.draftKV = hostDraft
						}
					}
					toPersist = append(toPersist, job)
				}
			}
		}
		finalizeTensors(e.kv)
		e.kv = nil
		finalizeTensors(e.draftKV)
		e.draftKV = nil
	}
	for s.memLRU.Len() > 0 {
		s.removeMemElementLocked(s.memLRU.Front())
	}
	diskCh := s.diskCh
	diskDone := s.diskDone
	alreadyClosed := s.diskClosed
	s.diskClosed = true
	s.mu.Unlock()

	if diskCh != nil && !alreadyClosed {
		for _, job := range toPersist {
			diskCh <- job
		}
		close(diskCh)
		<-diskDone
	} else {
		for _, job := range toPersist {
			finalizeTensors(job.kv)
			finalizeTensors(job.draftKV)
		}
	}
}

// Clear empties all three tiers (VRAM, RAM, and disk files).
func (s *Store) Clear() error {
	// Drain any in-flight disk writes before clearing disk entries.
	s.FlushDisk()

	s.mu.Lock()
	defer s.mu.Unlock()

	for s.vramLRU.Len() > 0 {
		s.removeVRAMElementLocked(s.vramLRU.Front())
	}
	for s.memLRU.Len() > 0 {
		s.removeMemElementLocked(s.memLRU.Front())
	}
	for s.diskLRU.Len() > 0 {
		s.removeDiskElementLocked(s.diskLRU.Front(), true)
	}
	s.vramHits = 0
	s.memHits = 0
	s.diskHits = 0
	s.misses = 0
	return nil
}

// FlushDisk waits until all currently queued asynchronous disk writes complete.
// Useful in tests and before shutdown.
func (s *Store) FlushDisk() {
	s.mu.Lock()
	ch := s.diskCh
	closed := s.diskClosed
	done := s.diskDone
	s.mu.Unlock()

	if ch == nil {
		return
	}
	if closed {
		if done != nil {
			<-done
		}
		return
	}
	barrier := make(chan struct{})
	select {
	case ch <- diskWriteJob{flushDone: barrier}:
		select {
		case <-barrier:
		case <-done:
		}
	case <-done:
	}
}

// Stats returns a snapshot of current cache occupancy and hit/miss statistics.
func (s *Store) Stats() Stats {
	s.mu.Lock()
	defer s.mu.Unlock()
	return Stats{
		Dir:            s.dir,
		BlockSize:      s.blockSize,
		VRAMEntries:    s.vramLRU.Len(),
		VRAMBytes:      s.vramBytes,
		MaxVRAMBytes:   s.maxVRAMBytes,
		MemoryEntries:  s.memLRU.Len(),
		MemoryBytes:    s.memBytes,
		MaxMemoryBytes: s.maxMemoryBytes,
		DiskEntries:    s.diskLRU.Len(),
		DiskBytes:      s.diskBytes,
		MaxDiskBytes:   s.maxDiskBytes,
		VRAMHits:       s.vramHits,
		MemoryHits:     s.memHits,
		DiskHits:       s.diskHits,
		Misses:         s.misses,
	}
}

// Put stores a checkpoint of borrowed target kv tensors for tokens under fingerprint.
func (s *Store) Put(kvCfg *kvcache.KVCache, fingerprint string, tokens []int32, kv kvcache.KVCacheTensors) error {
	return s.PutWithDraft(kvCfg, fingerprint, tokens, kv, nil, nil)
}

// PutWithDraft stores a checkpoint of borrowed target kv tensors (and optional borrowed
// speculative drafter kv tensors) for tokens under fingerprint.
func (s *Store) PutWithDraft(
	kvCfg *kvcache.KVCache,
	fingerprint string,
	tokens []int32,
	kv kvcache.KVCacheTensors,
	draftMeta *DraftMeta,
	draftKV kvcache.KVCacheTensors,
) error {
	if kvCfg == nil || len(tokens) == 0 || len(kv) == 0 {
		return nil
	}
	if !s.vramEnabled() && s.maxMemoryBytes <= 0 && !s.diskEnabled() {
		return nil
	}

	if s.vramEnabled() {
		devCompacted, err := s.onDeviceOps.Compact(kv, len(tokens))
		if err == nil {
			var devDraft kvcache.KVCacheTensors
			var storedDraftMeta *DraftMeta
			if draftMeta != nil && draftMeta.KVCache != nil && len(draftKV) > 0 && draftMeta.ContextLen > 0 && draftMeta.CompactSeqLen > 0 {
				var dErr error
				if s.draftOnDeviceOps != nil {
					devDraft, dErr = s.draftOnDeviceOps.Compact(draftKV, draftMeta.CompactSeqLen)
				} else {
					devDraft, dErr = draftMeta.KVCache.CompactTensors(draftKV, draftMeta.CompactSeqLen)
				}
				if dErr == nil {
					storedDraftMeta = draftMeta
				} else {
					slog.Debug("draft KV compact failed on PutWithDraft; storing target KV only", "error", dErr)
				}
			}
			s.insertVRAM(kvCfg, fingerprint, tokens, devCompacted, storedDraftMeta, devDraft)
			return nil
		}
		slog.Debug("on-device KV compact failed, falling back to host tier", "error", err)
	}

	return s.putHost(kvCfg, fingerprint, tokens, kv, draftMeta, draftKV)
}

// PutOwnedOnDevice takes ownership of live on-device target kv tensors at the end of generation.
// It returns true if ownership was accepted (the caller must NOT finalize kv afterwards).
func (s *Store) PutOwnedOnDevice(kvCfg *kvcache.KVCache, fingerprint string, tokens []int32, kv kvcache.KVCacheTensors) bool {
	return s.PutOwnedOnDeviceWithDraft(kvCfg, fingerprint, tokens, kv, nil, nil)
}

// PutOwnedOnDeviceWithDraft takes ownership of live on-device target kv tensors and optional
// live on-device speculative drafter kv tensors at the end of generation.
// It returns true if ownership of both maps was accepted (the caller must NOT finalize them).
func (s *Store) PutOwnedOnDeviceWithDraft(
	kvCfg *kvcache.KVCache,
	fingerprint string,
	tokens []int32,
	kv kvcache.KVCacheTensors,
	draftMeta *DraftMeta,
	draftKV kvcache.KVCacheTensors,
) bool {
	if kvCfg == nil || len(tokens) == 0 || len(kv) == 0 {
		return false
	}
	if !s.vramEnabled() && s.maxMemoryBytes <= 0 && !s.diskEnabled() {
		return false
	}

	if s.vramEnabled() {
		devCompacted, err := s.onDeviceOps.Compact(kv, len(tokens))
		if err == nil {
			var devDraft kvcache.KVCacheTensors
			var storedDraftMeta *DraftMeta
			if draftMeta != nil && draftMeta.KVCache != nil && len(draftKV) > 0 && draftMeta.ContextLen > 0 && draftMeta.CompactSeqLen > 0 {
				var dErr error
				if s.draftOnDeviceOps != nil {
					devDraft, dErr = s.draftOnDeviceOps.Compact(draftKV, draftMeta.CompactSeqLen)
				} else {
					devDraft, dErr = draftMeta.KVCache.CompactTensors(draftKV, draftMeta.CompactSeqLen)
				}
				if dErr == nil {
					storedDraftMeta = draftMeta
				} else {
					slog.Debug("on-device draft KV compact failed; storing target KV only", "error", dErr)
				}
			}
			finalizeTensors(kv)      // Immediately free oversized working target VRAM buffer.
			finalizeTensors(draftKV) // Immediately free oversized working draft VRAM buffer.
			s.insertVRAM(kvCfg, fingerprint, tokens, devCompacted, storedDraftMeta, devDraft)
			return true
		}
		slog.Debug("on-device KV compact failed, falling back to host tier", "error", err)
	}

	if err := s.putHost(kvCfg, fingerprint, tokens, kv, draftMeta, draftKV); err != nil {
		slog.Warn("kvstore host put failed", "error", err)
	}
	finalizeTensors(kv)
	finalizeTensors(draftKV)
	return true
}

func (s *Store) insertVRAM(
	kvCfg *kvcache.KVCache,
	fingerprint string,
	tokens []int32,
	devKV kvcache.KVCacheTensors,
	draftMeta *DraftMeta,
	devDraftKV kvcache.KVCacheTensors,
) {
	entryBytes := kvCfg.ByteSize(devKV)
	ve := &vramEntry{
		fingerprint: fingerprint,
		tokens:      slices.Clone(tokens),
		sliceable:   kvCfg.IsSliceable(len(tokens)),
		kv:          devKV,
	}
	if draftMeta != nil && draftMeta.KVCache != nil && len(devDraftKV) > 0 && draftMeta.ContextLen > 0 {
		entryBytes += draftMeta.KVCache.ByteSize(devDraftKV)
		ve.draftCfg = draftMeta.KVCache
		ve.draftKV = devDraftKV
		ve.draftFingerprint = draftMeta.Fingerprint
		ve.draftContextLen = draftMeta.ContextLen
		ve.draftSliceable = draftMeta.Sliceable
		ve.draftCompactSeqLen = draftMeta.CompactSeqLen
	} else {
		finalizeTensors(devDraftKV)
	}

	key, blocks := computeKeys(fingerprint, ve.tokens, s.blockSize, ve.sliceable)
	ve.key = key
	ve.blockHashes = blocks
	ve.bytes = entryBytes

	// If a single compacted entry exceeds MaxVRAMBytes, demote directly to Tier 2/3.
	if entryBytes > s.maxVRAMBytes {
		s.demoteVRAMToHost(kvCfg, ve)
		return
	}

	var evicted []*vramEntry

	s.mu.Lock()
	if existingEl, ok := s.vramByKey[key]; ok {
		s.removeVRAMElementLocked(existingEl)
	}
	for s.vramBytes+entryBytes > s.maxVRAMBytes && s.vramLRU.Len() > 0 {
		evicted = append(evicted, s.detachVRAMElementLocked(s.vramLRU.Back()))
	}
	ve.lastUsed = time.Now()
	el := s.vramLRU.PushFront(ve)
	s.vramByKey[key] = el
	addBlockIndex(s.vramByBlock, blocks, key)
	s.vramBytes += entryBytes
	s.mu.Unlock()

	// Demote any evicted Tier-1 entries to Tier 2 (RAM) + async Tier 3 (Disk) outside lock.
	for _, ev := range evicted {
		s.demoteVRAMToHost(kvCfg, ev)
	}
}

func (s *Store) demoteVRAMToHost(kvCfg *kvcache.KVCache, ev *vramEntry) {
	defer func() {
		finalizeTensors(ev.kv)
		ev.kv = nil
		finalizeTensors(ev.draftKV)
		ev.draftKV = nil
	}()
	if s.maxMemoryBytes <= 0 && !s.diskEnabled() {
		return
	}
	// ev.kv and ev.draftKV are already compacted on-device; ToLocal materializes local
	// host storage and immediately calls InvalidateOnDevice() to release GPU/device VRAM
	// without allocating a second redundant host copy.
	if err := moveTensorsToLocal(ev.kv); err != nil {
		slog.Debug("demoting VRAM KV entry to host failed", "error", err)
		return
	}
	hostKV := ev.kv
	ev.kv = nil

	var hostDraft kvcache.KVCacheTensors
	var draftFp string
	var draftCtxLen int
	var draftSliceable bool
	if len(ev.draftKV) > 0 && ev.draftCfg != nil && ev.draftContextLen > 0 {
		if dErr := moveTensorsToLocal(ev.draftKV); dErr == nil {
			hostDraft = ev.draftKV
			ev.draftKV = nil
			draftFp = ev.draftFingerprint
			draftCtxLen = ev.draftContextLen
			draftSliceable = ev.draftSliceable
		} else {
			slog.Debug("demoting VRAM draft KV to host failed; preserving target KV", "error", dErr)
		}
	}
	s.insertHost(
		kvCfg, ev.fingerprint, ev.tokens, ev.sliceable, ev.key, ev.blockHashes, hostKV,
		ev.draftCfg, draftFp, draftCtxLen, draftSliceable, hostDraft,
	)
}

func (s *Store) putHost(
	kvCfg *kvcache.KVCache,
	fingerprint string,
	tokens []int32,
	kv kvcache.KVCacheTensors,
	draftMeta *DraftMeta,
	draftKV kvcache.KVCacheTensors,
) error {
	compacted, err := kvCfg.CompactTensors(kv, len(tokens))
	if err != nil {
		return err
	}
	var compactedDraft kvcache.KVCacheTensors
	var draftCfg *kvcache.KVCache
	var draftFp string
	var draftCtxLen int
	var draftSliceable bool
	if draftMeta != nil && draftMeta.KVCache != nil && len(draftKV) > 0 && draftMeta.ContextLen > 0 && draftMeta.CompactSeqLen > 0 {
		if dHost, dErr := draftMeta.KVCache.CompactTensors(draftKV, draftMeta.CompactSeqLen); dErr == nil {
			compactedDraft = dHost
			draftCfg = draftMeta.KVCache
			draftFp = draftMeta.Fingerprint
			draftCtxLen = draftMeta.ContextLen
			draftSliceable = draftMeta.Sliceable
		} else {
			slog.Debug("compacting host draft KV failed; storing target KV only", "error", dErr)
		}
	}
	sliceable := kvCfg.IsSliceable(len(tokens))
	key, blocks := computeKeys(fingerprint, tokens, s.blockSize, sliceable)
	s.insertHost(
		kvCfg, fingerprint, slices.Clone(tokens), sliceable, key, blocks, compacted,
		draftCfg, draftFp, draftCtxLen, draftSliceable, compactedDraft,
	)
	return nil
}

func (s *Store) insertHost(
	kvCfg *kvcache.KVCache,
	fingerprint string,
	tokens []int32,
	sliceable bool,
	key string,
	blocks []string,
	compacted kvcache.KVCacheTensors,
	draftCfg *kvcache.KVCache,
	draftFp string,
	draftCtxLen int,
	draftSliceable bool,
	compactedDraft kvcache.KVCacheTensors,
) {
	// Ensure Tier-2 Host RAM entries never retain on-device buffers.
	invalidateOnDeviceTensors(compacted)
	invalidateOnDeviceTensors(compactedDraft)

	entryBytes := kvCfg.ByteSize(compacted)
	if len(compactedDraft) > 0 && draftCfg != nil {
		entryBytes += draftCfg.ByteSize(compactedDraft)
	}
	now := time.Now()

	var diskJob *diskWriteJob

	s.mu.Lock()
	storedInMem := false
	if s.maxMemoryBytes > 0 && entryBytes <= s.maxMemoryBytes {
		if existingEl, ok := s.memByKey[key]; ok {
			s.removeMemElementLocked(existingEl)
		}
		for s.memBytes+entryBytes > s.maxMemoryBytes && s.memLRU.Len() > 0 {
			s.removeMemElementLocked(s.memLRU.Back())
		}
		me := &memEntry{
			key:              key,
			fingerprint:      fingerprint,
			tokens:           tokens,
			sliceable:        sliceable,
			kv:               compacted,
			draftKV:          compactedDraft,
			draftFingerprint: draftFp,
			draftContextLen:  draftCtxLen,
			draftSliceable:   draftSliceable,
			bytes:            entryBytes,
			blockHashes:      blocks,
			lastUsed:         now,
		}
		el := s.memLRU.PushFront(me)
		s.memByKey[key] = el
		addBlockIndex(s.memByBlock, blocks, key)
		s.memBytes += entryBytes
		storedInMem = true
	}

	if s.diskEnabled() && entryBytes <= s.maxDiskBytes && !s.diskClosed && s.diskCh != nil {
		if existingEl, ok := s.diskByKey[key]; ok {
			s.diskLRU.MoveToFront(existingEl)
			existingEl.Value.(*diskEntry).lastUsed = now
		} else {
			var jobKV kvcache.KVCacheTensors
			var jobDraftKV kvcache.KVCacheTensors
			if storedInMem {
				// Clone host tensors for async writer so RAM eviction can't race with disk write.
				var err error
				jobKV, err = cloneHostMap(compacted)
				if err != nil {
					jobKV = nil
				} else if len(compactedDraft) > 0 {
					if dClone, dErr := cloneHostMap(compactedDraft); dErr == nil {
						jobDraftKV = dClone
					}
				}
			} else {
				jobKV = compacted
				compacted = nil
				jobDraftKV = compactedDraft
				compactedDraft = nil
			}
			if jobKV != nil {
				job := diskWriteJob{
					key:         key,
					fingerprint: fingerprint,
					tokens:      slices.Clone(tokens),
					sliceable:   sliceable,
					blockHashes: slices.Clone(blocks),
					kv:          jobKV,
				}
				if len(jobDraftKV) > 0 && draftCtxLen > 0 {
					job.draftFingerprint = draftFp
					job.draftContextLen = draftCtxLen
					job.draftSliceable = draftSliceable
					job.draftKV = jobDraftKV
				}
				diskJob = &job
			}
		}
	}
	s.mu.Unlock()

	if !storedInMem {
		finalizeTensors(compacted)
		finalizeTensors(compactedDraft)
	}
	if diskJob != nil {
		s.enqueueDiskWrite(*diskJob)
	}
}

func (s *Store) enqueueDiskWrite(job diskWriteJob) {
	s.mu.Lock()
	closed := s.diskClosed
	ch := s.diskCh
	s.mu.Unlock()
	if closed || ch == nil {
		finalizeTensors(job.kv)
		finalizeTensors(job.draftKV)
		return
	}
	select {
	case ch <- job:
	default:
		// Disk write queue saturated; drop write rather than blocking inference.
		finalizeTensors(job.kv)
		finalizeTensors(job.draftKV)
	}
}

func (s *Store) diskWriterLoop() {
	defer close(s.diskDone)
	for job := range s.diskCh {
		if job.flushDone != nil {
			close(job.flushDone)
			continue
		}
		s.processDiskWrite(job)
	}
}

func (s *Store) processDiskWrite(job diskWriteJob) {
	defer func() {
		finalizeTensors(job.kv)
		finalizeTensors(job.draftKV)
	}()

	var draftPayload *diskDraftPayload
	if len(job.draftKV) > 0 && job.draftContextLen > 0 {
		draftPayload = &diskDraftPayload{
			fingerprint: job.draftFingerprint,
			contextLen:  job.draftContextLen,
			sliceable:   job.draftSliceable,
			kv:          job.draftKV,
		}
	}

	path := filepath.Join(s.dir, job.key+".kvcache")
	fileSize, err := writeCacheFile(path, job.fingerprint, job.tokens, job.sliceable, job.kv, draftPayload)
	if err != nil {
		slog.Debug("async kvcache disk write failed", "key", job.key, "error", err)
		return
	}

	now := time.Now()
	s.mu.Lock()
	defer s.mu.Unlock()
	if existingEl, ok := s.diskByKey[job.key]; ok {
		s.diskLRU.MoveToFront(existingEl)
		existingEl.Value.(*diskEntry).lastUsed = now
		return
	}
	for s.diskBytes+fileSize > s.maxDiskBytes && s.diskLRU.Len() > 0 {
		s.removeDiskElementLocked(s.diskLRU.Back(), true)
	}
	de := &diskEntry{
		key:              job.key,
		path:             path,
		fingerprint:      job.fingerprint,
		tokens:           job.tokens,
		sliceable:        job.sliceable,
		draftFingerprint: job.draftFingerprint,
		draftContextLen:  job.draftContextLen,
		draftSliceable:   job.draftSliceable,
		bytes:            fileSize,
		blockHashes:      job.blockHashes,
		lastUsed:         now,
	}
	el := s.diskLRU.PushFront(de)
	s.diskByKey[job.key] = el
	addBlockIndex(s.diskByBlock, job.blockHashes, job.key)
	s.diskBytes += fileSize
}

// Lookup finds the longest reusable prefix KV-cache for prompt under fingerprint.
// It always leaves at least 1 trailing token uncached (prefixLen <= len(prompt)-1)
// and requires at least MinPrefixTokens matching tokens.
func (s *Store) Lookup(
	kvCfg *kvcache.KVCache,
	fingerprint string,
	prompt []int32,
) (kv kvcache.KVCacheTensors, prefixLen int, tier HitTier, err error) {
	return s.LookupForInference(kvCfg, fingerprint, prompt, 0)
}

// LookupForInference finds the longest reusable prefix KV-cache for prompt under fingerprint.
//
// When a Tier-1 (VRAM) hit occurs and targetSeqLen > 0, the returned tensors are sliced and
// padded directly on-device via [kvcache.OnDeviceOps.SliceAndPadForInference] (zero host copies!).
// When targetSeqLen <= 0, Tier-1 hits are sliced on-device to exact prefixLen.
func (s *Store) LookupForInference(
	kvCfg *kvcache.KVCache,
	fingerprint string,
	prompt []int32,
	targetSeqLen int,
) (kv kvcache.KVCacheTensors, prefixLen int, tier HitTier, err error) {
	res, err := s.LookupWithDraft(kvCfg, fingerprint, prompt, targetSeqLen, nil)
	if err != nil {
		return nil, 0, HitNone, err
	}
	return res.TargetKV, res.PrefixLen, res.Tier, nil
}

// LookupWithDraft finds the longest reusable prefix KV-cache for prompt under fingerprint
// and, when draftReq is non-nil, independently attempts to restore the matching speculative
// drafter KV-cache from the matched entry across Tier 1 (VRAM) → Tier 2 (RAM) → Tier 3 (Disk).
//
// Target and draft restoration are decoupled: if a prefix rewind can slice the target KV-cache
// but cannot rewind a wrapped sliding-window draft KV-cache (e.g., prefixLen < draftContextLen
// with draftSliceable == false), LookupWithDraft still returns the valid TargetKV and simply
// leaves DraftKV nil so only the drafter resets.
func (s *Store) LookupWithDraft(
	kvCfg *kvcache.KVCache,
	fingerprint string,
	prompt []int32,
	targetSeqLen int,
	draftReq *DraftLookupRequest,
) (LookupResult, error) {
	maxPrefix := len(prompt) - 1
	if kvCfg == nil || maxPrefix < s.minPrefixTokens {
		return LookupResult{}, nil
	}

	promptBlocks := BlockHashes(fingerprint, prompt[:maxPrefix], s.blockSize)

	s.mu.Lock()
	defer s.mu.Unlock()

	// tierRank: VRAM (3) > RAM (2) > Disk (1)
	const (
		tierDisk = 1
		tierRAM  = 2
		tierVRAM = 3
	)
	type candidate struct {
		key       string
		prefixLen int
		rank      int
	}
	var best candidate

	consider := func(key string, entryTokens []int32, sliceable bool, rank int) {
		var matched int
		if sliceable {
			matched = commonPrefixLen(entryTokens, prompt[:maxPrefix])
		} else if len(entryTokens) <= maxPrefix && slices.Equal(entryTokens, prompt[:len(entryTokens)]) {
			matched = len(entryTokens)
		}
		if matched < s.minPrefixTokens {
			return
		}
		if matched > best.prefixLen || (matched == best.prefixLen && rank > best.rank) {
			best = candidate{key: key, prefixLen: matched, rank: rank}
		}
	}

	// Scan from deepest matching block hash down to block 0 (fingerprint root).
	for bi := len(promptBlocks) - 1; bi >= 0; bi-- {
		bh := promptBlocks[bi]
		if best.prefixLen >= (bi+1)*s.blockSize {
			break
		}
		for key := range s.vramByBlock[bh] {
			if el, ok := s.vramByKey[key]; ok {
				e := el.Value.(*vramEntry)
				if e.fingerprint == fingerprint {
					consider(key, e.tokens, e.sliceable, tierVRAM)
				}
			}
		}
		for key := range s.memByBlock[bh] {
			if _, inVRAM := s.vramByKey[key]; inVRAM {
				continue
			}
			if el, ok := s.memByKey[key]; ok {
				e := el.Value.(*memEntry)
				if e.fingerprint == fingerprint {
					consider(key, e.tokens, e.sliceable, tierRAM)
				}
			}
		}
		for key := range s.diskByBlock[bh] {
			if _, inVRAM := s.vramByKey[key]; inVRAM {
				continue
			}
			if _, inMem := s.memByKey[key]; inMem {
				continue
			}
			if el, ok := s.diskByKey[key]; ok {
				e := el.Value.(*diskEntry)
				if e.fingerprint == fingerprint {
					consider(key, e.tokens, e.sliceable, tierDisk)
				}
			}
		}
	}

	if best.prefixLen < s.minPrefixTokens {
		s.misses++
		return LookupResult{}, nil
	}

	// Align a sliceable target prefix hit back to draftContextLen when it falls within the
	// tiny trailing gap (<= MaxGapTokens, e.g. BlockSize) left by the previous turn's final
	// verified block. This allows exact draft restoration even after the draft sliding window wraps.
	alignPrefixForDraft := func(prefix int, targetSliceable bool, draftFp string, draftCtxLen int) int {
		if draftReq == nil || draftReq.MaxGapTokens <= 0 || !targetSliceable {
			return prefix
		}
		if draftCtxLen < s.minPrefixTokens || draftFp != draftReq.Fingerprint {
			return prefix
		}
		if prefix > draftCtxLen && prefix-draftCtxLen <= draftReq.MaxGapTokens {
			return draftCtxLen
		}
		return prefix
	}

	now := time.Now()

	// Tier 1: On-Device VRAM hit (zero host transfer!).
	if best.rank == tierVRAM {
		el := s.vramByKey[best.key]
		e := el.Value.(*vramEntry)
		s.vramLRU.MoveToFront(el)
		e.lastUsed = now

		prefixLen := alignPrefixForDraft(best.prefixLen, e.sliceable, e.draftFingerprint, e.draftContextLen)

		var out kvcache.KVCacheTensors
		var err error
		if s.onDeviceOps != nil {
			if targetSeqLen > 0 {
				out, err = s.onDeviceOps.SliceAndPadForInference(e.kv, len(e.tokens), prefixLen, targetSeqLen)
			} else {
				out, err = s.onDeviceOps.Slice(e.kv, len(e.tokens), prefixLen)
			}
		} else if prefixLen == len(e.tokens) {
			out, err = kvCfg.CloneTensors(e.kv)
		} else {
			out, err = kvCfg.SliceTensors(e.kv, len(e.tokens), prefixLen)
		}
		if err != nil {
			return LookupResult{}, err
		}

		draftOut, draftCtxLen := s.prepareDraftForInference(
			draftReq, e.draftKV, e.draftFingerprint, e.draftContextLen, e.draftSliceable, prefixLen, false,
		)
		s.vramHits++
		return LookupResult{
			TargetKV:        out,
			PrefixLen:       prefixLen,
			Tier:            HitVRAM,
			DraftKV:         draftOut,
			DraftContextLen: draftCtxLen,
		}, nil
	}

	// Tier 2: Host RAM hit.
	if best.rank == tierRAM {
		el := s.memByKey[best.key]
		e := el.Value.(*memEntry)
		s.memLRU.MoveToFront(el)
		e.lastUsed = now

		prefixLen := alignPrefixForDraft(best.prefixLen, e.sliceable, e.draftFingerprint, e.draftContextLen)

		var out kvcache.KVCacheTensors
		var err error
		if s.onDeviceOps != nil && targetSeqLen > 0 {
			out, err = s.onDeviceOps.SliceAndPadForInference(e.kv, len(e.tokens), prefixLen, targetSeqLen)
			// Immediately drop any temporary on-device buffers materialized on the Tier-2
			// Host RAM entry so host-cached tensors never pin VRAM.
			invalidateOnDeviceTensors(e.kv)
		} else if prefixLen == len(e.tokens) {
			out, err = kvCfg.CloneTensors(e.kv)
		} else {
			out, err = kvCfg.SliceTensors(e.kv, len(e.tokens), prefixLen)
		}
		if err != nil {
			return LookupResult{}, err
		}

		draftOut, draftCtxLen := s.prepareDraftForInference(
			draftReq, e.draftKV, e.draftFingerprint, e.draftContextLen, e.draftSliceable, prefixLen, true,
		)
		s.memHits++
		return LookupResult{
			TargetKV:        out,
			PrefixLen:       prefixLen,
			Tier:            HitMemory,
			DraftKV:         draftOut,
			DraftContextLen: draftCtxLen,
		}, nil
	}

	// Tier 3: Disk hit.
	el := s.diskByKey[best.key]
	de := el.Value.(*diskEntry)
	hdr, loadedKV, loadedDraftKV, err := readCacheFile(de.path)
	if err != nil {
		s.removeDiskElementLocked(el, true)
		s.misses++
		return LookupResult{}, nil
	}
	s.diskLRU.MoveToFront(el)
	de.lastUsed = now

	prefixLen := alignPrefixForDraft(best.prefixLen, hdr.Sliceable, hdr.DraftFingerprint, hdr.DraftContextLen)

	var out kvcache.KVCacheTensors
	if s.onDeviceOps != nil && targetSeqLen > 0 {
		out, err = s.onDeviceOps.SliceAndPadForInference(loadedKV, hdr.NumTokens, prefixLen, targetSeqLen)
		// Drop temporary on-device buffers before promoting loadedKV into Tier-2 Host RAM.
		invalidateOnDeviceTensors(loadedKV)
	} else if prefixLen == hdr.NumTokens {
		out, err = kvCfg.CloneTensors(loadedKV)
	} else {
		out, err = kvCfg.SliceTensors(loadedKV, hdr.NumTokens, prefixLen)
	}
	if err != nil {
		finalizeTensors(loadedKV)
		finalizeTensors(loadedDraftKV)
		return LookupResult{}, err
	}

	draftOut, draftCtxLen := s.prepareDraftForInference(
		draftReq, loadedDraftKV, hdr.DraftFingerprint, hdr.DraftContextLen, hdr.DraftSliceable, prefixLen, true,
	)

	// Promote loaded full entry (target + draft) into Tier 2 (RAM) if it fits.
	loadedBytes := kvCfg.ByteSize(loadedKV)
	if len(loadedDraftKV) > 0 {
		loadedBytes += tensorMapByteSize(loadedDraftKV)
	}
	if s.maxMemoryBytes > 0 && loadedBytes <= s.maxMemoryBytes {
		for s.memBytes+loadedBytes > s.maxMemoryBytes && s.memLRU.Len() > 0 {
			s.removeMemElementLocked(s.memLRU.Back())
		}
		me := &memEntry{
			key:              de.key,
			fingerprint:      de.fingerprint,
			tokens:           slices.Clone(de.tokens),
			sliceable:        de.sliceable,
			kv:               loadedKV,
			draftKV:          loadedDraftKV,
			draftFingerprint: hdr.DraftFingerprint,
			draftContextLen:  hdr.DraftContextLen,
			draftSliceable:   hdr.DraftSliceable,
			bytes:            loadedBytes,
			blockHashes:      slices.Clone(de.blockHashes),
			lastUsed:         now,
		}
		mel := s.memLRU.PushFront(me)
		s.memByKey[de.key] = mel
		addBlockIndex(s.memByBlock, me.blockHashes, de.key)
		s.memBytes += loadedBytes
	} else {
		finalizeTensors(loadedKV)
		finalizeTensors(loadedDraftKV)
	}

	s.diskHits++
	return LookupResult{
		TargetKV:        out,
		PrefixLen:       prefixLen,
		Tier:            HitDisk,
		DraftKV:         draftOut,
		DraftContextLen: draftCtxLen,
	}, nil
}

// prepareDraftForInference independently validates and prepares a stored draft KV-cache snapshot
// for inference at prefixLen. Any incompatibility, non-sliceable sliding-window rewind, or
// preparation error returns (nil, 0) without ever failing or discarding the target prefix KV-cache.
func (s *Store) prepareDraftForInference(
	draftReq *DraftLookupRequest,
	storedDraftKV kvcache.KVCacheTensors,
	storedDraftFp string,
	storedDraftCtxLen int,
	storedDraftSliceable bool,
	prefixLen int,
	keepHostOnly bool,
) (kvcache.KVCacheTensors, int) {
	if draftReq == nil || draftReq.KVCache == nil || len(storedDraftKV) == 0 || storedDraftCtxLen <= 0 {
		return nil, 0
	}
	if storedDraftFp != draftReq.Fingerprint {
		return nil, 0
	}

	exactMatch := prefixLen == storedDraftCtxLen
	canRewind := storedDraftSliceable && prefixLen > 0 && prefixLen < storedDraftCtxLen
	if !exactMatch && !canRewind {
		slog.Debug("skipping draft KV restore (rewind past non-sliceable draft sliding window); preserving target prefix cache",
			"prefix_len", prefixLen,
			"draft_context_len", storedDraftCtxLen,
			"draft_sliceable", storedDraftSliceable,
		)
		return nil, 0
	}

	if s.draftOnDeviceOps != nil && draftReq.TargetSeqLen > 0 {
		out, err := s.draftOnDeviceOps.PrepareForInference(storedDraftKV, draftReq.TargetSeqLen)
		if keepHostOnly {
			invalidateOnDeviceTensors(storedDraftKV)
		}
		if err != nil {
			slog.Warn("on-device draft KV prepare failed; preserving target prefix cache", "error", err)
			return nil, 0
		}
		return out, prefixLen
	}

	var out kvcache.KVCacheTensors
	var err error
	if canRewind {
		// storedDraftSliceable was verified above, so slots [0..prefixLen) are linear and lossless.
		out, err = draftReq.KVCache.CompactTensors(storedDraftKV, prefixLen)
	} else {
		out, err = draftReq.KVCache.CloneTensors(storedDraftKV)
	}
	if err != nil {
		slog.Warn("host draft KV prepare failed; preserving target prefix cache", "error", err)
		return nil, 0
	}

	if draftReq.TargetSeqLen > 0 {
		padded, padErr := draftReq.KVCache.PadTensors(out, draftReq.TargetSeqLen)
		if padErr != nil {
			finalizeTensors(out)
			slog.Warn("host draft KV pad failed; preserving target prefix cache", "error", padErr)
			return nil, 0
		}
		for k, oldT := range out {
			if newT, ok := padded[k]; ok && newT != oldT {
				oldT.FinalizeAll()
			}
		}
		out = padded
	}
	return out, prefixLen
}

// BlockHashes returns the chained SHA-256 prefix hashes at boundaries 0, N, 2N, ... <= len(tokens).
// Index 0 is the fingerprint-only root hash (0 tokens); index k covers tokens[0 : k*blockSize].
func BlockHashes(fingerprint string, tokens []int32, blockSize int) []string {
	if blockSize <= 0 {
		blockSize = 512
	}
	numBlocks := len(tokens) / blockSize
	hashes := make([]string, numBlocks+1)

	h := sha256.New()
	_, _ = h.Write([]byte("ollame-kv-v1\x00"))
	_, _ = h.Write([]byte(fingerprint))
	prev := h.Sum(nil)
	hashes[0] = hex.EncodeToString(prev[:16])

	var buf [4]byte
	for b := range numBlocks {
		h.Reset()
		_, _ = h.Write(prev)
		block := tokens[b*blockSize : (b+1)*blockSize]
		for _, tok := range block {
			binary.LittleEndian.PutUint32(buf[:], uint32(tok))
			_, _ = h.Write(buf[:])
		}
		prev = h.Sum(nil)
		hashes[b+1] = hex.EncodeToString(prev[:16])
	}
	return hashes
}

func computeKeys(fingerprint string, tokens []int32, blockSize int, sliceable bool) (entryKey string, indexBlocks []string) {
	allBlocks := BlockHashes(fingerprint, tokens, blockSize)

	h := sha256.New()
	_, _ = h.Write([]byte("exact\x00"))
	_, _ = h.Write([]byte(allBlocks[len(allBlocks)-1]))
	var buf [4]byte
	binary.LittleEndian.PutUint32(buf[:], uint32(len(tokens)))
	_, _ = h.Write(buf[:])
	tailStart := (len(tokens) / blockSize) * blockSize
	for _, tok := range tokens[tailStart:] {
		binary.LittleEndian.PutUint32(buf[:], uint32(tok))
		_, _ = h.Write(buf[:])
	}
	sum := h.Sum(nil)
	entryKey = hex.EncodeToString(sum[:16])

	if sliceable {
		indexBlocks = allBlocks
	} else {
		indexBlocks = []string{allBlocks[len(allBlocks)-1]}
	}
	return entryKey, indexBlocks
}

func commonPrefixLen(a, b []int32) int {
	n := min(len(a), len(b))
	for i := range n {
		if a[i] != b[i] {
			return i
		}
	}
	return n
}

func (s *Store) scanDisk() error {
	entries, err := os.ReadDir(s.dir)
	if err != nil {
		return fmt.Errorf("reading kvcache dir %q: %w", s.dir, err)
	}

	type scanned struct {
		entry   *diskEntry
		modTime time.Time
	}
	var found []scanned

	for _, de := range entries {
		if de.IsDir() || !strings.HasSuffix(de.Name(), ".kvcache") {
			continue
		}
		fullPath := filepath.Join(s.dir, de.Name())
		info, err := de.Info()
		if err != nil {
			continue
		}
		hdr, err := readCacheHeader(fullPath)
		if err != nil {
			_ = os.Remove(fullPath)
			continue
		}
		key, blocks := computeKeys(hdr.Fingerprint, hdr.Tokens, s.blockSize, hdr.Sliceable)
		found = append(found, scanned{
			entry: &diskEntry{
				key:              key,
				path:             fullPath,
				fingerprint:      hdr.Fingerprint,
				tokens:           hdr.Tokens,
				sliceable:        hdr.Sliceable,
				draftFingerprint: hdr.DraftFingerprint,
				draftContextLen:  hdr.DraftContextLen,
				draftSliceable:   hdr.DraftSliceable,
				bytes:            info.Size(),
				blockHashes:      blocks,
				lastUsed:         info.ModTime(),
			},
			modTime: info.ModTime(),
		})
	}

	slices.SortFunc(found, func(a, b scanned) int {
		if a.modTime.After(b.modTime) {
			return -1
		}
		if a.modTime.Before(b.modTime) {
			return 1
		}
		return 0
	})

	for _, item := range found {
		if _, dup := s.diskByKey[item.entry.key]; dup {
			continue
		}
		el := s.diskLRU.PushBack(item.entry)
		s.diskByKey[item.entry.key] = el
		addBlockIndex(s.diskByBlock, item.entry.blockHashes, item.entry.key)
		s.diskBytes += item.entry.bytes
	}

	for s.diskBytes > s.maxDiskBytes && s.diskLRU.Len() > 0 {
		s.removeDiskElementLocked(s.diskLRU.Back(), true)
	}
	return nil
}

func (s *Store) detachVRAMElementLocked(el *list.Element) *vramEntry {
	if el == nil {
		return nil
	}
	e := s.vramLRU.Remove(el).(*vramEntry)
	delete(s.vramByKey, e.key)
	removeBlockIndex(s.vramByBlock, e.blockHashes, e.key)
	s.vramBytes -= e.bytes
	return e
}

func (s *Store) removeVRAMElementLocked(el *list.Element) {
	if e := s.detachVRAMElementLocked(el); e != nil {
		finalizeTensors(e.kv)
		e.kv = nil
		finalizeTensors(e.draftKV)
		e.draftKV = nil
	}
}

func (s *Store) removeMemElementLocked(el *list.Element) {
	if el == nil {
		return
	}
	e := s.memLRU.Remove(el).(*memEntry)
	delete(s.memByKey, e.key)
	removeBlockIndex(s.memByBlock, e.blockHashes, e.key)
	s.memBytes -= e.bytes
	finalizeTensors(e.kv)
	e.kv = nil
	finalizeTensors(e.draftKV)
	e.draftKV = nil
}

func (s *Store) removeDiskElementLocked(el *list.Element, deleteFile bool) {
	if el == nil {
		return
	}
	e := s.diskLRU.Remove(el).(*diskEntry)
	delete(s.diskByKey, e.key)
	removeBlockIndex(s.diskByBlock, e.blockHashes, e.key)
	s.diskBytes -= e.bytes
	if deleteFile {
		_ = os.Remove(e.path)
	}
}

func addBlockIndex(index map[string]map[string]struct{}, blocks []string, key string) {
	for _, b := range blocks {
		set, ok := index[b]
		if !ok {
			set = make(map[string]struct{})
			index[b] = set
		}
		set[key] = struct{}{}
	}
}

func removeBlockIndex(index map[string]map[string]struct{}, blocks []string, key string) {
	for _, b := range blocks {
		if set, ok := index[b]; ok {
			delete(set, key)
			if len(set) == 0 {
				delete(index, b)
			}
		}
	}
}

func cloneHostMap(src kvcache.KVCacheTensors) (kvcache.KVCacheTensors, error) {
	out := make(kvcache.KVCacheTensors, len(src))
	for k, t := range src {
		if t == nil {
			continue
		}
		cloned, err := t.LocalClone()
		if err != nil {
			finalizeTensors(out)
			return nil, err
		}
		out[k] = cloned
	}
	return out, nil
}

func tensorMapByteSize(kv kvcache.KVCacheTensors) int64 {
	var total int64
	for _, t := range kv {
		if t != nil {
			total += t.Shape().ByteSize()
		}
	}
	return total
}

func finalizeTensors(kv kvcache.KVCacheTensors) {
	for _, t := range kv {
		if t != nil {
			t.FinalizeAll()
		}
	}
}

// moveTensorsToLocal ensures every tensor in kv is materialized in local host memory
// and immediately releases any on-device buffer via InvalidateOnDevice().
func moveTensorsToLocal(kv kvcache.KVCacheTensors) error {
	for _, t := range kv {
		if t == nil {
			continue
		}
		if err := t.ToLocal(); err != nil {
			return err
		}
	}
	return nil
}

// invalidateOnDeviceTensors releases any on-device buffers cached on host-backed tensors
// in kv, ensuring Tier-2 (Host RAM) entries never pin device VRAM after being passed to
// on-device slice/pad graphs.
func invalidateOnDeviceTensors(kv kvcache.KVCacheTensors) {
	for _, t := range kv {
		if t != nil && t.HasLocal() {
			_ = t.InvalidateOnDevice()
		}
	}
}
