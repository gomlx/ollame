// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

// Package kvstore implements a two-tier (in-memory LRU + on-disk LRU) prefix KV-cache
// for LLM inference.
//
// How prefix lookup works:
//   - Token sequences are hashed in chained blocks of BlockSize tokens (default 512) using
//     SHA-256, salted with a model configuration fingerprint (model spec, GGUF file, dtypes,
//     context size) so incompatible snapshots never collide.
//   - For sliceable attention models (no linear-attention recurrent layers and no wrapped
//     sliding window), a cached snapshot of length L is indexed at every N-token block
//     boundary [0, N, 2N, ...] up to L and can be truncated (sliced) to any shared token
//     prefix P < L via [kvcache.KVCache.SliceTensors].
//   - For non-sliceable models (such as Qwen3.5's hybrid Gated DeltaNet or Muse Glimmer
//     once past its sliding window), checkpoints captured at every N-token chunk boundary
//     and turn end are indexed by their exact prefix hash and restored verbatim.
//   - Lookup always leaves at least 1 trailing prompt token uncached so the final prefill
//     pass produces fresh next-token logits (and speculative draft hidden states) without
//     persisting vocab-sized logits.
package kvstore

import (
	"container/list"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/gomlx/gomlx/ml/layers/attention/kvcache"
)

// Options configures a prefix KV-cache [Store].
type Options struct {
	// Dir is the on-disk persistence directory (e.g. ~/.cache/ollame/<model>/kvcache).
	// If empty or MaxDiskBytes <= 0, disk persistence is disabled.
	Dir string
	// BlockSize is the token chunk interval N for rolling prefix block hashes (default 512).
	BlockSize int
	// MaxMemoryBytes bounds total host-memory tensor bytes kept in the RAM LRU tier.
	MaxMemoryBytes int64
	// MaxDiskBytes bounds total bytes stored in Dir on disk (0 disables disk caching).
	MaxDiskBytes int64
}

// Stats summarizes current occupancy and hit/miss counters for a [Store].
type Stats struct {
	Dir            string `json:"dir,omitempty"`
	BlockSize      int    `json:"block_size"`
	MemoryEntries  int    `json:"memory_entries"`
	MemoryBytes    int64  `json:"memory_bytes"`
	MaxMemoryBytes int64  `json:"max_memory_bytes"`
	DiskEntries    int    `json:"disk_entries"`
	DiskBytes      int64  `json:"disk_bytes"`
	MaxDiskBytes   int64  `json:"max_disk_bytes"`
	MemoryHits     int64  `json:"memory_hits"`
	DiskHits       int64  `json:"disk_hits"`
	Misses         int64  `json:"misses"`
}

// HitTier identifies where a prefix KV-cache match was served from.
type HitTier string

const (
	HitNone   HitTier = ""
	HitMemory HitTier = "memory"
	HitDisk   HitTier = "disk"
)

type memEntry struct {
	key         string
	fingerprint string
	tokens      []int32
	sliceable   bool
	kv          kvcache.KVCacheTensors
	bytes       int64
	blockHashes []string
	lastUsed    time.Time
}

type diskEntry struct {
	key         string
	path        string
	fingerprint string
	tokens      []int32
	sliceable   bool
	bytes       int64
	blockHashes []string
	lastUsed    time.Time
}

// Store is a goroutine-safe two-tier (RAM + disk) prefix KV-cache store.
type Store struct {
	mu             sync.Mutex
	dir            string
	blockSize      int
	maxMemoryBytes int64
	maxDiskBytes   int64

	// Memory tier (front = most recently used).
	memLRU      *list.List
	memByKey    map[string]*list.Element
	memByBlock  map[string]map[string]struct{}
	memBytes    int64

	// Disk tier (front = most recently used).
	diskLRU     *list.List
	diskByKey   map[string]*list.Element
	diskByBlock map[string]map[string]struct{}
	diskBytes   int64

	memHits  int64
	diskHits int64
	misses   int64
}

// New creates a Store and, if disk persistence is enabled, indexes any existing
// *.kvcache files in opts.Dir by reading only their lightweight headers.
func New(opts Options) (*Store, error) {
	blockSize := opts.BlockSize
	if blockSize <= 0 {
		blockSize = 512
	}
	s := &Store{
		dir:            opts.Dir,
		blockSize:      blockSize,
		maxMemoryBytes: max(opts.MaxMemoryBytes, 0),
		maxDiskBytes:   max(opts.MaxDiskBytes, 0),
		memLRU:         list.New(),
		memByKey:       make(map[string]*list.Element),
		memByBlock:     make(map[string]map[string]struct{}),
		diskLRU:        list.New(),
		diskByKey:      make(map[string]*list.Element),
		diskByBlock:    make(map[string]map[string]struct{}),
	}

	if s.diskEnabled() {
		if err := os.MkdirAll(s.dir, 0o755); err != nil {
			return nil, fmt.Errorf("creating kvcache dir %q: %w", s.dir, err)
		}
		if err := s.scanDisk(); err != nil {
			return nil, err
		}
	}
	return s, nil
}

func (s *Store) diskEnabled() bool {
	return s.dir != "" && s.maxDiskBytes > 0
}

// BlockSize returns the configured chunk-hash block size N.
func (s *Store) BlockSize() int {
	return s.blockSize
}

// Close releases all tensors held in the RAM tier (on-disk files are preserved).
func (s *Store) Close() {
	s.mu.Lock()
	defer s.mu.Unlock()
	for el := s.memLRU.Front(); el != nil; el = el.Next() {
		e := el.Value.(*memEntry)
		finalizeTensors(e.kv)
		e.kv = nil
	}
	s.memLRU.Init()
	clear(s.memByKey)
	clear(s.memByBlock)
	s.memBytes = 0
}

// Clear removes all entries from both RAM and disk.
func (s *Store) Clear() error {
	s.mu.Lock()
	defer s.mu.Unlock()

	for el := s.memLRU.Front(); el != nil; el = el.Next() {
		finalizeTensors(el.Value.(*memEntry).kv)
	}
	s.memLRU.Init()
	clear(s.memByKey)
	clear(s.memByBlock)
	s.memBytes = 0

	var firstErr error
	for el := s.diskLRU.Front(); el != nil; el = el.Next() {
		e := el.Value.(*diskEntry)
		if err := os.Remove(e.path); err != nil && !os.IsNotExist(err) && firstErr == nil {
			firstErr = err
		}
	}
	s.diskLRU.Init()
	clear(s.diskByKey)
	clear(s.diskByBlock)
	s.diskBytes = 0
	return firstErr
}

// Stats returns a snapshot of the store's current usage and hit/miss statistics.
func (s *Store) Stats() Stats {
	s.mu.Lock()
	defer s.mu.Unlock()
	return Stats{
		Dir:            s.dir,
		BlockSize:      s.blockSize,
		MemoryEntries:  s.memLRU.Len(),
		MemoryBytes:    s.memBytes,
		MaxMemoryBytes: s.maxMemoryBytes,
		DiskEntries:    s.diskLRU.Len(),
		DiskBytes:      s.diskBytes,
		MaxDiskBytes:   s.maxDiskBytes,
		MemoryHits:     s.memHits,
		DiskHits:       s.diskHits,
		Misses:         s.misses,
	}
}

// Put compacts kv to len(tokens) active tokens and stores it in the RAM and/or disk tiers.
//
// The caller retains ownership of kv; Put makes a compacted host-memory copy via kvCfg.CompactTensors.
func (s *Store) Put(kvCfg *kvcache.KVCache, fingerprint string, tokens []int32, kv kvcache.KVCacheTensors) error {
	if kvCfg == nil || len(tokens) == 0 || len(kv) == 0 {
		return nil
	}
	if s.maxMemoryBytes <= 0 && !s.diskEnabled() {
		return nil
	}

	compacted, err := kvCfg.CompactTensors(kv, len(tokens))
	if err != nil {
		return err
	}
	entryBytes := kvCfg.ByteSize(compacted)
	sliceable := kvCfg.IsSliceable(len(tokens))
	key, blocks := computeKeys(fingerprint, tokens, s.blockSize, sliceable)
	tokCopy := slices.Clone(tokens)

	s.mu.Lock()
	defer s.mu.Unlock()

	now := time.Now()
	storedInMem := false

	// 1. Insert or refresh in RAM tier if it fits within MaxMemoryBytes.
	if s.maxMemoryBytes > 0 && entryBytes <= s.maxMemoryBytes {
		if existingEl, ok := s.memByKey[key]; ok {
			s.removeMemElementLocked(existingEl)
		}
		for s.memBytes+entryBytes > s.maxMemoryBytes && s.memLRU.Len() > 0 {
			s.removeMemElementLocked(s.memLRU.Back())
		}
		me := &memEntry{
			key:         key,
			fingerprint: fingerprint,
			tokens:      tokCopy,
			sliceable:   sliceable,
			kv:          compacted,
			bytes:       entryBytes,
			blockHashes: blocks,
			lastUsed:    now,
		}
		el := s.memLRU.PushFront(me)
		s.memByKey[key] = el
		addBlockIndex(s.memByBlock, blocks, key)
		s.memBytes += entryBytes
		storedInMem = true
	}

	// 2. Persist to disk tier if enabled and entry fits within MaxDiskBytes.
	if s.diskEnabled() && entryBytes <= s.maxDiskBytes {
		if existingEl, ok := s.diskByKey[key]; ok {
			s.diskLRU.MoveToFront(existingEl)
			existingEl.Value.(*diskEntry).lastUsed = now
		} else {
			path := filepath.Join(s.dir, key+".kvcache")
			fileSize, writeErr := writeCacheFile(path, fingerprint, tokCopy, sliceable, compacted)
			if writeErr != nil {
				if !storedInMem {
					finalizeTensors(compacted)
				}
				return writeErr
			}
			for s.diskBytes+fileSize > s.maxDiskBytes && s.diskLRU.Len() > 0 {
				s.removeDiskElementLocked(s.diskLRU.Back(), true)
			}
			de := &diskEntry{
				key:         key,
				path:        path,
				fingerprint: fingerprint,
				tokens:      tokCopy,
				sliceable:   sliceable,
				bytes:       fileSize,
				blockHashes: blocks,
				lastUsed:    now,
			}
			el := s.diskLRU.PushFront(de)
			s.diskByKey[key] = el
			addBlockIndex(s.diskByBlock, blocks, key)
			s.diskBytes += fileSize
		}
	}

	if !storedInMem {
		finalizeTensors(compacted)
	}
	return nil
}

// Lookup finds the longest reusable prefix KV-cache for prompt under fingerprint.
//
// It always leaves at least 1 trailing token uncached (prefixLen <= len(prompt)-1) so
// the caller can run prefill on prompt[prefixLen:] to compute fresh logits for the next token.
//
// Returns a freshly owned copy of the matching KV cache tensors (already sliced to prefixLen
// when reusing a longer sliceable snapshot), the matched prefix length, and which tier
// served the hit. Returns (nil, 0, HitNone, nil) on a cache miss.
func (s *Store) Lookup(
	kvCfg *kvcache.KVCache,
	fingerprint string,
	prompt []int32,
) (kv cacheTensors, prefixLen int, tier HitTier, err error) {
	maxPrefix := len(prompt) - 1
	if kvCfg == nil || maxPrefix <= 0 {
		return nil, 0, HitNone, nil
	}

	promptBlocks := BlockHashes(fingerprint, prompt[:maxPrefix], s.blockSize)

	s.mu.Lock()
	defer s.mu.Unlock()

	type candidate struct {
		key       string
		prefixLen int
		fromDisk  bool
	}
	var best candidate

	consider := func(key string, entryTokens []int32, sliceable bool, fromDisk bool) {
		var matched int
		if sliceable {
			matched = commonPrefixLen(entryTokens, prompt[:maxPrefix])
		} else if len(entryTokens) <= maxPrefix && slices.Equal(entryTokens, prompt[:len(entryTokens)]) {
			matched = len(entryTokens)
		}
		if matched <= 0 {
			return
		}
		// Prefer longer prefix; break ties in favor of RAM over disk.
		if matched > best.prefixLen || (matched == best.prefixLen && best.fromDisk && !fromDisk) {
			best = candidate{key: key, prefixLen: matched, fromDisk: fromDisk}
		}
	}

	// Scan from deepest matching block hash down to block 0 (model-fingerprint root).
	for bi := len(promptBlocks) - 1; bi >= 0; bi-- {
		bh := promptBlocks[bi]
		// Stop descending once no shorter block could beat our current best match
		// (only safe when best.prefixLen >= (bi+1)*blockSize).
		if best.prefixLen >= (bi+1)*s.blockSize {
			break
		}
		for key := range s.memByBlock[bh] {
			if el, ok := s.memByKey[key]; ok {
				e := el.Value.(*memEntry)
				if e.fingerprint == fingerprint {
					consider(key, e.tokens, e.sliceable, false)
				}
			}
		}
		for key := range s.diskByBlock[bh] {
			if _, inMem := s.memByKey[key]; inMem {
				continue
			}
			if el, ok := s.diskByKey[key]; ok {
				e := el.Value.(*diskEntry)
				if e.fingerprint == fingerprint {
					consider(key, e.tokens, e.sliceable, true)
				}
			}
		}
	}

	if best.prefixLen <= 0 {
		s.misses++
		return nil, 0, HitNone, nil
	}

	now := time.Now()
	if !best.fromDisk {
		el := s.memByKey[best.key]
		e := el.Value.(*memEntry)
		s.memLRU.MoveToFront(el)
		e.lastUsed = now

		var out kvcache.KVCacheTensors
		if best.prefixLen == len(e.tokens) {
			out, err = kvCfg.CloneTensors(e.kv)
		} else {
			out, err = kvCfg.SliceTensors(e.kv, len(e.tokens), best.prefixLen)
		}
		if err != nil {
			return nil, 0, HitNone, err
		}
		s.memHits++
		return out, best.prefixLen, HitMemory, nil
	}

	// Load from disk tier.
	el := s.diskByKey[best.key]
	de := el.Value.(*diskEntry)
	hdr, loadedKV, err := readCacheFile(de.path)
	if err != nil {
		// Corrupted or vanished disk entry: drop from index and treat as miss.
		s.removeDiskElementLocked(el, true)
		s.misses++
		return nil, 0, HitNone, nil
	}
	s.diskLRU.MoveToFront(el)
	de.lastUsed = now

	var out kvcache.KVCacheTensors
	if best.prefixLen == hdr.NumTokens {
		out, err = kvCfg.CloneTensors(loadedKV)
	} else {
		out, err = kvCfg.SliceTensors(loadedKV, hdr.NumTokens, best.prefixLen)
	}
	if err != nil {
		finalizeTensors(loadedKV)
		return nil, 0, HitNone, err
	}

	// Promote loaded full entry into RAM tier if it fits.
	loadedBytes := kvCfg.ByteSize(loadedKV)
	if s.maxMemoryBytes > 0 && loadedBytes <= s.maxMemoryBytes {
		for s.memBytes+loadedBytes > s.maxMemoryBytes && s.memLRU.Len() > 0 {
			s.removeMemElementLocked(s.memLRU.Back())
		}
		me := &memEntry{
			key:         de.key,
			fingerprint: de.fingerprint,
			tokens:      slices.Clone(de.tokens),
			sliceable:   de.sliceable,
			kv:          loadedKV,
			bytes:       loadedBytes,
			blockHashes: slices.Clone(de.blockHashes),
			lastUsed:    now,
		}
		mel := s.memLRU.PushFront(me)
		s.memByKey[de.key] = mel
		addBlockIndex(s.memByBlock, me.blockHashes, de.key)
		s.memBytes += loadedBytes
	} else {
		finalizeTensors(loadedKV)
	}

	s.diskHits++
	return out, best.prefixLen, HitDisk, nil
}

type cacheTensors = kvcache.KVCacheTensors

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

	// Exact entry key hashes the deepest full block + any remaining tail + exact token count.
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
		// Sliceable entries can serve prefixes at any block boundary [0..m].
		indexBlocks = allBlocks
	} else {
		// Non-sliceable entries can only be matched at their exact full length,
		// which sits under their deepest full block boundary allBlocks[m].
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
			// Remove leftover corrupted file.
			_ = os.Remove(fullPath)
			continue
		}
		key, blocks := computeKeys(hdr.Fingerprint, hdr.Tokens, s.blockSize, hdr.Sliceable)
		found = append(found, scanned{
			entry: &diskEntry{
				key:         key,
				path:        fullPath,
				fingerprint: hdr.Fingerprint,
				tokens:      hdr.Tokens,
				sliceable:   hdr.Sliceable,
				bytes:       info.Size(),
				blockHashes: blocks,
				lastUsed:    info.ModTime(),
			},
			modTime: info.ModTime(),
		})
	}

	// Order most-recent first so PushBack preserves MRU->LRU ordering.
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

func finalizeTensors(kv kvcache.KVCacheTensors) {
	for _, t := range kv {
		if t != nil {
			t.FinalizeAll()
		}
	}
}
