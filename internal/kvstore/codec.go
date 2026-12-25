// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package kvstore

import (
	"bufio"
	"encoding/binary"
	"fmt"
	"io"
	"os"
	"slices"

	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/gomlx/core/tensors"
	"github.com/gomlx/gomlx/ml/layers/attention/kvcache"
)

const (
	fileMagic     = "OKVC"
	fileVersionV1 = uint32(1)
	fileVersionV2 = uint32(2)
	fileVersion   = fileVersionV2
)

type diskHeader struct {
	Fingerprint      string
	NumTokens        int
	Sliceable        bool
	Tokens           []int32
	NumTensors       int
	DraftFingerprint string
	DraftContextLen  int
	DraftSliceable   bool
	NumDraftTensors  int
}

type diskDraftPayload struct {
	fingerprint string
	contextLen  int
	sliceable   bool
	kv          kvcache.KVCacheTensors
}

func writeCacheFile(
	path, fingerprint string,
	tokens []int32,
	sliceable bool,
	kv kvcache.KVCacheTensors,
	draft *diskDraftPayload,
) (int64, error) {
	tmpPath := path + ".tmp"
	f, err := os.Create(tmpPath)
	if err != nil {
		return 0, fmt.Errorf("creating temp kvcache file %q: %w", tmpPath, err)
	}
	cleanup := func() {
		_ = f.Close()
		_ = os.Remove(tmpPath)
	}

	bw := bufio.NewWriterSize(f, 256*1024)
	var draftFp string
	var draftCtxLen int
	var draftSliceable bool
	var draftKV kvcache.KVCacheTensors
	if draft != nil && len(draft.kv) > 0 && draft.contextLen > 0 {
		draftFp = draft.fingerprint
		draftCtxLen = draft.contextLen
		draftSliceable = draft.sliceable
		draftKV = draft.kv
	}

	if err := writeHeader(bw, fingerprint, tokens, sliceable, len(kv), draftFp, draftCtxLen, draftSliceable, len(draftKV)); err != nil {
		cleanup()
		return 0, err
	}
	if err := writeTensorMap(bw, kv); err != nil {
		cleanup()
		return 0, err
	}
	if len(draftKV) > 0 {
		if err := writeTensorMap(bw, draftKV); err != nil {
			cleanup()
			return 0, err
		}
	}

	if err := bw.Flush(); err != nil {
		cleanup()
		return 0, err
	}
	info, err := f.Stat()
	if err != nil {
		cleanup()
		return 0, err
	}
	fileSize := info.Size()
	if err := f.Close(); err != nil {
		_ = os.Remove(tmpPath)
		return 0, err
	}
	if err := os.Rename(tmpPath, path); err != nil {
		_ = os.Remove(tmpPath)
		return 0, err
	}
	return fileSize, nil
}

func writeTensorMap(bw *bufio.Writer, kv kvcache.KVCacheTensors) error {
	keys := make([]string, 0, len(kv))
	for k := range kv {
		keys = append(keys, k)
	}
	slices.Sort(keys)

	for _, k := range keys {
		t := kv[k]
		if t == nil {
			return fmt.Errorf("nil tensor for key %q", k)
		}
		if err := writeString(bw, k); err != nil {
			return err
		}
		sh := t.Shape()
		if err := binary.Write(bw, binary.LittleEndian, uint32(sh.DType)); err != nil {
			return err
		}
		if err := binary.Write(bw, binary.LittleEndian, uint32(len(sh.Dimensions))); err != nil {
			return err
		}
		for _, d := range sh.Dimensions {
			if err := binary.Write(bw, binary.LittleEndian, int32(d)); err != nil {
				return err
			}
		}
		byteSize := uint64(sh.ByteSize())
		if err := binary.Write(bw, binary.LittleEndian, byteSize); err != nil {
			return err
		}
		var writeErr error
		if err := t.ConstBytes(func(data []byte) {
			if uint64(len(data)) != byteSize {
				writeErr = fmt.Errorf("tensor %q byte size mismatch: got %d, want %d", k, len(data), byteSize)
				return
			}
			_, writeErr = bw.Write(data)
		}); err != nil {
			return err
		}
		if writeErr != nil {
			return writeErr
		}
	}
	return nil
}

func readCacheHeader(path string) (diskHeader, error) {
	f, err := os.Open(path)
	if err != nil {
		return diskHeader{}, err
	}
	defer f.Close()
	return decodeHeader(bufio.NewReader(f))
}

func readCacheFile(path string) (diskHeader, kvcache.KVCacheTensors, kvcache.KVCacheTensors, error) {
	f, err := os.Open(path)
	if err != nil {
		return diskHeader{}, nil, nil, err
	}
	defer f.Close()

	br := bufio.NewReaderSize(f, 256*1024)
	hdr, err := decodeHeader(br)
	if err != nil {
		return diskHeader{}, nil, nil, err
	}

	kv, err := readTensorMap(br, hdr.NumTensors, path)
	if err != nil {
		return diskHeader{}, nil, nil, err
	}

	var draftKV kvcache.KVCacheTensors
	if hdr.NumDraftTensors > 0 {
		draftKV, err = readTensorMap(br, hdr.NumDraftTensors, path)
		if err != nil {
			finalizeTensors(kv)
			return diskHeader{}, nil, nil, err
		}
	}
	return hdr, kv, draftKV, nil
}

func readTensorMap(br *bufio.Reader, count int, path string) (kvcache.KVCacheTensors, error) {
	kv := make(kvcache.KVCacheTensors, count)
	cleanup := func() {
		for _, t := range kv {
			if t != nil {
				t.FinalizeAll()
			}
		}
	}

	for range count {
		key, err := readString(br)
		if err != nil {
			cleanup()
			return nil, err
		}
		var dtypeRaw uint32
		if err := binary.Read(br, binary.LittleEndian, &dtypeRaw); err != nil {
			cleanup()
			return nil, err
		}
		var rank uint32
		if err := binary.Read(br, binary.LittleEndian, &rank); err != nil {
			cleanup()
			return nil, err
		}
		if rank > 16 {
			cleanup()
			return nil, fmt.Errorf("invalid tensor rank %d in %q", rank, path)
		}
		dims := make([]int, rank)
		for i := range rank {
			var d int32
			if err := binary.Read(br, binary.LittleEndian, &d); err != nil {
				cleanup()
				return nil, err
			}
			dims[i] = int(d)
		}
		var byteSize uint64
		if err := binary.Read(br, binary.LittleEndian, &byteSize); err != nil {
			cleanup()
			return nil, err
		}

		sh := shapes.Make(dtypes.DType(dtypeRaw), dims...)
		if uint64(sh.ByteSize()) != byteSize {
			cleanup()
			return nil, fmt.Errorf("tensor %q size mismatch: header=%d, shape=%d", key, byteSize, sh.ByteSize())
		}
		t := tensors.FromShape(sh)
		var readErr error
		if err := t.MutableBytes(func(dst []byte) {
			_, readErr = io.ReadFull(br, dst)
		}); err != nil {
			t.FinalizeAll()
			cleanup()
			return nil, err
		}
		if readErr != nil {
			t.FinalizeAll()
			cleanup()
			return nil, readErr
		}
		kv[key] = t
	}
	return kv, nil
}

func writeHeader(
	w io.Writer,
	fingerprint string,
	tokens []int32,
	sliceable bool,
	numTensors int,
	draftFingerprint string,
	draftContextLen int,
	draftSliceable bool,
	numDraftTensors int,
) error {
	if _, err := io.WriteString(w, fileMagic); err != nil {
		return err
	}
	if err := binary.Write(w, binary.LittleEndian, fileVersion); err != nil {
		return err
	}
	if err := writeString(w, fingerprint); err != nil {
		return err
	}
	if err := binary.Write(w, binary.LittleEndian, uint32(len(tokens))); err != nil {
		return err
	}
	var sl uint8
	if sliceable {
		sl = 1
	}
	if err := binary.Write(w, binary.LittleEndian, sl); err != nil {
		return err
	}
	if err := binary.Write(w, binary.LittleEndian, uint32(numTensors)); err != nil {
		return err
	}
	for _, tok := range tokens {
		if err := binary.Write(w, binary.LittleEndian, tok); err != nil {
			return err
		}
	}
	// Version 2 draft metadata section.
	if err := writeString(w, draftFingerprint); err != nil {
		return err
	}
	if err := binary.Write(w, binary.LittleEndian, uint32(max(draftContextLen, 0))); err != nil {
		return err
	}
	var dsl uint8
	if draftSliceable {
		dsl = 1
	}
	if err := binary.Write(w, binary.LittleEndian, dsl); err != nil {
		return err
	}
	if err := binary.Write(w, binary.LittleEndian, uint32(max(numDraftTensors, 0))); err != nil {
		return err
	}
	return nil
}

func decodeHeader(r io.Reader) (diskHeader, error) {
	var magic [4]byte
	if _, err := io.ReadFull(r, magic[:]); err != nil {
		return diskHeader{}, err
	}
	if string(magic[:]) != fileMagic {
		return diskHeader{}, fmt.Errorf("invalid kvcache magic %q", string(magic[:]))
	}
	var ver uint32
	if err := binary.Read(r, binary.LittleEndian, &ver); err != nil {
		return diskHeader{}, err
	}
	if ver != fileVersionV1 && ver != fileVersionV2 {
		return diskHeader{}, fmt.Errorf("unsupported kvcache version %d", ver)
	}
	fp, err := readString(r)
	if err != nil {
		return diskHeader{}, err
	}
	var numTokens uint32
	if err := binary.Read(r, binary.LittleEndian, &numTokens); err != nil {
		return diskHeader{}, err
	}
	if numTokens > 1<<24 {
		return diskHeader{}, fmt.Errorf("unreasonable token count %d", numTokens)
	}
	var sl uint8
	if err := binary.Read(r, binary.LittleEndian, &sl); err != nil {
		return diskHeader{}, err
	}
	var numTensors uint32
	if err := binary.Read(r, binary.LittleEndian, &numTensors); err != nil {
		return diskHeader{}, err
	}
	tokens := make([]int32, numTokens)
	if err := binary.Read(r, binary.LittleEndian, tokens); err != nil {
		return diskHeader{}, err
	}
	hdr := diskHeader{
		Fingerprint: fp,
		NumTokens:   int(numTokens),
		Sliceable:   sl != 0,
		Tokens:      tokens,
		NumTensors:  int(numTensors),
	}
	if ver >= fileVersionV2 {
		draftFp, err := readString(r)
		if err != nil {
			return diskHeader{}, err
		}
		var draftCtxLen uint32
		if err := binary.Read(r, binary.LittleEndian, &draftCtxLen); err != nil {
			return diskHeader{}, err
		}
		if draftCtxLen > 1<<24 {
			return diskHeader{}, fmt.Errorf("unreasonable draft context len %d", draftCtxLen)
		}
		var dsl uint8
		if err := binary.Read(r, binary.LittleEndian, &dsl); err != nil {
			return diskHeader{}, err
		}
		var numDraftTensors uint32
		if err := binary.Read(r, binary.LittleEndian, &numDraftTensors); err != nil {
			return diskHeader{}, err
		}
		hdr.DraftFingerprint = draftFp
		hdr.DraftContextLen = int(draftCtxLen)
		hdr.DraftSliceable = dsl != 0
		hdr.NumDraftTensors = int(numDraftTensors)
	}
	return hdr, nil
}

func writeString(w io.Writer, s string) error {
	if err := binary.Write(w, binary.LittleEndian, uint32(len(s))); err != nil {
		return err
	}
	_, err := io.WriteString(w, s)
	return err
}

func readString(r io.Reader) (string, error) {
	var n uint32
	if err := binary.Read(r, binary.LittleEndian, &n); err != nil {
		return "", err
	}
	if n > 1<<20 {
		return "", fmt.Errorf("string too long (%d bytes)", n)
	}
	buf := make([]byte, n)
	if _, err := io.ReadFull(r, buf); err != nil {
		return "", err
	}
	return string(buf), nil
}
