// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"log/slog"
	"net"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/gomlx/compute/support/humanize"
	"github.com/gomlx/ollame/internal/config"
	"github.com/gomlx/ollame/internal/engine"
	"github.com/gomlx/ollame/internal/server"
)

func cmdServe(args []string) error {
	paths := config.DefaultPaths()
	cfg, err := config.LoadServerConfig(paths)
	if err != nil {
		return err
	}

	fs := flag.NewFlagSet("serve", flag.ContinueOnError)
	addrFlag := fs.String("addr", cfg.Host, "Address to listen on (host:port)")
	backendFlag := fs.String("backend", cfg.Backend, "Compute backend ('auto', 'cuda', 'go', 'mlx:dynamic')")
	keepAliveFlag := fs.String("keep-alive", cfg.KeepAlive.String(), "Idle duration before unloading a model (e.g. 5m, 0, -1)")
	maxLoadedFlag := fs.Int("max-loaded", cfg.MaxLoadedModels, "Maximum number of models kept loaded simultaneously")
	numCtxFlag := fs.Int("num-ctx", cfg.DefaultNumCtx, "Default context window length")
	kvDTypeFlag := fs.String("kv-dtype", cfg.DefaultKVDType, "Default KV-cache dtype ('auto', 'f16', 'bf16', 'f32'; 'auto' uses f16 for Float32-compute GGUFs)")
	kvBlockFlag := fs.Int("kv-block-size", cfg.KVCacheBlockSize, "Token chunk size for rolling prefix KV-cache hashes")
	kvVRAMFlag := fs.String("kv-max-vram", humanize.Bytes(cfg.KVCacheMaxVRAM), "Max on-device VRAM for Tier-1 prefix KV-cache (e.g. 512MiB, 0)")
	kvMemFlag := fs.String("kv-max-memory", humanize.Bytes(cfg.KVCacheMaxMemory), "Max host RAM for Tier-2 prefix KV-cache (e.g. 2GiB, 0)")
	kvDiskFlag := fs.String("kv-max-disk", humanize.Bytes(cfg.KVCacheMaxDisk), "Max disk for Tier-3 prefix KV-cache (e.g. 16GiB, 0)")
	debugFlag := fs.Bool("debug", false, "Enable debug logging")
	if err := fs.Parse(args); err != nil {
		return err
	}

	level := slog.LevelInfo
	if *debugFlag {
		level = slog.LevelDebug
	}
	slog.SetDefault(slog.New(slog.NewTextHandler(os.Stderr, &slog.HandlerOptions{Level: level})))

	cfg.Host = *addrFlag
	cfg.Backend = *backendFlag
	if d, err := config.ParseDuration(*keepAliveFlag); err != nil {
		return fmt.Errorf("invalid --keep-alive: %w", err)
	} else {
		cfg.KeepAlive = d
	}
	cfg.MaxLoadedModels = *maxLoadedFlag
	cfg.DefaultNumCtx = *numCtxFlag
	cfg.DefaultKVDType = *kvDTypeFlag
	cfg.KVCacheBlockSize = *kvBlockFlag
	if b, err := config.ParseByteSize(*kvVRAMFlag); err != nil {
		return fmt.Errorf("invalid --kv-max-vram: %w", err)
	} else {
		cfg.KVCacheMaxVRAM = b
	}
	if b, err := config.ParseByteSize(*kvMemFlag); err != nil {
		return fmt.Errorf("invalid --kv-max-memory: %w", err)
	} else {
		cfg.KVCacheMaxMemory = b
	}
	if b, err := config.ParseByteSize(*kvDiskFlag); err != nil {
		return fmt.Errorf("invalid --kv-max-disk: %w", err)
	} else {
		cfg.KVCacheMaxDisk = b
	}

	eng := engine.New(paths, cfg)
	defer eng.Close()

	srv := server.New(eng, version)
	listenAddr := server.ListenAndServeAddr(cfg.Host)
	ln, err := net.Listen("tcp", listenAddr)
	if err != nil {
		return fmt.Errorf("listening on %s: %w", listenAddr, err)
	}

	httpSrv := &http.Server{
		Handler:           srv.Handler(),
		ReadHeaderTimeout: 30 * time.Second,
	}

	fmt.Fprintf(os.Stderr, "Ollame %s listening on http://%s\n", version, ln.Addr().String())
	fmt.Fprintf(os.Stderr, "  Backend:     %s (excluding xla/onnx)\n", cfg.Backend)
	fmt.Fprintf(os.Stderr, "  Config dir:  %s\n", paths.ConfigDir)
	fmt.Fprintf(os.Stderr, "  Cache dir:   %s\n", paths.CacheDir)
	fmt.Fprintf(os.Stderr, "  KV-cache:    block=%d tokens, max_vram=%s, max_ram=%s, max_disk=%s\n",
		cfg.KVCacheBlockSize, humanize.Bytes(cfg.KVCacheMaxVRAM), humanize.Bytes(cfg.KVCacheMaxMemory), humanize.Bytes(cfg.KVCacheMaxDisk))

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	errCh := make(chan error, 1)
	go func() {
		errCh <- httpSrv.Serve(ln)
	}()

	select {
	case <-ctx.Done():
		fmt.Fprintln(os.Stderr, "\nShutting down Ollame server...")
		shutdownCtx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		_ = httpSrv.Shutdown(shutdownCtx)
		return nil
	case err := <-errCh:
		if errors.Is(err, http.ErrServerClosed) {
			return nil
		}
		return err
	}
}
