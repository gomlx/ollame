// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package main

import (
	"context"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"slices"
	"strings"
	"syscall"
	"text/tabwriter"
	"time"

	"github.com/gomlx/compute/support/humanize"
	"github.com/gomlx/ollame/client"
	"github.com/gomlx/ollame/internal/config"
	"github.com/gomlx/ollame/internal/registry"
)

func cmdPull(args []string) error {
	fs := flag.NewFlagSet("pull", flag.ContinueOnError)
	hostFlag := fs.String("host", "", "Ollame server URL")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() < 1 {
		return fmt.Errorf("usage: ollame pull <model>")
	}
	modelName := fs.Arg(0)

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	// Prefer pulling through the running server so it updates its registry view,
	// falling back to direct local pull if no server is running.
	c := client.New(*hostFlag)
	if _, err := c.Version(ctx); err == nil {
		return c.Pull(ctx, modelName, func(p client.PullProgress) {
			fmt.Fprintf(os.Stderr, "%s\n", p.Status)
		})
	}

	paths := config.DefaultPaths()
	cfg, err := config.LoadServerConfig(paths)
	if err != nil {
		return err
	}
	reg := registry.New(paths, cfg.Aliases)
	meta, err := reg.Pull(ctx, modelName, func(status string, _, _ int64) {
		fmt.Fprintf(os.Stderr, "%s\n", status)
	})
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "Pulled %s (%s, %s)\n", meta.Name, meta.RepoSpec, humanize.Bytes(meta.Size))
	return nil
}

func cmdList(args []string) error {
	fs := flag.NewFlagSet("list", flag.ContinueOnError)
	hostFlag := fs.String("host", "", "Ollame server URL")
	if err := fs.Parse(args); err != nil {
		return err
	}

	ctx := context.Background()
	c := client.New(*hostFlag)
	var models []client.ModelInfo
	if list, err := c.List(ctx); err == nil {
		models = list
	} else {
		paths := config.DefaultPaths()
		cfg, err := config.LoadServerConfig(paths)
		if err != nil {
			return err
		}
		reg := registry.New(paths, cfg.Aliases)
		metas, err := reg.List()
		if err != nil {
			return err
		}
		for _, m := range metas {
			models = append(models, client.ModelInfo{
				Name:       m.Name,
				Model:      m.RepoSpec,
				ModifiedAt: m.ModifiedAt,
				Size:       m.Size,
				Digest:     m.Digest,
				Details: client.ModelDetails{
					Format:            m.Format,
					QuantizationLevel: m.QuantizationLevel,
				},
			})
		}
	}

	tw := tabwriter.NewWriter(os.Stdout, 0, 0, 3, ' ', 0)
	fmt.Fprintln(tw, "NAME\tID\tSIZE\tMODIFIED\tREPO")
	for _, m := range models {
		shortID := m.Digest
		if len(shortID) > 12 {
			shortID = shortID[:12]
		}
		fmt.Fprintf(tw, "%s\t%s\t%s\t%s\t%s\n",
			m.Name, shortID, humanize.Bytes(m.Size), relativeTime(m.ModifiedAt), m.Model)
	}
	return tw.Flush()
}

func cmdPS(args []string) error {
	fs := flag.NewFlagSet("ps", flag.ContinueOnError)
	hostFlag := fs.String("host", "", "Ollame server URL")
	if err := fs.Parse(args); err != nil {
		return err
	}

	c := client.New(*hostFlag)
	models, err := c.PS(context.Background())
	if err != nil {
		return fmt.Errorf("cannot query %s/api/ps (is `ollame serve` running?): %w", c.BaseURL(), err)
	}

	tw := tabwriter.NewWriter(os.Stdout, 0, 0, 3, ' ', 0)
	fmt.Fprintln(tw, "NAME\tID\tSIZE\tBACKEND\tUNTIL")
	for _, m := range models {
		shortID := m.Digest
		if len(shortID) > 12 {
			shortID = shortID[:12]
		}
		until := "Forever"
		if !m.ExpiresAt.IsZero() {
			rem := time.Until(m.ExpiresAt).Round(time.Second)
			if rem < 0 {
				rem = 0
			}
			until = fmt.Sprintf("%s from now", rem)
		}
		fmt.Fprintf(tw, "%s\t%s\t%s\t%s\t%s\n",
			m.Name, shortID, humanize.Bytes(m.Size), m.Backend, until)
	}
	return tw.Flush()
}

func cmdShow(args []string) error {
	fs := flag.NewFlagSet("show", flag.ContinueOnError)
	hostFlag := fs.String("host", "", "Ollame server URL")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() < 1 {
		return fmt.Errorf("usage: ollame show <model>")
	}
	modelName := fs.Arg(0)

	c := client.New(*hostFlag)
	info, err := c.Show(context.Background(), modelName)
	if err != nil {
		return err
	}
	printShowInfo(modelName, info)
	return nil
}

func printShowInfo(name string, info *client.ShowResponse) {
	fmt.Printf("Model: %s\n", name)
	if info.Details.Family != "" {
		fmt.Printf("  Architecture:  %s\n", info.Details.Family)
	}
	if info.Details.Format != "" {
		fmt.Printf("  Format:        %s\n", info.Details.Format)
	}
	if info.Details.ParameterSize != "" {
		fmt.Printf("  Parameters:    %s\n", info.Details.ParameterSize)
	}
	if info.Details.QuantizationLevel != "" {
		fmt.Printf("  Quantization:  %s\n", info.Details.QuantizationLevel)
	}
	if len(info.Capabilities) > 0 {
		fmt.Printf("  Capabilities:  %s\n", strings.Join(info.Capabilities, ", "))
	}
	if len(info.ModelInfo) > 0 {
		fmt.Println("  Info:")
		keys := make([]string, 0, len(info.ModelInfo))
		for k := range info.ModelInfo {
			keys = append(keys, k)
		}
		slices.Sort(keys)
		for _, k := range keys {
			fmt.Printf("    %s: %v\n", k, info.ModelInfo[k])
		}
	}
	if info.System != "" {
		sys := info.System
		if len(sys) > 200 {
			sys = sys[:200] + "..."
		}
		fmt.Printf("  System:        %q\n", sys)
	}
}

func cmdRemove(args []string) error {
	fs := flag.NewFlagSet("rm", flag.ContinueOnError)
	hostFlag := fs.String("host", "", "Ollame server URL")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() < 1 {
		return fmt.Errorf("usage: ollame rm <model>")
	}
	modelName := fs.Arg(0)

	c := client.New(*hostFlag)
	if _, err := c.Version(context.Background()); err == nil {
		if err := c.Delete(context.Background(), modelName); err != nil {
			return err
		}
		fmt.Printf("deleted '%s'\n", modelName)
		return nil
	}

	paths := config.DefaultPaths()
	cfg, err := config.LoadServerConfig(paths)
	if err != nil {
		return err
	}
	reg := registry.New(paths, cfg.Aliases)
	if err := reg.Delete(modelName); err != nil {
		return err
	}
	fmt.Printf("deleted '%s'\n", modelName)
	return nil
}

func cmdStop(args []string) error {
	fs := flag.NewFlagSet("stop", flag.ContinueOnError)
	hostFlag := fs.String("host", "", "Ollame server URL")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() < 1 {
		return fmt.Errorf("usage: ollame stop <model>")
	}
	modelName := fs.Arg(0)

	c := client.New(*hostFlag)
	if err := c.Unload(context.Background(), modelName); err != nil {
		return err
	}
	fmt.Printf("stopped '%s'\n", modelName)
	return nil
}

func cmdCache(args []string) error {
	fs := flag.NewFlagSet("cache", flag.ContinueOnError)
	hostFlag := fs.String("host", "", "Ollame server URL")
	if err := fs.Parse(args); err != nil {
		return err
	}
	sub := "status"
	if fs.NArg() >= 1 {
		sub = strings.ToLower(fs.Arg(0))
	}
	modelFilter := ""
	if fs.NArg() >= 2 {
		modelFilter = fs.Arg(1)
	}

	c := client.New(*hostFlag)
	ctx := context.Background()

	switch sub {
	case "status":
		resp, err := c.CacheStats(ctx)
		if err != nil {
			return fmt.Errorf("querying KV-cache stats (is `ollame serve` running?): %w", err)
		}
		if len(resp.Models) == 0 {
			fmt.Println("No models currently loaded (KV-cache active per loaded model).")
			return nil
		}
		tw := tabwriter.NewWriter(os.Stdout, 0, 0, 3, ' ', 0)
		fmt.Fprintln(tw, "MODEL\tBLOCK\tVRAM\tRAM\tDISK\tHITS (VRAM/RAM/DISK)\tMISSES")
		names := make([]string, 0, len(resp.Models))
		for k := range resp.Models {
			names = append(names, k)
		}
		slices.Sort(names)
		for _, name := range names {
			st := resp.Models[name]
			fmt.Fprintf(tw, "%s\t%d\t%s / %s (%d)\t%s / %s (%d)\t%s / %s (%d)\t%d / %d / %d\t%d\n",
				name, st.BlockSize,
				humanize.Bytes(st.VRAMBytes), humanize.Bytes(st.MaxVRAMBytes), st.VRAMEntries,
				humanize.Bytes(st.MemoryBytes), humanize.Bytes(st.MaxMemoryBytes), st.MemoryEntries,
				humanize.Bytes(st.DiskBytes), humanize.Bytes(st.MaxDiskBytes), st.DiskEntries,
				st.VRAMHits, st.MemoryHits, st.DiskHits, st.Misses)
		}
		return tw.Flush()
	case "clear":
		if _, err := c.Version(ctx); err == nil {
			if err := c.ClearCache(ctx, modelFilter); err != nil {
				return err
			}
			fmt.Println("Cleared KV-cache.")
			return nil
		}
		paths := config.DefaultPaths()
		if modelFilter != "" {
			if err := os.RemoveAll(paths.ModelKVCacheDir(modelFilter)); err != nil {
				return err
			}
		} else {
			if entries, err := os.ReadDir(paths.CacheDir); err == nil {
				for _, de := range entries {
					if de.IsDir() && de.Name() != "models" {
						_ = os.RemoveAll(paths.ModelKVCacheDir(de.Name()))
					}
				}
			}
		}
		fmt.Println("Cleared on-disk KV-cache.")
		return nil
	default:
		return fmt.Errorf("usage: ollame cache [status|clear [model]]")
	}
}

func cmdVersion(args []string) error {
	fs := flag.NewFlagSet("version", flag.ContinueOnError)
	hostFlag := fs.String("host", "", "Ollame server URL")
	if err := fs.Parse(args); err != nil {
		return err
	}
	fmt.Printf("ollame client version is %s\n", version)
	c := client.New(*hostFlag)
	if sv, err := c.Version(context.Background()); err == nil {
		fmt.Printf("ollame server version is %s\n", sv)
	}
	return nil
}

func relativeTime(t time.Time) string {
	if t.IsZero() {
		return "unknown"
	}
	d := time.Since(t)
	switch {
	case d < time.Minute:
		return "just now"
	case d < time.Hour:
		return fmt.Sprintf("%d minutes ago", int(d.Minutes()))
	case d < 24*time.Hour:
		return fmt.Sprintf("%d hours ago", int(d.Hours()))
	default:
		return fmt.Sprintf("%d days ago", int(d.Hours()/24))
	}
}
