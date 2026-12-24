// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build darwin && !nomlx

package main

// Link the Apple Silicon MLX backend ("mlx" / "mlx:dynamic") on macOS by default.
// Build with -tags=nomlx to exclude it.
import _ "github.com/gomlx/go-darwinml/compute/mlx"
