// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build ((linux && (amd64 || arm64)) || (windows && amd64)) && !nocuda

package main

// Link the pure-Go direct CUDA backend ("cuda") on Linux and Windows by default.
// Build with -tags=nocuda to exclude it.
import _ "github.com/gomlx/compute-cuda"
