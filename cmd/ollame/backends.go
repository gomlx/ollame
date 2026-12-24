// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package main

// Always link the pure-Go portable compute backend ("go").
// Both "xla" and "onnx" are deliberately excluded from ollame.
import _ "github.com/gomlx/compute/gobackend"
