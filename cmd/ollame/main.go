// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

// Command ollame is a lightweight, Ollama-compatible LLM server and CLI powered by GoMLX.
package main

import (
	"fmt"
	"os"
)

const version = "0.1.0-ollame"

func main() {
	fmt.Fprintf(os.Stdout, "ollame %s\n", version)
}
