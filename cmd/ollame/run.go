// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package main

import (
	"bufio"
	"context"
	"flag"
	"fmt"
	"io"
	"os"
	"os/signal"
	"strconv"
	"strings"
	"syscall"

	"github.com/gomlx/ollame/client"
)

func cmdRun(args []string) error {
	fs := flag.NewFlagSet("run", flag.ContinueOnError)
	hostFlag := fs.String("host", "", "Ollame server URL (defaults to OLLAME_HOST / OLLAMA_HOST / http://127.0.0.1:11434)")
	systemFlag := fs.String("system", "", "Optional system prompt override")
	tempFlag := fs.Float64("temperature", -1, "Sampling temperature (0 = greedy; negative = model default)")
	topKFlag := fs.Int("top-k", 0, "Top-K sampling limit (0 = default)")
	topPFlag := fs.Float64("top-p", 0, "Top-P nucleus sampling threshold (0 = default)")
	seedFlag := fs.Int("seed", -1, "Deterministic RNG seed (-1 = random)")
	maxTokFlag := fs.Int("max-tokens", 0, "Maximum tokens to generate per turn (0 = context limit)")
	numCtxFlag := fs.Int("num-ctx", 0, "Context window override (0 = server default)")
	thinkFlag := fs.Bool("think", false, "Explicitly enable thinking mode")
	noThinkFlag := fs.Bool("no-think", false, "Explicitly disable thinking mode")
	rawFlag := fs.Bool("raw", false, "Send raw prompt to /api/generate without chat templating")
	verboseFlag := fs.Bool("verbose", false, "Print timing and KV-cache stats after each response")
	if err := fs.Parse(args); err != nil {
		return err
	}

	if fs.NArg() < 1 {
		return fmt.Errorf("usage: ollame run [flags] <model> [prompt]")
	}
	modelName := fs.Arg(0)

	c := client.New(*hostFlag)
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	// Verify server is reachable.
	if _, err := c.Version(ctx); err != nil {
		return fmt.Errorf("cannot reach Ollame server at %s (start it first with `ollame serve`): %w", c.BaseURL(), err)
	}

	opts := &client.Options{}
	if *tempFlag >= 0 {
		t := *tempFlag
		opts.Temperature = &t
	}
	if *topKFlag > 0 {
		k := *topKFlag
		opts.TopK = &k
	}
	if *topPFlag > 0 {
		p := *topPFlag
		opts.TopP = &p
	}
	if *seedFlag >= 0 {
		s := *seedFlag
		opts.Seed = &s
	}
	if *maxTokFlag > 0 {
		n := *maxTokFlag
		opts.NumPredict = &n
	}
	if *numCtxFlag > 0 {
		n := *numCtxFlag
		opts.NumCtx = &n
	}

	var think *bool
	if *thinkFlag {
		v := true
		think = &v
	} else if *noThinkFlag {
		v := false
		think = &v
	}

	// Collect optional one-shot prompt from positional arguments or piped stdin.
	var oneShot string
	if fs.NArg() > 1 {
		oneShot = strings.Join(fs.Args()[1:], " ")
	} else if !isTerminal(os.Stdin) {
		data, err := io.ReadAll(os.Stdin)
		if err != nil {
			return err
		}
		oneShot = strings.TrimSpace(string(data))
	}

	if oneShot != "" {
		if *rawFlag {
			return runOneShotGenerate(ctx, c, modelName, oneShot, *systemFlag, true, think, opts, *verboseFlag)
		}
		msgs := buildInitialMessages(*systemFlag, oneShot)
		resp, err := streamChatTurn(ctx, c, modelName, msgs, think, opts)
		if err != nil {
			return err
		}
		if *verboseFlag {
			printChatStats(resp)
		}
		return nil
	}

	// Interactive multi-turn REPL.
	return runInteractiveREPL(ctx, c, modelName, *systemFlag, think, opts, *verboseFlag)
}

func runOneShotGenerate(
	ctx context.Context,
	c *client.Client,
	modelName, prompt, system string,
	raw bool,
	think *bool,
	opts *client.Options,
	verbose bool,
) error {
	inThinking := false
	resp, err := c.GenerateStream(ctx, &client.GenerateRequest{
		Model:   modelName,
		Prompt:  prompt,
		System:  system,
		Raw:     raw,
		Think:   think,
		Options: opts,
	}, func(chunk client.GenerateResponse) bool {
		if chunk.Thinking != "" {
			if !inThinking {
				fmt.Fprint(os.Stderr, "\033[2mThinking...\n")
				inThinking = true
			}
			fmt.Fprint(os.Stderr, chunk.Thinking)
		}
		if chunk.Response != "" {
			if inThinking {
				fmt.Fprint(os.Stderr, "\n...done thinking.\033[0m\n\n")
				inThinking = false
			}
			fmt.Print(chunk.Response)
		}
		return true
	})
	if inThinking {
		fmt.Fprint(os.Stderr, "\033[0m\n")
	}
	fmt.Println()
	if err != nil {
		return err
	}
	if verbose {
		printGenerateStats(resp)
	}
	return nil
}

func runInteractiveREPL(
	ctx context.Context,
	c *client.Client,
	modelName, systemPrompt string,
	think *bool,
	opts *client.Options,
	verbose bool,
) error {
	fmt.Fprintf(os.Stderr, "Chatting with %s (type /help for commands, /bye to exit)\n", modelName)

	var history []client.Message
	if systemPrompt != "" {
		history = append(history, client.Message{Role: "system", Content: systemPrompt})
	}
	var lastResp *client.ChatResponse

	scanner := bufio.NewScanner(os.Stdin)
	scanner.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)

	for {
		fmt.Fprint(os.Stderr, "\n>>> ")
		if !scanner.Scan() {
			fmt.Fprintln(os.Stderr)
			return scanner.Err()
		}
		line := strings.TrimSpace(scanner.Text())
		if line == "" {
			continue
		}

		if strings.HasPrefix(line, "/") {
			fields := strings.Fields(line)
			switch strings.ToLower(fields[0]) {
			case "/bye", "/exit", "/quit":
				return nil
			case "/clear":
				history = nil
				if systemPrompt != "" {
					history = append(history, client.Message{Role: "system", Content: systemPrompt})
				}
				fmt.Fprintln(os.Stderr, "Cleared conversation history.")
			case "/stats":
				if lastResp == nil {
					fmt.Fprintln(os.Stderr, "No turns completed yet.")
				} else {
					printChatStats(lastResp)
				}
			case "/info":
				info, err := c.Show(ctx, modelName)
				if err != nil {
					fmt.Fprintf(os.Stderr, "Error: %v\n", err)
				} else {
					printShowInfo(modelName, info)
				}
			case "/think":
				if len(fields) < 2 {
					fmt.Fprintf(os.Stderr, "Usage: /think on|off\n")
				} else if v, err := strconv.ParseBool(fields[1]); err == nil {
					think = &v
					fmt.Fprintf(os.Stderr, "think = %v\n", v)
				} else if strings.EqualFold(fields[1], "on") {
					v := true
					think = &v
					fmt.Fprintln(os.Stderr, "think = true")
				} else if strings.EqualFold(fields[1], "off") {
					v := false
					think = &v
					fmt.Fprintln(os.Stderr, "think = false")
				}
			case "/set":
				handleSetCommand(fields[1:], opts, &systemPrompt, &history)
			case "/verbose":
				verbose = !verbose
				fmt.Fprintf(os.Stderr, "verbose = %v\n", verbose)
			case "/help":
				fmt.Fprint(os.Stderr, `Interactive commands:
  /help                         Show this help
  /clear                        Clear conversation history
  /stats                        Show speed and KV-cache stats for the last turn
  /verbose                      Toggle per-turn stats printing
  /info                         Show model metadata
  /think on|off                 Toggle model thinking mode
  /set temperature <float>      Set sampling temperature (0 = greedy)
  /set top_k <int>              Set top-k sampling
  /set top_p <float>            Set top-p nucleus sampling
  /set max_tokens <int>         Set max tokens per turn
  /set seed <int>               Set RNG seed
  /set system <prompt...>       Set system prompt and reset chat
  /bye                          Exit
`)
			default:
				fmt.Fprintf(os.Stderr, "Unknown command %q (type /help)\n", fields[0])
			}
			continue
		}

		history = append(history, client.Message{Role: "user", Content: line})
		resp, err := streamChatTurn(ctx, c, modelName, history, think, opts)
		if err != nil {
			// Roll back failed user message so user can retry cleanly.
			history = history[:len(history)-1]
			fmt.Fprintf(os.Stderr, "Error: %v\n", err)
			continue
		}
		history = append(history, client.Message{
			Role:     "assistant",
			Content:  resp.Message.Content,
			Thinking: resp.Message.Thinking,
		})
		lastResp = resp
		if verbose {
			printChatStats(resp)
		}
	}
}

func streamChatTurn(
	ctx context.Context,
	c *client.Client,
	modelName string,
	messages []client.Message,
	think *bool,
	opts *client.Options,
) (*client.ChatResponse, error) {
	inThinking := false
	resp, err := c.ChatStream(ctx, &client.ChatRequest{
		Model:    modelName,
		Messages: messages,
		Think:    think,
		Options:  opts,
	}, func(chunk client.ChatResponse) bool {
		if chunk.Message.Thinking != "" {
			if !inThinking {
				fmt.Fprint(os.Stderr, "\033[2mThinking...\n")
				inThinking = true
			}
			fmt.Fprint(os.Stderr, chunk.Message.Thinking)
		}
		if chunk.Message.Content != "" {
			if inThinking {
				fmt.Fprint(os.Stderr, "\n...done thinking.\033[0m\n\n")
				inThinking = false
			}
			fmt.Print(chunk.Message.Content)
		}
		return true
	})
	if inThinking {
		fmt.Fprint(os.Stderr, "\033[0m\n")
	}
	fmt.Println()
	return resp, err
}

func handleSetCommand(args []string, opts *client.Options, systemPrompt *string, history *[]client.Message) {
	if len(args) < 2 {
		fmt.Fprintln(os.Stderr, "Usage: /set <temperature|top_k|top_p|max_tokens|seed|system> <value>")
		return
	}
	key := strings.ToLower(args[0])
	val := strings.Join(args[1:], " ")
	switch key {
	case "temperature", "temp":
		if f, err := strconv.ParseFloat(val, 64); err == nil {
			opts.Temperature = &f
			fmt.Fprintf(os.Stderr, "temperature = %g\n", f)
		} else {
			fmt.Fprintf(os.Stderr, "Invalid float: %v\n", err)
		}
	case "top_k":
		if n, err := strconv.Atoi(val); err == nil {
			opts.TopK = &n
			fmt.Fprintf(os.Stderr, "top_k = %d\n", n)
		} else {
			fmt.Fprintf(os.Stderr, "Invalid int: %v\n", err)
		}
	case "top_p":
		if f, err := strconv.ParseFloat(val, 64); err == nil {
			opts.TopP = &f
			fmt.Fprintf(os.Stderr, "top_p = %g\n", f)
		} else {
			fmt.Fprintf(os.Stderr, "Invalid float: %v\n", err)
		}
	case "max_tokens", "num_predict":
		if n, err := strconv.Atoi(val); err == nil {
			opts.NumPredict = &n
			fmt.Fprintf(os.Stderr, "max_tokens = %d\n", n)
		} else {
			fmt.Fprintf(os.Stderr, "Invalid int: %v\n", err)
		}
	case "seed":
		if n, err := strconv.Atoi(val); err == nil {
			opts.Seed = &n
			fmt.Fprintf(os.Stderr, "seed = %d\n", n)
		} else {
			fmt.Fprintf(os.Stderr, "Invalid int: %v\n", err)
		}
	case "system":
		*systemPrompt = val
		*history = []client.Message{{Role: "system", Content: val}}
		fmt.Fprintln(os.Stderr, "Updated system prompt and reset conversation.")
	default:
		fmt.Fprintf(os.Stderr, "Unknown setting %q\n", key)
	}
}

func buildInitialMessages(systemPrompt, userPrompt string) []client.Message {
	var msgs []client.Message
	if systemPrompt != "" {
		msgs = append(msgs, client.Message{Role: "system", Content: systemPrompt})
	}
	msgs = append(msgs, client.Message{Role: "user", Content: userPrompt})
	return msgs
}

func printChatStats(r *client.ChatResponse) {
	if r == nil {
		return
	}
	fmt.Fprintf(os.Stderr, "\n[stats] total=%v  ttft=%v  load=%v  prompt=%d tok (%.1f tok/s)  cached=%d tok (%s)  eval=%d tok (%.1f tok/s)\n",
		r.TotalDuration.Round(1e6),
		r.TTFT.Round(1e6),
		r.LoadDuration.Round(1e6),
		r.PromptEvalCount, r.PrefillTokensPerSec(),
		r.CachedPromptTokens, r.KVCacheHitTier,
		r.EvalCount, r.DecodeTokensPerSec(),
	)
}

func printGenerateStats(r *client.GenerateResponse) {
	if r == nil {
		return
	}
	fmt.Fprintf(os.Stderr, "\n[stats] total=%v  ttft=%v  load=%v  prompt=%d tok (%.1f tok/s)  cached=%d tok (%s)  eval=%d tok (%.1f tok/s)\n",
		r.TotalDuration.Round(1e6),
		r.TTFT.Round(1e6),
		r.LoadDuration.Round(1e6),
		r.PromptEvalCount, r.PrefillTokensPerSec(),
		r.CachedPromptTokens, r.KVCacheHitTier,
		r.EvalCount, r.DecodeTokensPerSec(),
	)
}

func isTerminal(f *os.File) bool {
	info, err := f.Stat()
	if err != nil {
		return false
	}
	return (info.Mode() & os.ModeCharDevice) != 0
}
