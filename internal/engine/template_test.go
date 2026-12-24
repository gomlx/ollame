// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package engine

import (
	"strings"
	"testing"
)

func TestThinkParserStreaming(t *testing.T) {
	p := NewThinkParser("<think>", "</think>")
	chunks := []string{"<th", "ink>step ", "1\nstep 2</th", "ink>\n\nHello ", "world!"}
	var content, thinking strings.Builder
	for _, ch := range chunks {
		c, th := p.Push(ch)
		content.WriteString(c)
		thinking.WriteString(th)
	}
	c, th := p.Flush()
	content.WriteString(c)
	thinking.WriteString(th)

	if thinking.String() != "step 1\nstep 2" {
		t.Errorf("thinking = %q, want %q", thinking.String(), "step 1\nstep 2")
	}
	if content.String() != "Hello world!" {
		t.Errorf("content = %q, want %q", content.String(), "Hello world!")
	}
}

func TestThinkParserNoThinkBlock(t *testing.T) {
	p := NewThinkParser("<think>", "</think>")
	var content, thinking strings.Builder
	for _, ch := range []string{"Just ", "a normal ", "answer."} {
		c, th := p.Push(ch)
		content.WriteString(c)
		thinking.WriteString(th)
	}
	c, th := p.Flush()
	content.WriteString(c)
	thinking.WriteString(th)

	if thinking.String() != "" {
		t.Errorf("expected empty thinking, got %q", thinking.String())
	}
	if content.String() != "Just a normal answer." {
		t.Errorf("content = %q", content.String())
	}
}

func TestStopBuffer(t *testing.T) {
	sb := NewStopBuffer([]string{"\nUser:", "###"})
	var out strings.Builder
	stopped := false
	for _, ch := range []string{"Hello ", "world", "\nUs", "er: ignored"} {
		emit, st := sb.Push(ch)
		out.WriteString(emit)
		if st {
			stopped = true
			break
		}
	}
	if !stopped {
		out.WriteString(sb.Flush())
		t.Fatal("expected stop trigger")
	}
	if out.String() != "Hello world" {
		t.Errorf("out = %q, want %q", out.String(), "Hello world")
	}
}

func TestChatTemplateFormatting(t *testing.T) {
	chatml := ChatTemplate{
		Name:             "chatml",
		SystemPrefix:     "<|im_start|>system\n",
		SystemSuffix:     "<|im_end|>\n",
		UserPrefix:       "<|im_start|>user\n",
		UserSuffix:       "<|im_end|>\n",
		AssistantPrefix:  "<|im_start|>assistant\n",
		AssistantSuffix:  "<|im_end|>\n",
		GenSuffix:        "<|im_start|>assistant\n",
		SupportsThinking: true,
		ThinkOpenTag:     "<think>",
		ThinkCloseTag:    "</think>",
		NoThinkPrefill:   "<think>\n\n</think>\n\n",
	}

	noThink := false
	got := chatml.FormatChat([]ChatMessage{
		{Role: "user", Content: "Hi"},
		{Role: "assistant", Content: "Hello!"},
		{Role: "user", Content: "How are you?"},
	}, "Be concise.", &noThink)

	want := "<|im_start|>system\nBe concise.<|im_end|>\n" +
		"<|im_start|>user\nHi<|im_end|>\n" +
		"<|im_start|>assistant\nHello!<|im_end|>\n" +
		"<|im_start|>user\nHow are you?<|im_end|>\n" +
		"<|im_start|>assistant\n<think>\n\n</think>\n\n"
	if got != want {
		t.Errorf("FormatChat mismatch:\ngot:  %q\nwant: %q", got, want)
	}
}
