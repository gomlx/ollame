// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package engine

import (
	"slices"
	"strings"
	"testing"

	"github.com/gomlx/go-huggingface/tokenizers/api"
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

type stubTokenizer struct {
	api.Tokenizer
	tokens   map[string]int
	encodeFn func(text string) []int
}

func (s *stubTokenizer) Encode(text string) []int                      { return s.encodeFn(text) }
func (s *stubTokenizer) Decode(tokens []int) string                    { return "" }
func (s *stubTokenizer) EncodeWithAnnotations(string) api.AnnotatedEncoding { return api.AnnotatedEncoding{} }
func (s *stubTokenizer) SpecialTokenID(api.SpecialToken) (int, error)  { return 0, nil }
func (s *stubTokenizer) With(api.EncodeOptions) error                  { return nil }
func (s *stubTokenizer) TokenToID(tok string) (int, bool) {
	id, ok := s.tokens[tok]
	return id, ok
}

func TestEncodePromptRawPrependsMissingBOS(t *testing.T) {
	const bosID = 2
	r := &LLMRunner{
		tokenizer: &stubTokenizer{
			tokens: map[string]int{"<bos>": bosID},
			encodeFn: func(text string) []int {
				if strings.HasPrefix(text, "<bos>") {
					return []int{bosID, 10, 20}
				}
				return []int{10, 20}
			},
		},
		template: ChatTemplate{BOSPrefix: "<bos>"},
	}

	// Raw prompt missing BOS must have BOS prepended (Gemma 4 tokenizer.json behavior).
	if got := r.encodePrompt("Question: 2+2", true); !slices.Equal(got, []int32{bosID, 10, 20}) {
		t.Errorf("raw without BOS = %v, want [2 10 20]", got)
	}
	// Raw prompt already starting with BOS must not duplicate it.
	if got := r.encodePrompt("<bos>Question: 2+2", true); !slices.Equal(got, []int32{bosID, 10, 20}) {
		t.Errorf("raw with BOS = %v, want [2 10 20]", got)
	}
	// Non-raw formatted prompt relies on chat template's BOSPrefix (no extra prepend).
	if got := r.encodePrompt("Question: 2+2", false); !slices.Equal(got, []int32{10, 20}) {
		t.Errorf("non-raw = %v, want [10 20]", got)
	}
}
