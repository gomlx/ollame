// Copyright 2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package engine

import (
	"strings"
	"unicode/utf8"

	"github.com/gomlx/go-huggingface/tokenizers"
	tapi "github.com/gomlx/go-huggingface/tokenizers/api"
)

// ChatMessage is a single conversational turn used by Chat and chat template formatting.
type ChatMessage struct {
	Role     string `json:"role"`
	Content  string `json:"content"`
	Thinking string `json:"thinking,omitempty"`
}

// ChatTemplate describes how to format single prompts and multi-turn conversations for a model.
type ChatTemplate struct {
	Name             string
	BOSPrefix        string
	SystemPrefix     string
	SystemSuffix     string
	UserPrefix       string
	UserSuffix       string
	AssistantPrefix  string
	AssistantSuffix  string
	GenSuffix        string
	StopTokens       []string
	ThinkOpenTag     string
	ThinkCloseTag    string
	NoThinkPrefill   string // appended to GenSuffix when think=false (e.g. "<think>\n\n</think>\n\n")
	SupportsThinking bool
}

type tokenIDLookup interface {
	TokenToID(token string) (int, bool)
}

// DetectChatTemplate inspects tokenizer special tokens and optional raw Jinja chat template
// to select an appropriate multi-turn formatting scheme.
func DetectChatTemplate(tok tokenizers.Tokenizer, rawTemplate string) ChatTemplate {
	ttid, _ := tok.(tokenIDLookup)
	hasTok := func(s string) bool {
		if ttid == nil {
			return false
		}
		_, ok := ttid.TokenToID(s)
		return ok
	}

	// 1. Meta Muse Glimmer (<|start|>role<|message|>...<|eot|>)
	if hasTok("<|start|>") && hasTok("<|message|>") && hasTok("<|eot|>") {
		tmpl := ChatTemplate{
			Name:            "muse-glimmer",
			SystemPrefix:    "<|start|>system<|message|>",
			SystemSuffix:    "<|eot|>",
			UserPrefix:      "<|start|>user<|message|>",
			UserSuffix:      "<|eot|>",
			AssistantPrefix: "<|start|>assistant to=user<|message|>",
			AssistantSuffix: "<|eot|>",
			GenSuffix:       "<|start|>assistant to=user<|message|>",
			StopTokens:      []string{"<|eot|>", "<|end_of_text|>"},
		}
		if hasTok("<|thought|>") {
			tmpl.SupportsThinking = true
			tmpl.ThinkOpenTag = "<|thought|>"
			tmpl.ThinkCloseTag = "<|message|>"
		}
		return tmpl
	}

	// 2. Gemma 4 (<|turn>role\n...<turn|>\n)
	if hasTok("<|turn>") && hasTok("<turn|>") {
		tmpl := ChatTemplate{
			Name:            "gemma4",
			BOSPrefix:       "<bos>",
			SystemPrefix:    "<|turn>system\n",
			SystemSuffix:    "<turn|>\n",
			UserPrefix:      "<|turn>user\n",
			UserSuffix:      "<turn|>\n",
			AssistantPrefix: "<|turn>model\n",
			AssistantSuffix: "<turn|>\n",
			GenSuffix:       "<|turn>model\n",
			StopTokens:      []string{"<turn|>", "<eos>"},
		}
		if hasTok("<|thought>") && hasTok("<thought|>") {
			tmpl.SupportsThinking = true
			tmpl.ThinkOpenTag = "<|thought>"
			tmpl.ThinkCloseTag = "<thought|>"
		}
		return tmpl
	}

	// 3. Gemma 2 / 3 (<start_of_turn>role\n...<end_of_turn>\n)
	if hasTok("<start_of_turn>") && hasTok("<end_of_turn>") {
		return ChatTemplate{
			Name:            "gemma",
			BOSPrefix:       "<bos>",
			SystemPrefix:    "<start_of_turn>system\n",
			SystemSuffix:    "<end_of_turn>\n",
			UserPrefix:      "<start_of_turn>user\n",
			UserSuffix:      "<end_of_turn>\n",
			AssistantPrefix: "<start_of_turn>model\n",
			AssistantSuffix: "<end_of_turn>\n",
			GenSuffix:       "<start_of_turn>model\n",
			StopTokens:      []string{"<end_of_turn>", "<eos>"},
		}
	}

	// 4. ChatML (Qwen2 / Qwen3 / Qwen3.5 / Hermes)
	if hasTok("<|im_start|>") && hasTok("<|im_end|>") {
		tmpl := ChatTemplate{
			Name:            "chatml",
			SystemPrefix:    "<|im_start|>system\n",
			SystemSuffix:    "<|im_end|>\n",
			UserPrefix:      "<|im_start|>user\n",
			UserSuffix:      "<|im_end|>\n",
			AssistantPrefix: "<|im_start|>assistant\n",
			AssistantSuffix: "<|im_end|>\n",
			GenSuffix:       "<|im_start|>assistant\n",
			StopTokens:      []string{"<|im_end|>", "<|endoftext|>"},
		}
		if hasTok("<think>") && hasTok("</think>") || strings.Contains(rawTemplate, "<think>") {
			tmpl.SupportsThinking = true
			tmpl.ThinkOpenTag = "<think>"
			tmpl.ThinkCloseTag = "</think>"
			tmpl.NoThinkPrefill = "<think>\n\n</think>\n\n"
		}
		return tmpl
	}

	// 5. Llama 3 (<|start_header_id|>role<|end_header_id|>\n\n...<|eot_id|>)
	if hasTok("<|start_header_id|>") && hasTok("<|end_header_id|>") && hasTok("<|eot_id|>") {
		return ChatTemplate{
			Name:            "llama3",
			BOSPrefix:       "<|begin_of_text|>",
			SystemPrefix:    "<|start_header_id|>system<|end_header_id|>\n\n",
			SystemSuffix:    "<|eot_id|>",
			UserPrefix:      "<|start_header_id|>user<|end_header_id|>\n\n",
			UserSuffix:      "<|eot_id|>",
			AssistantPrefix: "<|start_header_id|>assistant<|end_header_id|>\n\n",
			AssistantSuffix: "<|eot_id|>",
			GenSuffix:       "<|start_header_id|>assistant<|end_header_id|>\n\n",
			StopTokens:      []string{"<|eot_id|>", "<|end_of_text|>"},
		}
	}

	return ChatTemplate{Name: "plain"}
}

// FormatSinglePrompt formats a single user prompt with optional system prompt.
func (t ChatTemplate) FormatSinglePrompt(systemPrompt, userPrompt string, think *bool) string {
	var msgs []ChatMessage
	if systemPrompt != "" {
		msgs = append(msgs, ChatMessage{Role: "system", Content: systemPrompt})
	}
	msgs = append(msgs, ChatMessage{Role: "user", Content: userPrompt})
	return t.FormatChat(msgs, "", think)
}

// FormatChat formats a multi-turn conversation into a prompt string ready for tokenization.
// If messages does not start with a "system" message and defaultSystem is non-empty,
// defaultSystem is prepended automatically.
func (t ChatTemplate) FormatChat(messages []ChatMessage, defaultSystem string, think *bool) string {
	var sb strings.Builder
	if t.Name == "plain" {
		if defaultSystem != "" && (len(messages) == 0 || messages[0].Role != "system") {
			sb.WriteString("System: ")
			sb.WriteString(defaultSystem)
			sb.WriteString("\n\n")
		}
		for _, m := range messages {
			switch strings.ToLower(m.Role) {
			case "system":
				sb.WriteString("System: ")
			case "assistant":
				sb.WriteString("Assistant: ")
			default:
				sb.WriteString("User: ")
			}
			sb.WriteString(m.Content)
			sb.WriteString("\n")
		}
		sb.WriteString("Assistant:")
		return sb.String()
	}

	sb.WriteString(t.BOSPrefix)
	hasSystem := len(messages) > 0 && strings.EqualFold(messages[0].Role, "system")
	if !hasSystem && defaultSystem != "" && t.SystemPrefix != "" {
		sb.WriteString(t.SystemPrefix)
		sb.WriteString(defaultSystem)
		sb.WriteString(t.SystemSuffix)
	}

	for _, m := range messages {
		switch strings.ToLower(m.Role) {
		case "system":
			sb.WriteString(t.SystemPrefix)
			sb.WriteString(m.Content)
			sb.WriteString(t.SystemSuffix)
		case "assistant":
			sb.WriteString(t.AssistantPrefix)
			sb.WriteString(m.Content)
			sb.WriteString(t.AssistantSuffix)
		default:
			sb.WriteString(t.UserPrefix)
			sb.WriteString(m.Content)
			sb.WriteString(t.UserSuffix)
		}
	}

	sb.WriteString(t.GenSuffix)
	if t.SupportsThinking && think != nil && !*think && t.NoThinkPrefill != "" {
		sb.WriteString(t.NoThinkPrefill)
	}
	return sb.String()
}

// StopTokenIDs resolves all template stop tokens plus the tokenizer's EOS token ID.
func (t ChatTemplate) StopTokenIDs(tok tokenizers.Tokenizer) []int {
	seen := make(map[int]struct{})
	var ids []int
	add := func(id int) {
		if id < 0 {
			return
		}
		if _, ok := seen[id]; !ok {
			seen[id] = struct{}{}
			ids = append(ids, id)
		}
	}
	if eosID, err := tok.SpecialTokenID(tapi.TokEndOfSentence); err == nil {
		add(eosID)
	}
	if ttid, ok := tok.(tokenIDLookup); ok {
		for _, s := range t.StopTokens {
			if id, ok := ttid.TokenToID(s); ok {
				add(id)
			}
		}
	}
	return ids
}

// StreamDecoder decodes generated token IDs incrementally while handling multi-byte UTF-8
// sequences split across BPE tokens without emitting U+FFFD replacement characters mid-stream.
type StreamDecoder struct {
	tok     tokenizers.Tokenizer
	ids     []int
	emitted int
}

// NewStreamDecoder creates a new incremental decoder for tok.
func NewStreamDecoder(tok tokenizers.Tokenizer) *StreamDecoder {
	return &StreamDecoder{tok: tok}
}

// Push appends tokenID and returns any newly completed valid UTF-8 text delta.
func (d *StreamDecoder) Push(tokenID int) string {
	d.ids = append(d.ids, tokenID)
	full := d.tok.Decode(d.ids)
	if len(full) <= d.emitted {
		return ""
	}
	delta := full[d.emitted:]
	// Hold back trailing replacement rune (U+FFFD) which indicates an incomplete multi-byte UTF-8 sequence.
	if strings.HasSuffix(delta, "\ufffd") {
		trimmed := strings.TrimRight(delta, "\ufffd")
		d.emitted += len(trimmed)
		return trimmed
	}
	// Hold back any incomplete UTF-8 trailing bytes.
	validEnd := len(delta)
	for validEnd > 0 && !utf8.ValidString(delta[:validEnd]) {
		validEnd--
	}
	d.emitted += validEnd
	return delta[:validEnd]
}

// Flush emits any remaining buffered bytes at end of generation.
func (d *StreamDecoder) Flush() string {
	if len(d.ids) == 0 {
		return ""
	}
	full := d.tok.Decode(d.ids)
	if len(full) <= d.emitted {
		return ""
	}
	rem := full[d.emitted:]
	d.emitted = len(full)
	return rem
}

// ThinkParser incrementally separates reasoning blocks (e.g. <think>...</think>) from
// normal assistant response text as streaming text chunks arrive.
type ThinkParser struct {
	openTag   string
	closeTag  string
	inThink   bool
	started   bool
	pending   string
	trimAfter bool
}

// NewThinkParser creates a ThinkParser for openTag/closeTag. If openTag is empty,
// all text passes straight through as content.
func NewThinkParser(openTag, closeTag string) *ThinkParser {
	return &ThinkParser{
		openTag:  openTag,
		closeTag: closeTag,
	}
}

// Push feeds a text delta and returns (contentDelta, thinkingDelta).
func (p *ThinkParser) Push(delta string) (content, thinking string) {
	if p.openTag == "" || p.closeTag == "" {
		return delta, ""
	}
	p.pending += delta
	var contentBuf, thinkBuf strings.Builder

	for len(p.pending) > 0 {
		if !p.started {
			// Skip leading whitespace before checking if generation starts with openTag.
			trimmed := strings.TrimLeft(p.pending, " \t\r\n")
			if trimmed == "" {
				// Keep buffering whitespace until we know whether openTag follows.
				break
			}
			if strings.HasPrefix(trimmed, p.openTag) {
				p.started = true
				p.inThink = true
				p.pending = trimmed[len(p.openTag):]
				continue
			}
			if strings.HasPrefix(p.openTag, trimmed) {
				// Partial openTag prefix — wait for more characters.
				break
			}
			// Does not start with openTag: emit normally forever.
			p.started = true
			p.inThink = false
		}

		if p.inThink {
			if idx := strings.Index(p.pending, p.closeTag); idx >= 0 {
				thinkBuf.WriteString(p.pending[:idx])
				p.pending = p.pending[idx+len(p.closeTag):]
				p.inThink = false
				p.trimAfter = true
				continue
			}
			// Keep at most len(closeTag)-1 bytes in case closeTag spans chunks.
			keep := min(len(p.pending), len(p.closeTag)-1)
			emitLen := len(p.pending) - keep
			if emitLen > 0 {
				thinkBuf.WriteString(p.pending[:emitLen])
				p.pending = p.pending[emitLen:]
			}
			break
		}

		if p.trimAfter {
			p.pending = strings.TrimLeft(p.pending, "\r\n")
			if p.pending == "" {
				break
			}
			p.trimAfter = false
		}
		contentBuf.WriteString(p.pending)
		p.pending = ""
	}
	return contentBuf.String(), thinkBuf.String()
}

// Flush flushes any buffered characters at end of stream.
func (p *ThinkParser) Flush() (content, thinking string) {
	if p.pending == "" {
		return "", ""
	}
	rem := p.pending
	p.pending = ""
	if p.inThink {
		return "", rem
	}
	return rem, ""
}

// StopBuffer buffers up to maxStopLen-1 trailing characters so streaming output stops
// cleanly the instant any stop string appears without leaking the stop string itself.
type StopBuffer struct {
	stops  []string
	maxLen int
	buf    string
}

// NewStopBuffer creates a StopBuffer for the given non-empty stop strings.
func NewStopBuffer(stops []string) *StopBuffer {
	var clean []string
	maxLen := 0
	for _, s := range stops {
		if s == "" {
			continue
		}
		clean = append(clean, s)
		if len(s) > maxLen {
			maxLen = len(s)
		}
	}
	return &StopBuffer{stops: clean, maxLen: maxLen}
}

// Push appends text and returns (safeToEmit, stopped).
// When stopped is true, safeToEmit contains all text strictly before the first stop string.
func (b *StopBuffer) Push(text string) (emit string, stopped bool) {
	if len(b.stops) == 0 {
		return text, false
	}
	b.buf += text
	earliest := -1
	for _, s := range b.stops {
		if idx := strings.Index(b.buf, s); idx >= 0 {
			if earliest < 0 || idx < earliest {
				earliest = idx
			}
		}
	}
	if earliest >= 0 {
		emit = b.buf[:earliest]
		b.buf = ""
		return emit, true
	}
	keep := b.maxLen - 1
	if len(b.buf) <= keep {
		return "", false
	}
	emitLen := len(b.buf) - keep
	emit = b.buf[:emitLen]
	b.buf = b.buf[emitLen:]
	return emit, false
}

// Flush returns any remaining buffered text at end of generation.
func (b *StopBuffer) Flush() string {
	rem := b.buf
	b.buf = ""
	return rem
}
