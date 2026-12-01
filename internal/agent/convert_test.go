package agent

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestFlattenSingleUserVerbatim(t *testing.T) {
	text, images := flatten([]Message{{Role: "user", Text: "hello"}})
	if text != "hello" {
		t.Fatalf("got %q", text)
	}
	if len(images) != 0 {
		t.Fatalf("unexpected images: %v", images)
	}
}

func TestFlattenTranscript(t *testing.T) {
	msgs := []Message{
		{Role: "system", Text: "be terse"},
		{Role: "user", Text: "hi"},
		{Role: "assistant", Text: "hello", ToolCalls: []ToolCall{{Name: "get_weather", Arguments: `{"city":"Jakarta"}`}}},
		{Role: "tool", ToolName: "get_weather", Text: "sunny"},
		{Role: "user", Text: "thanks"},
	}
	text, _ := flatten(msgs)
	for _, want := range []string{"[System instruction]", "be terse", "User: hi", "Assistant: hello", "[called function get_weather", "Tool result (get_weather): sunny", "User: thanks"} {
		if !strings.Contains(text, want) {
			t.Errorf("flattened prompt missing %q:\n%s", want, text)
		}
	}
}

func TestHashPrefixProperty(t *testing.T) {
	a := []Message{{Role: "user", Text: "one"}}
	b := []Message{{Role: "user", Text: "one"}, {Role: "assistant", Text: "two"}}
	ha, hb := hashMessages(a), hashMessages(b)
	if ha[0] != hb[0] {
		t.Fatal("prefix hash must be stable")
	}
	if hashMessage(Message{Role: "user", Text: "one"}) == hashMessage(Message{Role: "user", Text: "two"}) {
		t.Fatal("different messages must hash differently")
	}
}

func TestParseToolCallsTagged(t *testing.T) {
	tools := []ToolDef{{Name: "get_weather"}}
	raw := `<tool_call>{"name":"get_weather","arguments":{"city":"Jakarta"}}</tool_call>`
	calls, text := parseToolCalls(raw, tools)
	if len(calls) != 1 || calls[0].Name != "get_weather" {
		t.Fatalf("calls: %+v", calls)
	}
	if calls[0].Arguments != `{"city":"Jakarta"}` {
		t.Fatalf("args: %s", calls[0].Arguments)
	}
	if text != "" {
		t.Fatalf("text should be stripped, got %q", text)
	}
}

func TestParseToolCallsMixedTextAndFenced(t *testing.T) {
	tools := []ToolDef{{Name: "a"}, {Name: "b"}}
	raw := "Let me check.\n```tool_call\n{\"name\":\"a\",\"arguments\":{}}\n```\n<tool_call>{\"name\":\"b\",\"arguments\":{\"x\":1}}</tool_call>"
	calls, text := parseToolCalls(raw, tools)
	if len(calls) != 2 {
		t.Fatalf("calls: %+v", calls)
	}
	if !strings.Contains(text, "Let me check.") {
		t.Fatalf("text: %q", text)
	}
	if strings.Contains(text, "tool_call") {
		t.Fatalf("consumed blocks must be removed: %q", text)
	}
}

func TestParseToolCallsRejectsUndeclared(t *testing.T) {
	tools := []ToolDef{{Name: "known"}}
	raw := `<tool_call>{"name":"nope","arguments":{}}</tool_call>`
	calls, _ := parseToolCalls(raw, tools)
	if len(calls) != 0 {
		t.Fatalf("undeclared function must be dropped: %+v", calls)
	}
}

func TestToolContractMentionsChoice(t *testing.T) {
	tools := []ToolDef{{Name: "f", Description: "does f", Parameters: json.RawMessage(`{"type":"object"}`)}}
	c := toolContract(tools, "name:f")
	if !strings.Contains(c, `"name": "f"`) && !strings.Contains(c, `"name":"f"`) {
		t.Fatalf("contract missing function: %s", c)
	}
	if !strings.Contains(c, "MUST call the function \"f\"") {
		t.Fatalf("contract missing forced choice: %s", c)
	}
}
