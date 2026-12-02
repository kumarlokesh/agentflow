package inspect

import (
	"encoding/json"
	"strings"
	"testing"
)

func decode(t *testing.T, s string) map[string]any {
	t.Helper()
	var v map[string]any
	if err := json.Unmarshal([]byte(s), &v); err != nil {
		t.Fatal(err)
	}
	return v
}

// TestSlim checks the page's payload rules: block ext replaced by its size
// (only on content blocks), tool inputs kept once, unanswered calls keeping
// theirs, and conversations dropped only in a summary.
func TestSlim(t *testing.T) {
	const payload = `{"trace":{"runs":[{"path":"/","conversation":[{"role":"assistant","blocks":[{"type":"reasoning","text":"r","ext":{"signature":"xyz"}}]}],
		"effects":[
			{"kind":"llm","label":"llm#0","output":{"role":"assistant","blocks":[
				{"type":"reasoning","text":"r","ext":{"signature":"xyz"}},
				{"type":"tool_use","call_id":"c1","name":"read","input":{"path":"a"}},
				{"type":"tool_use","call_id":"c2","name":"read","input":{"path":"b"}}]}},
			{"kind":"tool","label":"tool:c1","input":{"path":"a","type":"text","ext":"user data"}}]}]}}`

	full := decode(t, payload)
	slim(full, false)
	run := full["trace"].(map[string]any)["runs"].([]any)[0].(map[string]any)
	blocks := run["effects"].([]any)[0].(map[string]any)["output"].(map[string]any)["blocks"].([]any)
	reasoning, answered, unanswered := blocks[0].(map[string]any), blocks[1].(map[string]any), blocks[2].(map[string]any)
	if _, ok := reasoning["ext"]; ok || reasoning["ext_bytes"] != len(`{"signature":"xyz"}`) {
		t.Errorf("reasoning ext not replaced by its size: %v", reasoning)
	}
	if _, ok := answered["input"]; ok || answered["input_omitted"] != true {
		t.Errorf("answered tool_use still carries its input: %v", answered)
	}
	if _, ok := unanswered["input"]; !ok {
		t.Errorf("unanswered tool_use lost its input: %v", unanswered)
	}
	toolInput := run["effects"].([]any)[1].(map[string]any)["input"].(map[string]any)
	if toolInput["ext"] != "user data" {
		t.Errorf("a tool's own input was changed: %v", toolInput)
	}
	conv := run["conversation"].([]any)[0].(map[string]any)["blocks"].([]any)[0].(map[string]any)
	if _, ok := conv["ext"]; ok {
		t.Errorf("conversation block kept its ext: %v", conv)
	}

	sum := decode(t, payload)
	slim(sum, true)
	if _, ok := sum["trace"].(map[string]any)["runs"].([]any)[0].(map[string]any)["conversation"]; ok {
		t.Error("summary kept the conversation")
	}
}

func TestTruncateStrings(t *testing.T) {
	long := strings.Repeat("é", 100) // 200 bytes
	if got := truncateStrings(long, -1); got != long {
		t.Error("a negative limit cut the string")
	}
	got := truncateStrings(map[string]any{"s": long}, 51).(map[string]any)["s"].(string)
	if !strings.HasPrefix(got, strings.Repeat("é", 25)+"…") || !strings.Contains(got, "150 more bytes") {
		t.Errorf("cut at a rune boundary with a note: %q", got)
	}
}
