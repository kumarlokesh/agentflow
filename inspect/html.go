package inspect

import (
	_ "embed"
	"encoding/json"
	"fmt"
	"html/template"
	"io"
	"strings"
	"unicode/utf8"

	"github.com/kumarlokesh/agentflow/llm"
)

//go:embed html.tmpl
var htmlTemplate string

var page = template.Must(template.New("trace").Parse(htmlTemplate))

// DefaultMaxString bounds strings in the HTML view unless
// HTMLOptions.MaxString says otherwise; the bundle export is the lossless
// format.
const DefaultMaxString = 64 << 10

// SummaryMaxString is the string cap of a summary page.
const SummaryMaxString = 2 << 10

// HTMLOptions configure WriteHTML.
type HTMLOptions struct {
	// Blame, if set and it has a symptom, is shown on the page.
	Blame *BlameResult
	// MaxString cuts longer strings, with a note. 0: DefaultMaxString.
	// Negative: no cap.
	MaxString int
	// Summary leaves out each run's final conversation and marks the page
	// as a summary.
	Summary bool
}

// htmlBlame is the blame result without the anomaly list, which the page
// has from the trace.
type htmlBlame struct {
	Symptom      *Anomaly `json:"symptom"`
	RootCauses   []Cause  `json:"root_causes"`
	Consequences int      `json:"consequences"`
}

// WriteHTML writes a self-contained HTML page for browsing the trace: the
// run tree, each run's effects and conversation, its anomalies, and the
// blame result if opts.Blame is set. The page loads nothing from the
// network.
//
// The page leaves out what no reader can use: provider-opaque data on
// content blocks ("ext", e.g. reasoning signatures) is replaced by its size,
// and a tool call's input is kept on the tool effect only, not repeated in
// the model message that requested it. Strings longer than opts.MaxString
// are cut.
func WriteHTML(w io.Writer, t *Trace, opts HTMLOptions) error {
	payload := map[string]any{"trace": t}
	if b := opts.Blame; b != nil && b.Symptom != nil {
		payload["blame"] = htmlBlame{Symptom: b.Symptom, RootCauses: b.RootCauses, Consequences: b.Consequences}
	}
	limit := opts.MaxString
	if limit == 0 {
		limit = DefaultMaxString
	}
	if opts.Summary {
		payload["summary"] = map[string]any{"max_string": limit}
	}
	raw, err := json.Marshal(payload)
	if err != nil {
		return fmt.Errorf("inspect: html: %w", err)
	}
	var v map[string]any
	if err := json.Unmarshal(raw, &v); err != nil {
		return err
	}
	slim(v, opts.Summary)
	// json.Marshal escapes <, > and &, so the data can't close its script
	// element.
	data, err := json.Marshal(truncateStrings(v, limit))
	if err != nil {
		return err
	}
	return page.Execute(w, map[string]any{
		"Title": "agentflow trace " + t.ID,
		"Data":  template.JS(data), //nolint:gosec // JSON from json.Marshal, HTML-escaped
	})
}

// slim removes from the decoded payload what the page doesn't show: block
// ext (replaced by ext_bytes), tool_use inputs in model outputs whose tool
// effect is in the same run (marked input_omitted), and, for a summary,
// each run's conversation.
func slim(payload map[string]any, summary bool) {
	tr, _ := payload["trace"].(map[string]any)
	runs, _ := tr["runs"].([]any)
	for _, rv := range runs {
		r, _ := rv.(map[string]any)
		if r == nil {
			continue
		}
		if summary {
			delete(r, "conversation")
		}
		effects, _ := r["effects"].([]any)
		tools := map[string]bool{} // call IDs of the run's tool effects
		for _, ev := range effects {
			if e, _ := ev.(map[string]any); e != nil && e["kind"] == "tool" {
				if label, _ := e["label"].(string); strings.HasPrefix(label, "tool:") && !strings.Contains(label, "/") {
					id := strings.TrimPrefix(label, "tool:")
					if i := strings.LastIndex(id, "#"); i >= 0 {
						id = id[:i]
					}
					tools[id] = true
				}
			}
		}
		dropExt(r["task"])
		dropExt(r["output"])
		dropExt(r["conversation"])
		for _, ev := range effects {
			e, _ := ev.(map[string]any)
			if e == nil {
				continue
			}
			// Only fields that hold content blocks: a tool's input and a
			// custom effect's input and output are the application's JSON.
			switch e["kind"] {
			case "tool":
				dropExt(e["output"])
			case "spawn":
				dropExt(e["input"])
				dropExt(e["output"])
			case "llm":
				dropExt(e["output"])
			}
			if e["kind"] != "llm" {
				continue
			}
			msg, _ := e["output"].(map[string]any)
			blocks, _ := msg["blocks"].([]any)
			for _, bv := range blocks {
				if b, _ := bv.(map[string]any); b != nil && b["type"] == "tool_use" {
					if id, _ := b["call_id"].(string); tools[id] {
						delete(b, "input")
						b["input_omitted"] = true
					}
				}
			}
		}
	}
}

// blockTypes are the content block types whose ext dropExt removes. A
// tool's own input or output may contain objects of any shape, so only
// known block types are touched.
var blockTypes = map[string]bool{
	string(llm.TypeText): true, string(llm.TypeMedia): true, string(llm.TypeToolUse): true,
	string(llm.TypeToolResult): true, string(llm.TypeReasoning): true, string(llm.TypeData): true,
}

// dropExt replaces the ext of every content block in v by its size in
// bytes.
func dropExt(v any) {
	switch x := v.(type) {
	case map[string]any:
		if ext, ok := x["ext"]; ok {
			if typ, _ := x["type"].(string); blockTypes[typ] {
				raw, _ := json.Marshal(ext)
				delete(x, "ext")
				x["ext_bytes"] = len(raw)
			}
		}
		for _, e := range x {
			dropExt(e)
		}
	case []any:
		for _, e := range x {
			dropExt(e)
		}
	}
}

func truncateStrings(v any, limit int) any {
	if limit < 0 {
		return v
	}
	switch x := v.(type) {
	case string:
		if len(x) <= limit {
			return x
		}
		cut := limit
		for cut > 0 && !utf8.RuneStart(x[cut]) {
			cut--
		}
		return x[:cut] + fmt.Sprintf("… [%d more bytes not shown; the bundle export has everything]", len(x)-cut)
	case map[string]any:
		for k, e := range x {
			x[k] = truncateStrings(e, limit)
		}
	case []any:
		for i, e := range x {
			x[i] = truncateStrings(e, limit)
		}
	}
	return v
}
