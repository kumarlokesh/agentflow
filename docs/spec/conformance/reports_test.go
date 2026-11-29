package conformance

import (
	"bytes"
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/santhosh-tekuri/jsonschema/v6"

	"github.com/kumarlokesh/agentflow"
	"github.com/kumarlokesh/agentflow/agentflowtest"
	"github.com/kumarlokesh/agentflow/cli"
	"github.com/kumarlokesh/agentflow/examples/team/triage"
	"github.com/kumarlokesh/agentflow/llm"
	"github.com/kumarlokesh/agentflow/trace/memstore"
)

const (
	reportsSchemaFile = "../reports-v1.schema.json"
	reportsSchemaURL  = "https://github.com/kumarlokesh/agentflow/docs/spec/reports-v1.schema.json"
)

// loadReports compiles the report schema in strict mode (every listed
// object forbids unlisted fields), with the trace schema it refers to.
func loadReports(t *testing.T) *jsonschema.Schema {
	t.Helper()
	c := jsonschema.NewCompiler()
	for _, f := range []struct {
		file, url string
		strict    bool
	}{{schemaFile, schemaURL, false}, {reportsSchemaFile, reportsSchemaURL, true}} {
		r, err := os.Open(f.file)
		if err != nil {
			t.Fatal(err)
		}
		doc, err := jsonschema.UnmarshalJSON(r)
		_ = r.Close()
		if err != nil {
			t.Fatalf("%s is not valid JSON: %v", f.file, err)
		}
		if f.strict {
			forbidExtra(doc, true)
		}
		if err := c.AddResource(f.url, doc); err != nil {
			t.Fatal(err)
		}
	}
	s, err := c.Compile(reportsSchemaURL)
	if err != nil {
		t.Fatal(err)
	}
	return s
}

// TestReports runs every command with -json on the example team and
// validates each document: one JSON object on stdout, valid in strict mode,
// with the same exit code as without -json.
func TestReports(t *testing.T) {
	schema := loadReports(t)
	ctx := context.Background()
	store := memstore.New()
	team := func(prompt string) agentflow.Entrypoint {
		e, err := triage.NewTriage(prompt, triage.Models{})
		if err != nil {
			t.Fatal(err)
		}
		return e
	}
	buggy, fixed := team(triage.DefaultSQLInstructions), team(triage.FixedSQLInstructions)
	res, err := buggy.Run(ctx, triage.DefaultTask, agentflow.WithStore(store))
	if err != nil {
		t.Fatal(err)
	}
	id := res.TraceID
	dir := t.TempDir()
	seen := map[string]bool{}

	run := func(e agentflow.Entrypoint, wantCode int, args ...string) map[string]any {
		t.Helper()
		cfg := cli.Config{Name: "team", Store: store, Entrypoints: []agentflow.Entrypoint{e}}
		var out, errb bytes.Buffer
		code := cli.Run(ctx, append(args, "-json"), &out, &errb, cfg)
		if code != wantCode {
			t.Fatalf("%v: exit %d, want %d\n%s%s", args, code, wantCode, out.String(), errb.String())
		}
		if !strings.HasSuffix(out.String(), "\n") || strings.Count(out.String(), "\n") != 1 {
			t.Fatalf("%v: stdout is not one line:\n%s", args, out.String())
		}
		if err := validate(schema, out.Bytes()); err != nil {
			t.Fatalf("%v: %v\n%s", args, err, out.String())
		}
		var doc map[string]any
		if err := json.Unmarshal(out.Bytes(), &doc); err != nil {
			t.Fatal(err)
		}
		seen[doc["report"].(string)] = true
		return doc
	}

	run(buggy, 0, "runs")
	run(buggy, 0, "runs", "-all")
	run(buggy, 0, "show", id)
	if doc := run(buggy, 0, "show", id, "-events", "-run", "/metrics#0/sql#0"); len(doc["runs"].([]any)) != 1 {
		t.Fatalf("show -run: %v", doc["runs"])
	}
	if doc := run(buggy, 0, "blame", id); doc["symptom"] == nil {
		t.Fatal("blame: no symptom")
	}
	run(buggy, 0, "diff", id, id)
	run(buggy, 0, "replay", id)
	if doc := run(team("Write efficient SQL."), cli.ExitDiverged, "replay", id); doc["divergences"].([]any)[0].(map[string]any)["path"] != "/metrics#0/sql#0" {
		t.Fatalf("replay: %v", doc["divergences"])
	}

	fork := run(buggy, 0, "fork", id, "-path", "/metrics#0/sql#0", "-effect", "llm#0", "-system", triage.FixedSQLInstructions, "-samples", "2", "-baseline")
	group := fork["group"].(string)
	sample := fork["treatment"].(map[string]any)["samples"].([]any)[0].(map[string]any)["trace_id"].(string)
	base := fork["baseline"].(map[string]any)["samples"].([]any)[0].(map[string]any)["trace_id"].(string)
	if doc := run(buggy, 0, "diff", "-fork", group); doc["identical"] != false || doc["fork"] == nil {
		t.Fatalf("diff -fork: %v", doc)
	}
	allPass := run(buggy, 0, "fork", id, "-path", "/metrics#0/sql#0", "-effect", "llm#0", "-system", triage.FixedSQLInstructions)
	if doc := run(buggy, 0, "diff", "-fork", allPass["group"].(string)); doc["fork"].(map[string]any)["note"] == nil {
		t.Fatalf("diff -fork, every sample passed: %v", doc)
	}
	run(buggy, cli.ExitDiverged, "fork", id, "-path", "/metrics#0/sql#0", "-effect", "llm#0", "-inject", "hurry")

	out := filepath.Join(dir, "sql.trace.jsonl")
	if doc := run(buggy, cli.ExitDiverged, "promote", sample, "-o", out); doc["promoted"] != false {
		t.Fatalf("promote against the buggy code: %v", doc)
	}
	if doc := run(buggy, cli.ExitError, "promote", base, "-o", out); doc["promoted"] != false || doc["verdict"] == nil {
		t.Fatalf("promote a failing sample: %v", doc)
	}
	if doc := run(fixed, 0, "promote", sample, "-o", out, "-verify", "tool:*"); doc["promoted"] != true {
		t.Fatalf("promote: %v", doc)
	}
	if _, err := os.Stat(out); err != nil {
		t.Fatal(err)
	}

	// A conversation: turn numbers in show, and in blame.
	chat, err := agentflow.NewAgent(agentflow.AgentConfig{Name: "chat", ModelName: "m",
		Model: agentflowtest.ModelFunc(func(context.Context, *llm.Request) (*llm.Response, error) { return agentflowtest.Reply("ok"), nil })})
	if err != nil {
		t.Fatal(err)
	}
	conv, err := chat.Run(ctx, "hi", agentflow.WithStore(store), agentflow.WithTurns("more", "bye"))
	if err != nil {
		t.Fatal(err)
	}
	if doc := run(buggy, 0, "show", conv.TraceID); doc["runs"].([]any)[0].(map[string]any)["turns"] != 3.0 {
		t.Fatalf("show turns: %v", doc["runs"])
	}
	run(buggy, 0, "blame", conv.TraceID)

	run(buggy, cli.ExitUsage, "show", "abc")
	run(buggy, cli.ExitUsage, "nope")
	run(buggy, cli.ExitError, "show", "zzzzzzzz")
	run(buggy, cli.ExitUsage, "promote", sample)

	for _, r := range []string{"runs", "show", "diff", "blame", "replay", "fork", "promote", "error"} {
		if !seen["agentflow."+r] {
			t.Errorf("no agentflow.%s document was produced", r)
		}
	}
}

// The strict schema rejects what the spec doesn't define.
func TestReportsRejects(t *testing.T) {
	schema := loadReports(t)
	for _, doc := range []string{
		`{"report":"agentflow.error","v":1,"exit":2,"error":"x","extra":1}`,
		`{"report":"agentflow.error","v":2,"exit":2,"error":"x"}`,
		`{"report":"agentflow.nope","v":1}`,
		`{"report":"agentflow.replay","v":1,"source_trace_id":"a","trace_id":"b","status":"identical","divergences":null,"verified":[],"unverified":[]}`,
	} {
		if validate(schema, []byte(doc)) == nil {
			t.Errorf("accepted: %s", doc)
		}
	}
	if err := validate(schema, []byte(`{"report":"agentflow.error","v":1,"exit":2,"error":"x"}`)); err != nil {
		t.Errorf("rejected a valid document: %v", err)
	}
}
