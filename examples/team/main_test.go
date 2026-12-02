package main

import (
	"bytes"
	"context"
	"errors"
	"os"
	"strings"
	"testing"

	"github.com/kumarlokesh/agentflow/agentflowtest"
	"github.com/kumarlokesh/agentflow/examples/team/triage"
	"github.com/kumarlokesh/agentflow/inspect"
	"github.com/kumarlokesh/agentflow/replay"
	"github.com/kumarlokesh/agentflow/trace"
	"github.com/kumarlokesh/agentflow/trace/memstore"
)

const cassette = "testdata/triage.trace.jsonl"

// TestTriageCassette replays the whole team strictly from a committed
// recording, with the read-only tools verified. Re-record with:
//
//	AGENTFLOW_RECORD=1 go test ./examples/team   (after deleting the cassette)
func TestTriageCassette(t *testing.T) {
	team, err := triage.NewTriage(triage.DefaultSQLInstructions, triage.Models{})
	if err != nil {
		t.Fatal(err)
	}
	res := agentflowtest.Cassette(t, cassette, team, triage.DefaultTask, agentflowtest.Verify("tool:*"))
	// The recorded run is the team's failure: the sql agent's query times
	// out (see TestBlameFindsTheFault and TestForkFixesTheFailure).
	if got := res.OutputText(); got != "Checkout latency spiked at 14:05 (impact not measured); likely cause: payment-gateway timeouts." {
		t.Errorf("output = %q", got)
	}
	for _, p := range []string{"/logs#0", "/metrics#0", "/metrics#0/sql#0", "/summarizer#0"} {
		if res.Find(p) == nil {
			t.Errorf("no run at %s", p)
		}
	}
}

// Changing one sub-agent's prompt is reported in that sub-agent's run, and
// nowhere else.
func TestSubAgentChangeIsAttributed(t *testing.T) {
	data, err := os.ReadFile(cassette)
	if err != nil {
		t.Skip("no cassette yet")
	}
	team, err := triage.NewTriage("Write efficient SQL.", triage.Models{})
	if err != nil {
		t.Fatal(err)
	}
	res, err := replay.RunBundle(context.Background(), team, bytes.NewReader(data), replay.Options{})
	var de *replay.DivergenceError
	if !errors.As(err, &de) || len(res.Divergences) != 1 {
		t.Fatalf("err %v, divergences %v", err, res.Divergences)
	}
	if d := de.Divergence; d.Path != "/metrics#0/sql#0" || d.Effect != "llm#0" || d.Kind != replay.RequestMismatch {
		t.Fatalf("%s", d.Summary)
	}
}

// Forking the recording at the sql agent's first model call with the fixed
// prompt fixes the failure, and everything the change doesn't reach is
// answered from the recording.
func TestForkFixesTheFailure(t *testing.T) {
	data, err := os.ReadFile(cassette)
	if err != nil {
		t.Skip("no cassette yet")
	}
	ctx := context.Background()
	store := memstore.New()
	traceID, err := trace.Import(ctx, bytes.NewReader(data), store)
	if err != nil {
		t.Fatal(err)
	}
	team, err := triage.NewTriage(triage.DefaultSQLInstructions, triage.Models{})
	if err != nil {
		t.Fatal(err)
	}
	res, err := replay.Fork(ctx, team, store, traceID, triage.ForkOptions(3))
	if err != nil {
		t.Fatal(err)
	}
	if res.Treatment.Passed != 3 || res.Baseline.Passed != 0 {
		t.Fatalf("%s", res)
	}
	if r := res.Treatment.Samples[0].Reuse; r.RunsReplayed != 1 || r.RunsNew != 1 {
		t.Fatalf("reuse %+v", r)
	}
}

// Blame finds the injected fault: the sql agent's query that timed out,
// three runs away from the failed expectation.
func TestBlameFindsTheFault(t *testing.T) {
	data, err := os.ReadFile(cassette)
	if err != nil {
		t.Skip("no cassette yet")
	}
	ctx := context.Background()
	store := memstore.New()
	traceID, err := trace.Import(ctx, bytes.NewReader(data), store)
	if err != nil {
		t.Fatal(err)
	}
	tr, err := inspect.Load(ctx, store, traceID)
	if err != nil {
		t.Fatal(err)
	}
	b, err := inspect.Blame(tr, inspect.BlameOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if b.Symptom == nil || b.Symptom.Kind != inspect.Expectation || b.Symptom.Path != "/" || len(b.RootCauses) != 1 {
		t.Fatalf("%s", b)
	}
	c := b.RootCauses[0]
	if c.Anomaly.Path != "/metrics#0/sql#0" || c.Anomaly.Kind != inspect.ErrorResult || c.Anomaly.Effect != "tool:run_query(sql_1)" {
		t.Fatalf("root cause %s", c.Anomaly)
	}
	var hops []string
	for _, h := range c.Chain {
		hops = append(hops, h.From+">"+h.To)
	}
	if strings.Join(hops, " ") != "/metrics#0/sql#0>/metrics#0 /metrics#0>/" {
		t.Fatalf("chain %v\n%s", hops, b)
	}
	var html strings.Builder
	if err := inspect.WriteHTML(&html, tr, inspect.HTMLOptions{Blame: b}); err != nil || !strings.Contains(html.String(), "run_query") {
		t.Fatalf("html: %v", err)
	}
}

// A passing fork sample promotes into a cassette only once the code
// contains the fix, and the cassette then fails if the fix is reverted.
func TestPromotedForkIsARegressionTest(t *testing.T) {
	data, err := os.ReadFile(cassette)
	if err != nil {
		t.Skip("no cassette yet")
	}
	ctx := context.Background()
	store := memstore.New()
	traceID, err := trace.Import(ctx, bytes.NewReader(data), store)
	if err != nil {
		t.Fatal(err)
	}
	buggy, err := triage.NewTriage(triage.DefaultSQLInstructions, triage.Models{})
	if err != nil {
		t.Fatal(err)
	}
	fixed, err := triage.NewTriage(triage.FixedSQLInstructions, triage.Models{})
	if err != nil {
		t.Fatal(err)
	}
	fork, err := replay.Fork(ctx, buggy, store, traceID, triage.ForkOptions(1))
	if err != nil {
		t.Fatal(err)
	}
	sample, base := fork.Treatment.Samples[0].TraceID, fork.Baseline.Samples[0].TraceID

	// The code doesn't contain the fix yet: refused, at the fork point.
	_, err = replay.Promote(ctx, buggy, store, sample, replay.PromoteOptions{})
	var de *replay.DivergenceError
	if !errors.As(err, &de) || de.Divergence.Path != "/metrics#0/sql#0" || de.Divergence.Effect != "llm#0" {
		t.Fatalf("promote against the buggy code: %v", err)
	}
	// A failing sample is refused even when the code reproduces it.
	if _, err := replay.Promote(ctx, buggy, store, base, replay.PromoteOptions{}); !errors.Is(err, replay.ErrSampleFailed) {
		t.Fatalf("promote a failing sample: %v", err)
	}
	// With the fix in the code, the sample promotes.
	res, err := replay.Promote(ctx, fixed, store, sample, replay.PromoteOptions{Verify: []string{"tool:*"}})
	if err != nil || len(res.Bundle) == 0 || !res.Verdict.Pass {
		t.Fatalf("promote against the fixed code: %v", err)
	}
	dir := t.TempDir()
	if err := os.WriteFile(dir+"/sql-filters-by-service.trace.jsonl", res.Bundle, 0o600); err != nil {
		t.Fatal(err)
	}
	agentflowtest.Cassettes(t, dir, fixed, agentflowtest.Verify("tool:*"))

	// Reverting the fix fails the cassette (as Cassette replays it).
	cassetteOpts := replay.Options{SkipForkOverrides: true, Verify: []string{"tool:*"}}
	if _, err := replay.RunBundle(ctx, buggy, bytes.NewReader(res.Bundle), cassetteOpts); !errors.As(err, &de) || de.Divergence.Path != "/metrics#0/sql#0" {
		t.Fatalf("promoted cassette against the buggy code: %v", err)
	}
	// And a sample exported as is no longer passes for the buggy code.
	var raw bytes.Buffer
	if err := trace.Export(ctx, &raw, store, sample, trace.BundleOptions{}); err != nil {
		t.Fatal(err)
	}
	if _, err := replay.RunBundle(ctx, buggy, bytes.NewReader(raw.Bytes()), cassetteOpts); !errors.As(err, &de) {
		t.Fatalf("raw sample as a cassette against the buggy code: %v", err)
	}
}
