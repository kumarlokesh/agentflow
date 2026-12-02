package replay_test

import (
	"context"
	"errors"
	"fmt"
	"strconv"
	"strings"

	"github.com/kumarlokesh/agentflow"
	"github.com/kumarlokesh/agentflow/agentflowtest"
	"github.com/kumarlokesh/agentflow/llm"
	"github.com/kumarlokesh/agentflow/replay"
	"github.com/kumarlokesh/agentflow/trace"
	"github.com/kumarlokesh/agentflow/trace/memstore"
)

// exampleCalculator builds the agent under test. Its offline model calls
// the add tool, then answers; asked in its instructions to show its work, it
// writes the sum out.
func exampleCalculator(instructions string) *agentflow.Agent {
	model := agentflowtest.ModelFunc(func(_ context.Context, req *llm.Request) (*llm.Response, error) {
		last := req.Messages[len(req.Messages)-1]
		if r, ok := last.Blocks[0].(llm.ToolResult); ok {
			if strings.Contains(llm.TextOf(req.System), "Show your work") {
				return agentflowtest.Reply("2 + 40 = " + llm.TextOf(r.Content)), nil
			}
			return agentflowtest.Reply(llm.TextOf(r.Content)), nil
		}
		return agentflowtest.CallTools(agentflowtest.Use("call_1", "add", map[string]int{"a": 2, "b": 40})), nil
	})
	add := agentflow.NewTool(llm.ToolSpec{Name: "add"},
		func(_ context.Context, in struct{ A, B int }) (agentflow.ToolOutput, error) {
			return agentflow.TextOutput(strconv.Itoa(in.A + in.B)), nil
		})
	a, err := agentflow.NewAgent(agentflow.AgentConfig{
		Name: "calculator", Model: model, ModelName: "example-model",
		Instructions: instructions, Tools: []agentflow.Tool{add},
	})
	if err != nil {
		panic(err)
	}
	return a
}

// recordExample runs the agent once and returns the store and the trace ID.
func recordExample(instructions string) (trace.Store, string) {
	store := memstore.New()
	res, err := exampleCalculator(instructions).Run(context.Background(), "What is 2 + 40?", agentflow.WithStore(store))
	if err != nil {
		panic(err)
	}
	return store, res.TraceID
}

// Replaying a recorded run against unchanged code makes no model or tool
// calls; a change is reported at the first request it alters.
func ExampleRun() {
	ctx := context.Background()
	store, traceID := recordExample("Use the add tool.")

	same, err := replay.Run(ctx, exampleCalculator("Use the add tool."), store, traceID, replay.Options{})
	if err != nil {
		panic(err)
	}
	fmt.Println("unchanged code:", same.Status)

	changed, err := replay.Run(ctx, exampleCalculator("Add numbers with the add tool."), store, traceID, replay.Options{})
	var de *replay.DivergenceError
	if !errors.As(err, &de) {
		panic(err)
	}
	d := changed.Divergences[0]
	fmt.Println("changed prompt:", changed.Status, "at", d.Effect, "-", d.Kind, d.Diffs[0].Path)
	// Output:
	// unchanged code: identical
	// changed prompt: diverged at llm#0 - request_mismatch system[0].text
}

// A fork re-runs a recorded run up to a point, changes something there,
// and continues live. The model call that writes the answer (llm#1) is
// forked with new instructions; the tool call before it is answered from
// the recording.
func ExampleFork() {
	store, traceID := recordExample("Use the add tool.")
	showsWork := func(r *agentflow.RunResult) replay.Verdict {
		return replay.Verdict{Pass: strings.Contains(r.OutputText(), "=")}
	}

	res, err := replay.Fork(context.Background(), exampleCalculator("Use the add tool."), store, traceID, replay.ForkOptions{
		At:        &replay.Point{Path: "/", Effect: "llm#1"},
		Overrides: []replay.Override{replay.SetConfig{System: llm.Blocks{llm.Text{Text: "Use the add tool. Show your work."}}}},
		Samples:   3,
		Baseline:  true, // also 3 samples without the change
		Check:     showsWork,
	})
	if err != nil {
		panic(err)
	}
	fmt.Printf("treatment: %d/%d pass\n", res.Treatment.Passed, len(res.Treatment.Samples))
	fmt.Printf("baseline:  %d/%d pass\n", res.Baseline.Passed, len(res.Baseline.Samples))
	// Output:
	// treatment: 3/3 pass
	// baseline:  0/3 pass
}
