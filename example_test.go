package agentflow_test

import (
	"context"
	"fmt"
	"strconv"

	"github.com/kumarlokesh/agentflow"
	"github.com/kumarlokesh/agentflow/agentflowtest"
	"github.com/kumarlokesh/agentflow/llm"
	"github.com/kumarlokesh/agentflow/trace/memstore"
)

// adder is an offline stand-in for a real model: asked to add, it calls the
// add tool, then reports the tool's result.
func adder() llm.Model {
	return agentflowtest.ModelFunc(func(_ context.Context, req *llm.Request) (*llm.Response, error) {
		last := req.Messages[len(req.Messages)-1]
		if r, ok := last.Blocks[0].(llm.ToolResult); ok {
			return agentflowtest.Reply("The sum is " + llm.TextOf(r.Content) + "."), nil
		}
		var a, b int
		if _, err := fmt.Sscanf(llm.TextOf(last.Blocks), "Add %d and %d", &a, &b); err != nil {
			return agentflowtest.Reply("I can only add."), nil
		}
		return agentflowtest.CallTools(agentflowtest.Use("call_1", "add", map[string]int{"a": a, "b": b})), nil
	})
}

func addTool() agentflow.Tool {
	return agentflow.NewTool(llm.ToolSpec{Name: "add", Description: "Adds two integers."},
		func(_ context.Context, in struct{ A, B int }) (agentflow.ToolOutput, error) {
			return agentflow.TextOutput(strconv.Itoa(in.A + in.B)), nil
		})
}

// An agent run is recorded as a trace: every model call and tool call, in
// order, in the store.
func ExampleAgent_Run() {
	store := memstore.New()
	agent, err := agentflow.NewAgent(agentflow.AgentConfig{
		Name:         "calculator",
		Model:        adder(), // e.g. anthropic.New(apiKey) for a real model
		ModelName:    "example-model",
		Instructions: "Use the add tool for arithmetic.",
		Tools:        []agentflow.Tool{addTool()},
		Store:        store,
	})
	if err != nil {
		panic(err)
	}
	res, err := agent.Run(context.Background(), "Add 2 and 40")
	if err != nil {
		panic(err)
	}
	fmt.Println(res.OutputText())
	fmt.Println(res.Status, res.Steps, "steps")
	// Output:
	// The sum is 42.
	// completed 2 steps
}

// A session is a conversation recorded as one run, one turn per Send.
func ExampleAgent_NewSession() {
	agent, err := agentflow.NewAgent(agentflow.AgentConfig{
		Name: "calculator", Model: adder(), ModelName: "example-model",
		Tools: []agentflow.Tool{addTool()},
	})
	if err != nil {
		panic(err)
	}
	ctx := context.Background()
	sess, err := agent.NewSession(ctx, agentflow.WithStore(memstore.New()))
	if err != nil {
		panic(err)
	}
	for _, msg := range []string{"Add 1 and 2", "Add 3 and 4"} {
		t, err := sess.Send(ctx, msg)
		if err != nil {
			panic(err)
		}
		fmt.Printf("turn %d: %s\n", t.Turn, t.OutputText())
	}
	res, err := sess.Close(ctx)
	if err != nil {
		panic(err)
	}
	fmt.Println(res.Status, res.Turns, "turns in one run")
	// Output:
	// turn 1: The sum is 3.
	// turn 2: The sum is 7.
	// completed 2 turns in one run
}
