package inspect_test

import (
	"context"
	"fmt"
	"strings"
	"testing"

	"github.com/kumarlokesh/agentflow"
	"github.com/kumarlokesh/agentflow/agentflowtest"
	"github.com/kumarlokesh/agentflow/inspect"
	"github.com/kumarlokesh/agentflow/llm"
	"github.com/kumarlokesh/agentflow/trace/memstore"
)

// conversation records three turns:
//
//	turn 1  "lookup"    the lookup tool returns an error result
//	turn 2  "delegate"  the helper's lookup returns an error result; then
//	                    the root's check fails an expectation
//	turn 3  "check"     the check fails an expectation
func conversation(t *testing.T) *inspect.Trace {
	t.Helper()
	ctx := context.Background()
	lookup := agentflow.NewTool(llm.ToolSpec{Name: "lookup"}, func(context.Context, struct{}) (agentflow.ToolOutput, error) {
		return agentflow.ErrorOutput("no such key"), nil
	})
	check := agentflow.NewTool(llm.ToolSpec{Name: "check"}, func(ctx context.Context, _ struct{}) (agentflow.ToolOutput, error) {
		agentflow.Expect(ctx, "consistent", false, "the numbers don't add up")
		return agentflow.TextOutput("checked"), nil
	})
	model := agentflowtest.ModelFunc(func(_ context.Context, req *llm.Request) (*llm.Response, error) {
		last := req.Messages[len(req.Messages)-1]
		if r, ok := last.Blocks[0].(llm.ToolResult); ok {
			if strings.HasPrefix(r.CallID, "d") {
				return agentflowtest.CallTools(agentflowtest.Use("k2", "check", map[string]string{})), nil
			}
			return agentflowtest.Reply("done"), nil
		}
		switch llm.TextOf(last.Blocks) {
		case "lookup", "please":
			return agentflowtest.CallTools(agentflowtest.Use("c1", "lookup", map[string]string{})), nil
		case "delegate":
			return agentflowtest.CallTools(agentflowtest.Use("d1", "ask_helper", map[string]string{"task": "please"})), nil
		case "check":
			return agentflowtest.CallTools(agentflowtest.Use("k3", "check", map[string]string{})), nil
		}
		return agentflowtest.Reply("?"), nil
	})
	helper, err := agentflow.NewAgent(agentflow.AgentConfig{Name: "helper", ModelName: "m", Model: model, Tools: []agentflow.Tool{lookup}})
	if err != nil {
		t.Fatal(err)
	}
	root, err := agentflow.NewAgent(agentflow.AgentConfig{Name: "chat", ModelName: "m", Model: model,
		Tools: []agentflow.Tool{lookup, check, agentflow.Delegate(helper, agentflow.DelegateOptions{ToolName: "ask_helper"})}})
	if err != nil {
		t.Fatal(err)
	}
	store := memstore.New()
	res, err := root.Run(ctx, "lookup", agentflow.WithStore(store), agentflow.WithTurns("delegate", "check"))
	if err != nil {
		t.Fatal(err)
	}
	tr, err := inspect.Load(ctx, store, res.TraceID)
	if err != nil {
		t.Fatal(err)
	}
	return tr
}

func TestTurnsInInspection(t *testing.T) {
	tr := conversation(t)
	root := tr.Find("/")
	if len(root.Turns) != 3 || len(tr.Find("/helper#0").Turns) != 1 {
		t.Fatalf("turns: root %v, helper %v", root.Turns, tr.Find("/helper#0").Turns)
	}
	var turns []int
	for _, e := range root.Effects {
		turns = append(turns, e.Turn)
	}
	if turns[0] != 1 || turns[len(turns)-1] != 3 {
		t.Fatalf("effect turns %v", turns)
	}
	var out strings.Builder
	if err := inspect.RenderTree(&out, tr); err != nil || !strings.Contains(out.String(), "3 turns") {
		t.Fatalf("tree:\n%s", out.String())
	}
}

func TestBlameStaysInTheSymptomsTurn(t *testing.T) {
	tr := conversation(t)
	// The turn-3 expectation: nothing in turn 3 explains it; the three
	// earlier anomalies are across turns.
	b, err := inspect.Blame(tr, inspect.BlameOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if b.Turn != 3 || len(b.RootCauses) != 0 || b.EarlierTurns != 3 || !strings.Contains(b.String(), "earlier turns: 3 anomalies") {
		t.Fatalf("barriers:\n%s", b)
	}
	// Across turns, the turn-1 error is the root cause.
	b, err = inspect.Blame(tr, inspect.BlameOptions{AcrossTurns: true})
	if err != nil {
		t.Fatal(err)
	}
	if len(b.RootCauses) != 1 || b.RootCauses[0].Anomaly.Effect != "tool:lookup(c1)" || b.RootCauses[0].Anomaly.Path != "/" || b.EarlierTurns != 0 {
		t.Fatalf("across turns:\n%s", b)
	}
	// The turn-2 expectation is explained by the helper's error, joined
	// in turn 2.
	var turn2 *inspect.Anomaly
	for _, a := range tr.Find("/").Anomalies {
		if a.Kind == inspect.Expectation && tr.Find("/").TurnAt(a.Seq) == 2 {
			turn2 = a
		}
	}
	if turn2 == nil {
		t.Fatal("no turn-2 expectation")
	}
	b, err = inspect.Blame(tr, inspect.BlameOptions{At: fmt.Sprintf("/@%d", turn2.Seq)})
	if err != nil {
		t.Fatal(err)
	}
	if b.Turn != 2 || len(b.RootCauses) != 1 || b.RootCauses[0].Anomaly.Path != "/helper#0" || b.EarlierTurns != 1 {
		t.Fatalf("turn 2:\n%s", b)
	}
}
