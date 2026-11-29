package agentflow_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/kumarlokesh/agentflow"
	"github.com/kumarlokesh/agentflow/agentflowtest"
	"github.com/kumarlokesh/agentflow/llm"
	"github.com/kumarlokesh/agentflow/replay"
	"github.com/kumarlokesh/agentflow/trace"
	"github.com/kumarlokesh/agentflow/trace/memstore"
)

// chatModel answers a turn's message: "lookup <k>" calls the lookup tool,
// "delegate <x>" asks the helper agent, "boom" fails, "wait" blocks until
// cancelled; anything else is echoed. After a tool result it reports it.
func chatModel() llm.Model {
	return agentflowtest.ModelFunc(func(ctx context.Context, req *llm.Request) (*llm.Response, error) {
		last := req.Messages[len(req.Messages)-1]
		if r, ok := last.Blocks[0].(llm.ToolResult); ok {
			return agentflowtest.Reply("found: " + llm.TextOf(r.Content)), nil
		}
		text := llm.TextOf(last.Blocks)
		prefix := strings.TrimSpace(llm.TextOf(req.System))
		switch {
		case strings.HasPrefix(text, "lookup "):
			return agentflowtest.CallTools(agentflowtest.Use(fmt.Sprintf("c%d", len(req.Messages)), "lookup", map[string]string{"key": strings.TrimPrefix(text, "lookup ")})), nil
		case strings.HasPrefix(text, "delegate "):
			return agentflowtest.CallTools(agentflowtest.Use(fmt.Sprintf("d%d", len(req.Messages)), "ask_helper", map[string]string{"task": strings.TrimPrefix(text, "delegate ")})), nil
		case text == "boom":
			return nil, &llm.Error{Code: llm.ErrCodeInvalidRequest, Message: "boom"}
		case text == "wait":
			<-ctx.Done()
			return nil, ctx.Err()
		}
		return agentflowtest.Reply(prefix + "ok: " + text), nil
	})
}

// chatAgent is the agent under test; data backs its lookup tool.
func chatAgent(t *testing.T, instructions string, data map[string]string) *agentflow.Agent {
	t.Helper()
	lookup := agentflow.NewTool(llm.ToolSpec{Name: "lookup", Annotations: &llm.ToolAnnotations{ReadOnly: true}},
		func(_ context.Context, in struct{ Key string }) (agentflow.ToolOutput, error) {
			return agentflow.TextOutput(data[in.Key]), nil
		})
	helper, err := agentflow.NewAgent(agentflow.AgentConfig{Name: "helper", ModelName: "m", Model: chatModel()})
	if err != nil {
		t.Fatal(err)
	}
	a, err := agentflow.NewAgent(agentflow.AgentConfig{Name: "chat", ModelName: "m", Model: chatModel(), Instructions: instructions,
		Tools: []agentflow.Tool{lookup, agentflow.Delegate(helper, agentflow.DelegateOptions{ToolName: "ask_helper"})}})
	if err != nil {
		t.Fatal(err)
	}
	return a
}

func turnMarkers(t *testing.T, s trace.Store, res *agentflow.RunResult) []int {
	t.Helper()
	events, err := trace.Collect(s.Events(context.Background(), res.RunID, 0))
	if err != nil {
		t.Fatal(err)
	}
	var turns []int
	for _, e := range events {
		if m, ok := e.Body.(*trace.MessageAppended); ok && m.Turn > 0 {
			turns = append(turns, m.Turn)
		}
	}
	return turns
}

func TestSessionRecordsOneRun(t *testing.T) {
	ctx := context.Background()
	store := memstore.New()
	sess, err := chatAgent(t, "", map[string]string{"a": "alpha"}).NewSession(ctx, agentflow.WithStore(store))
	if err != nil {
		t.Fatal(err)
	}
	var got []string
	for _, msg := range []string{"hello", "lookup a", "bye"} {
		r, err := sess.Send(ctx, msg)
		if err != nil {
			t.Fatal(err)
		}
		got = append(got, fmt.Sprintf("%d:%s:%d", r.Turn, r.OutputText(), r.Steps))
	}
	if strings.Join(got, " ") != "1:ok: hello:1 2:found: alpha:2 3:ok: bye:1" {
		t.Fatalf("turns: %v", got)
	}
	res, err := sess.Close(ctx)
	if err != nil || res.Status != trace.StatusCompleted || res.Turns != 3 || res.Steps != 4 || res.OutputText() != "ok: bye" {
		t.Fatalf("close: %v %+v", err, res)
	}
	if m := turnMarkers(t, store, res); fmt.Sprint(m) != "[2 3]" {
		t.Fatalf("markers %v", m)
	}
	if again, err := sess.Close(ctx); err != nil || again != res {
		t.Fatal("second Close differs")
	}
	if _, err := sess.Send(ctx, "more"); !errors.Is(err, agentflow.ErrSessionClosed) {
		t.Fatalf("send after close: %v", err)
	}
}

func TestSessionEndsOnFailedTurn(t *testing.T) {
	ctx := context.Background()
	sess, _ := chatAgent(t, "", nil).NewSession(ctx)
	if _, err := sess.Send(ctx, "hello"); err != nil {
		t.Fatal(err)
	}
	var re *agentflow.RunError
	if _, err := sess.Send(ctx, "boom"); !errors.As(err, &re) || re.Status != trace.StatusFailed {
		t.Fatalf("failing turn: %v", err)
	}
	if _, err := sess.Send(ctx, "hello"); !errors.Is(err, agentflow.ErrSessionClosed) {
		t.Fatalf("send after the end: %v", err)
	}
	res, err := sess.Close(ctx)
	if err == nil || res.Status != trace.StatusFailed || res.Turns != 2 {
		t.Fatalf("close: %v %+v", err, res)
	}
}

func TestSessionCancellation(t *testing.T) {
	// A Send's context cancels its turn and ends the session.
	sess, _ := chatAgent(t, "", nil).NewSession(context.Background())
	sendCtx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()
	if _, err := sess.Send(sendCtx, "wait"); err == nil {
		t.Fatal("cancelled turn succeeded")
	}
	if res, _ := sess.Close(context.Background()); res.Status != trace.StatusCancelled {
		t.Fatalf("status %s", res.Status)
	}

	// The session's context ends it between turns.
	ctx, stop := context.WithCancel(context.Background())
	sess, _ = chatAgent(t, "", nil).NewSession(ctx)
	if _, err := sess.Send(context.Background(), "hello"); err != nil {
		t.Fatal(err)
	}
	stop()
	if res, _ := sess.Close(context.Background()); res.Status != trace.StatusCancelled {
		t.Fatalf("status %s", res.Status)
	}
}

func TestSessionSerializesSends(t *testing.T) {
	ctx := context.Background()
	sess, _ := chatAgent(t, "", nil).NewSession(ctx)
	if _, err := sess.Send(ctx, "first"); err != nil {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	turns := make(chan int, 2)
	for _, m := range []string{"x", "y"} {
		wg.Add(1)
		go func() {
			defer wg.Done()
			r, err := sess.Send(ctx, m)
			if err != nil || r.OutputText() != "ok: "+m {
				t.Errorf("send %s: %v %v", m, err, r)
				return
			}
			turns <- r.Turn
		}()
	}
	wg.Wait()
	close(turns)
	sum := 0
	for n := range turns {
		sum += n
	}
	if res, _ := sess.Close(ctx); sum != 5 || res.Turns != 3 {
		t.Fatalf("turns sum %d, run turns %d", sum, res.Turns)
	}
}

func TestWithTurns(t *testing.T) {
	ctx := context.Background()
	res, err := chatAgent(t, "", map[string]string{"a": "alpha"}).Run(ctx, "hello", agentflow.WithTurns("lookup a", "delegate x", "bye"))
	if err != nil || res.Turns != 4 || res.OutputText() != "ok: bye" {
		t.Fatalf("%v %+v", err, res)
	}
	// Children keep counting across turns.
	if len(res.Children) != 1 || res.Children[0].Path != "/helper#0" {
		t.Fatalf("children %v", res.Children)
	}
	wf := agentflow.NewWorkflow("wf", func(context.Context, string) (string, error) { return "", nil })
	if _, err := wf.Run(ctx, "x", agentflow.WithTurns("y")); err == nil {
		t.Fatal("a workflow ran a conversation")
	}
	if _, err := chatAgent(t, "", nil).NewSession(ctx, agentflow.WithTurns("y")); err == nil {
		t.Fatal("NewSession took turns")
	}
}

// record runs the conversation and returns the store and trace ID.
func record(t *testing.T, a *agentflow.Agent, task string, turns ...string) (trace.Store, string) {
	t.Helper()
	store := memstore.New()
	res, err := a.Run(context.Background(), task, agentflow.WithStore(store), agentflow.WithTurns(turns...))
	if err != nil {
		t.Fatal(err)
	}
	return store, res.TraceID
}

func TestConversationReplay(t *testing.T) {
	ctx := context.Background()
	data := map[string]string{"a": "alpha", "b": "beta"}
	store, id := record(t, chatAgent(t, "", data), "hello", "lookup a", "lookup b")

	res, err := replay.Run(ctx, chatAgent(t, "", data), store, id, replay.Options{Verify: []string{"tool:lookup"}})
	if err != nil || res.Status != replay.Identical || res.Run.Turns != 3 {
		t.Fatalf("unchanged: %v %+v", err, res)
	}
	// A prompt change shows at the first model call.
	_, err = replay.Run(ctx, chatAgent(t, "Be kind. ", data), store, id, replay.Options{})
	var de *replay.DivergenceError
	if !errors.As(err, &de) || de.Divergence.Effect != "llm#0" {
		t.Fatalf("prompt change: %v", err)
	}
	// A change that matters only in turn 3 is reported there (step 3: turn
	// 1 took step 0, turn 2 steps 1 and 2).
	changed := map[string]string{"a": "alpha", "b": "BETA"}
	_, err = replay.Run(ctx, chatAgent(t, "", changed), store, id, replay.Options{Verify: []string{"tool:lookup"}})
	if !errors.As(err, &de) || de.Divergence.Kind != replay.OutcomeMismatch || !strings.HasPrefix(de.Divergence.Effect, "tool:lookup") || de.Divergence.Step != 3 {
		t.Fatalf("turn-3 change: %v", err)
	}
}

func TestCassetteWithTurns(t *testing.T) {
	path := t.TempDir() + "/chat.trace.jsonl"
	t.Setenv(agentflowtest.RecordEnv, "1")
	res := agentflowtest.Cassette(t, path, chatAgent(t, "", nil), "hello", agentflowtest.Turns("again", "bye"))
	t.Setenv(agentflowtest.RecordEnv, "")
	if res.Turns != 3 {
		t.Fatalf("recorded %d turns", res.Turns)
	}
	if res := agentflowtest.Cassette(t, path, chatAgent(t, "", nil), "hello"); res.Turns != 3 {
		t.Fatalf("replayed %d turns", res.Turns)
	}
}

func TestForkOfAConversationStopsAfterItsTurn(t *testing.T) {
	ctx := context.Background()
	data := map[string]string{"a": "alpha"}
	store, id := record(t, chatAgent(t, "", data), "hello", "lookup a", "delegate x", "bye")
	sys := replay.SetConfig{System: llm.Blocks{llm.Text{Text: "Fixed. "}}}

	for _, c := range []struct {
		name  string
		at    replay.Point
		cont  bool
		turns int
		out   string
	}{
		{"root effect in turn 2", replay.Point{Path: "/", Effect: "llm#1"}, false, 2, "found: alpha"},
		{"continue turns", replay.Point{Path: "/", Effect: "llm#1"}, true, 4, "Fixed.ok: bye"},
		{"child spawned in turn 3", replay.Point{Path: "/helper#0", Effect: "llm#0"}, false, 3, "found: Fixed.ok: x"},
	} {
		t.Run(c.name, func(t *testing.T) {
			res, err := replay.Fork(ctx, chatAgent(t, "", data), store, id, replay.ForkOptions{At: &c.at, Overrides: []replay.Override{sys}, ContinueTurns: c.cont})
			if err != nil {
				t.Fatal(err)
			}
			s := res.Treatment.Samples[0]
			if s.Err != nil || s.Run.Turns != c.turns || s.Run.OutputText() != c.out || !s.Verdict.Pass {
				t.Fatalf("sample: err %v turns %d output %q verdict %+v", s.Err, s.Run.Turns, s.Run.OutputText(), s.Verdict)
			}
			for _, d := range s.Divergences {
				if d.Kind == replay.MissingEffect {
					t.Fatalf("missing effect reported: %s", d.Summary)
				}
			}
		})
	}
}

// The turn field round-trips through the trace codec.
func TestTurnEncoding(t *testing.T) {
	m := llm.Message{Role: llm.RoleUser, Blocks: llm.Blocks{llm.Text{Text: "next"}}}
	line, err := trace.EncodeEvent(trace.Event{TraceID: "t", RunID: "r", Seq: 5, Body: &trace.MessageAppended{Message: &m, Turn: 2}}, trace.EncodeOptions{})
	if err != nil {
		t.Fatal(err)
	}
	var raw struct {
		Body struct {
			Turn int `json:"turn"`
		} `json:"body"`
	}
	if err := json.Unmarshal(line, &raw); err != nil || raw.Body.Turn != 2 {
		t.Fatalf("%s", line)
	}
	e, err := trace.DecodeEvent(line, nil)
	if err != nil || e.Body.(*trace.MessageAppended).Turn != 2 {
		t.Fatalf("decode: %v", err)
	}
}
