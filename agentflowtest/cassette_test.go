package agentflowtest_test

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/kumarlokesh/agentflow"
	"github.com/kumarlokesh/agentflow/agentflowtest"
	"github.com/kumarlokesh/agentflow/llm"
)

func echo(t *testing.T, instructions string) *agentflow.Agent {
	t.Helper()
	a, err := agentflow.NewAgent(agentflow.AgentConfig{Name: "echo", ModelName: "m", Instructions: instructions,
		Model: agentflowtest.ModelFunc(func(_ context.Context, req *llm.Request) (*llm.Response, error) {
			return agentflowtest.Reply("echo: " + llm.TextOf(req.Messages[0].Blocks)), nil
		})})
	if err != nil {
		t.Fatal(err)
	}
	return a
}

const corpusEnv = "AGENTFLOWTEST_CORPUS"

// TestCassettesHelper runs only as TestCassettes's subprocess.
func TestCassettesHelper(t *testing.T) {
	dir := os.Getenv(corpusEnv)
	if dir == "" {
		t.Skip("run by TestCassettes")
	}
	agentflowtest.Cassettes(t, dir, echo(t, "Be brief."))
}

// Cassettes runs each file as a subtest named after it; one that no longer
// matches fails alone.
func TestCassettes(t *testing.T) {
	dir := t.TempDir()
	t.Setenv(agentflowtest.RecordEnv, "1")
	agentflowtest.Cassette(t, filepath.Join(dir, "hello.trace.jsonl"), echo(t, "Be brief."), "hello")
	agentflowtest.Cassette(t, filepath.Join(dir, "bye.trace.jsonl"), echo(t, "Be brief."), "bye")
	agentflowtest.Cassette(t, filepath.Join(dir, "changed.trace.jsonl"), echo(t, "Be verbose."), "hi")
	if err := os.WriteFile(filepath.Join(dir, "notes.txt"), []byte("not a cassette"), 0o600); err != nil {
		t.Fatal(err)
	}

	cmd := exec.Command(os.Args[0], "-test.run", "^TestCassettesHelper$", "-test.v")
	cmd.Env = append(os.Environ(), corpusEnv+"="+dir, agentflowtest.RecordEnv+"=")
	out, err := cmd.CombinedOutput()
	if err == nil {
		t.Fatalf("the corpus passed:\n%s", out)
	}
	got := string(out)
	for _, want := range []string{"--- PASS: TestCassettesHelper/hello", "--- PASS: TestCassettesHelper/bye",
		"--- FAIL: TestCassettesHelper/changed", "the agent no longer matches its recording"} {
		if !strings.Contains(got, want) {
			t.Errorf("missing %q in:\n%s", want, got)
		}
	}
	if strings.Contains(got, "notes") {
		t.Errorf("ran a file that isn't a cassette:\n%s", got)
	}
}

// A missing corpus directory passes.
func TestCassettesEmpty(t *testing.T) {
	agentflowtest.Cassettes(t, filepath.Join(t.TempDir(), "none"), echo(t, "Be brief."))
}
