package agentflowtest

import (
	"bytes"
	"context"
	"errors"
	"flag"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/kumarlokesh/agentflow"
	"github.com/kumarlokesh/agentflow/llm"
	"github.com/kumarlokesh/agentflow/replay"
	"github.com/kumarlokesh/agentflow/trace"
	"github.com/kumarlokesh/agentflow/trace/memstore"
)

var record = flag.Bool("agentflow.record", false, "agentflowtest: record missing cassettes by running agents live")

// RecordEnv enables recording when set to "1" (an alternative to the
// -agentflow.record flag).
const RecordEnv = "AGENTFLOW_RECORD"

func recording() bool { return *record || os.Getenv(RecordEnv) == "1" }

// CassetteOption configures Cassette.
type CassetteOption func(*cassetteConfig)

type cassetteConfig struct {
	replay replay.Options
	turns  []llm.Blocks
}

// Turns records the cassette as a conversation: after the task, each
// message is a turn (see agentflow.WithTurns). A replay always sends the
// recorded turns, so the option matters only when recording.
func Turns(msgs ...string) CassetteOption {
	return func(c *cassetteConfig) {
		for _, m := range msgs {
			c.turns = append(c.turns, llm.Blocks{llm.Text{Text: m}})
		}
	}
}

// IgnorePaths makes the cassette disregard differences at these diff paths
// (see replay.Options.Ignore).
func IgnorePaths(paths ...string) CassetteOption {
	return func(c *cassetteConfig) { c.replay.Ignore = append(c.replay.Ignore, paths...) }
}

// Verify executes these effects during the replay and compares their
// outcomes with the recording (see replay.Options.Verify), so the cassette
// also catches changes inside tools and context providers, e.g.
// Verify("tool:*", "effect:context.*"). Verified tools really run: name only
// tools that are safe to call in tests. A wildcard selects only tools
// annotated ReadOnly.
func Verify(patterns ...string) CassetteOption {
	return func(c *cassetteConfig) { c.replay.Verify = append(c.replay.Verify, patterns...) }
}

// Opaque answers these agents' runs from the recording instead of
// re-running them (see replay.Options.Opaque).
func Opaque(agents ...string) CassetteOption {
	return func(c *cassetteConfig) { c.replay.Opaque = append(c.replay.Opaque, agents...) }
}

// Interceptors are installed on every run when the cassette is recorded and
// when it is replayed (see agentflow.WithInterceptors and
// replay.Options.Interceptors), e.g. a budget shared by a team.
func Interceptors(is ...agentflow.Interceptor) CassetteOption {
	return func(c *cassetteConfig) { c.replay.Interceptors = append(c.replay.Interceptors, is...) }
}

// Cassette replays the trace bundle at path strictly against e and returns
// the replayed run. On any divergence the test fails with the divergence
// report. The replay never reaches real models, and reaches tools only when
// they are selected with Verify.
//
// A cassette tests the code: overrides recorded in a fork sample's lineage
// are not re-applied (see replay.Options.SkipForkOverrides), so a bundle
// exported from a fork sample fails against code without the fork's fix.
// Use replay.Promote to make a cassette from a fork sample.
//
// If the file doesn't exist and recording is enabled (-agentflow.record or
// AGENTFLOW_RECORD=1), e runs live on task and the bundle is written. A
// missing file without recording enabled fails the test, so CI never makes
// live calls by accident. To re-record, delete the file.
func Cassette(t testing.TB, path string, e agentflow.Entrypoint, task string, opts ...CassetteOption) *agentflow.RunResult {
	t.Helper()
	ctx := context.Background()
	c := cassetteConfig{replay: replay.Options{SkipForkOverrides: true}}
	for _, opt := range opts {
		opt(&c)
	}
	o := c.replay
	data, err := os.ReadFile(path)
	switch {
	case errors.Is(err, os.ErrNotExist) && recording():
		return recordCassette(t, ctx, path, e, task, c)
	case errors.Is(err, os.ErrNotExist):
		t.Fatalf("cassette %s does not exist; record it with -agentflow.record or %s=1 (this runs the agent live)", path, RecordEnv)
	case err != nil:
		t.Fatalf("cassette %s: %v", path, err)
	}
	res, err := replay.RunBundle(ctx, e, bytes.NewReader(data), o)
	if err != nil {
		var de *replay.DivergenceError
		if errors.As(err, &de) {
			t.Fatalf("cassette %s: the agent no longer matches its recording.\n%s\n\nIf this change is intended, delete the cassette and re-record it.", path, de.Divergence.Summary)
		}
		t.Fatalf("cassette %s: %v", path, err)
	}
	return res.Run
}

func recordCassette(t testing.TB, ctx context.Context, path string, e agentflow.Entrypoint, task string, c cassetteConfig) *agentflow.RunResult {
	t.Helper()
	store := memstore.New()
	opts := []agentflow.RunOption{agentflow.WithStore(store), agentflow.WithInterceptors(c.replay.Interceptors...)}
	if c.turns != nil {
		opts = append(opts, agentflow.WithTurnBlocks(c.turns...))
	}
	res, err := e.Run(ctx, task, opts...)
	if res == nil {
		t.Fatalf("cassette %s: recording run failed: %v", path, err)
	}
	if err != nil {
		t.Logf("cassette %s: recorded run ended with %v (recorded anyway)", path, err)
	}
	var buf bytes.Buffer
	if err := trace.Export(ctx, &buf, store, res.TraceID, trace.BundleOptions{}); err != nil {
		t.Fatalf("cassette %s: export: %v", path, err)
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatalf("cassette %s: %v", path, err)
	}
	if err := os.WriteFile(path, buf.Bytes(), 0o644); err != nil {
		t.Fatalf("cassette %s: %v", path, err)
	}
	t.Logf("cassette %s: recorded trace %s (traces may contain prompts and tool output; review before committing)", path, res.TraceID)
	return res
}

// CassetteExt is the file extension Cassettes looks for.
const CassetteExt = ".trace.jsonl"

// Cassettes replays every cassette (*.trace.jsonl) in dir against e, each
// as a subtest named after its file, with the given options. It never
// records: a corpus grows by promotion (replay.Promote, the CLI's promote
// command) or by Cassette for a new scenario. A missing or empty dir
// passes, so the test can exist before the first cassette.
func Cassettes(t *testing.T, dir string, e agentflow.Entrypoint, opts ...CassetteOption) {
	t.Helper()
	files, err := filepath.Glob(filepath.Join(dir, "*"+CassetteExt))
	if err != nil {
		t.Fatalf("cassettes %s: %v", dir, err)
	}
	for _, f := range files {
		name := strings.TrimSuffix(filepath.Base(f), CassetteExt)
		t.Run(name, func(t *testing.T) {
			Cassette(t, f, e, "", opts...)
		})
	}
}
