# agentflow

A Go runtime for single- and multi-agent systems in which every run is recorded as a causal trace that can be replayed against new code, diffed, and forked at any step.

> **Status: pre-release.** No version has been published yet; the API and trace format may still change before v0.1.

## Why

When an agent, or a team of agents, fails, two questions are hard to answer:

1. **Which agent's action caused it?**
2. **Does my fix actually fix *that* failure?**

agentflow records every model call, tool call, and side effect in a trace. You can then:

- **Replay** a recorded run against your *current* code. Replay stops at the first request that differs from the recording and reports exactly which field changed. With `Verify`, it also runs the tools and context providers you name and compares their results, so a change inside a tool is caught too.
- **Test** for regressions by using recorded runs as `go test` fixtures, with no network calls.
- **Blame** a failure: from a failed check or run, find the root-cause anomalies upstream of it, in whichever agent they happened, and the runs that carried them.
- **Diff** two traces run by run, including two independent live runs (tool call IDs and provider noise are normalized).
- **Browse** a trace in a terminal tree view, or export it as one self-contained HTML page.
- **Record Claude Code sessions** as traces, sub-agents included, and inspect them with the same tools.
- **Fork** a recorded run at any step of any agent with a changed prompt, model, message or result, and continue live from there. Everything the change doesn't reach is answered from the recording. Run several samples with and without the change to see whether your fix actually fixes that failure.
- **Trace teams** of agents as one tree: agents delegate to agents as tools, or a workflow runs them in sequence or in parallel. Replaying a team reports a change in the sub-agent where it was made.

## Current state

| Area | State |
|---|---|
| Agent runtime with tools, context providers, and interceptors (permissions, token budgets, rate limits) | Working |
| Anthropic and OpenAI providers (including reasoning blocks), retries, MCP tools | Working |
| Trace format: JSONL file store, deduplicated blobs, opt-in secret redaction, portable bundles | Working |
| Replay against current code, with field-level divergence reports; cassettes for `go test` | Working |
| CLI: run tree, tree-aware `diff`, `blame`, HTML export; `replay` and `fork` in your own binary (package `cli`); OpenTelemetry | Working |
| Multi-agent run trees: delegation, workflows, parallel children; team replay | Working |
| Fork with overrides, team-aware spreading, samples, baseline arm and pass rates | Working |
| Recording Claude Code sessions (sub-agents as child runs), live through hooks | Working |
| Conversations: an agent session recorded as one run, one turn per message; replay, fork and blame by turn | Working |
| CI: `-json` reports on every inspection and replay command, promoting a fork sample to a cassette, cassette directories | Working |

## Try it

Requires Go 1.24+. The calculator example uses an offline model, so it needs no API key.

```bash
go run ./examples/calculator                     # records a run to .agentflow/
go run ./examples/calculator -replay <trace-id>  # identical: no model or tool calls
go run ./examples/calculator -replay <trace-id> -instructions "Answer in Roman numerals."
go run ./cmd/agentflow show <trace-id>           # the run tree; -events for every event
```

The third command simulates a code change. The replay stops at the first model call and shows what changed:

```
DIVERGED in / at llm#0 (step 0) — request_mismatch
  system[0].text changed:
    - You are a careful calculator. Use the calculator tool for arithmetic and show the steps.
    + Answer in Roman numerals.
```

A team works the same way. `examples/team` runs a workflow whose agents delegate to each other, and its recorded run fails: the `sql` agent's prompt documents a stale schema, its queries time out, and the summary can't state the measured impact, so the team's own check (`agentflow.Expect`) fails. The example's binary is the agentflow CLI plus `replay` and `fork` for its team (package `cli`):

```bash
go run ./examples/team                     # records a run, prints its tree
go run ./examples/team show <trace-id>     # the run tree, anomalies marked
go run ./examples/team blame <trace-id>    # the root cause of the failure
```

```
/                       workflow  incident-triage  completed            spawn:logs#0 spawn:metrics#0 spawn:summarizer#0
                        ✗ expectation: "impact measured" failed: Checkout latency spiked at 14:05 (impact not measured); likely cause: payment-gateway timeouts.
├─ /logs#0              agent     logs             completed  2 steps   llm#0 tool:search_logs llm#1
├─ /metrics#0           agent     metrics          completed  2 steps   llm#0 tool:query_db→sql#0 llm#1
│  └─ /metrics#0/sql#0  agent     sql              completed  2 steps   llm#0 tool:run_query! llm#1
└─ /summarizer#0        agent     summarizer       completed  1 step    llm#0

BLAME  symptom: / — expectation: "impact measured" failed: Checkout latency spiked at 14:05 (impact not measured); likely cause: payment-gateway timeouts.
root cause 1: /metrics#0/sql#0 tool:run_query(sql_1) — error_result: "query timed out after 30s"
  /metrics#0/sql#0     →  /metrics#0 at tool:metrics_1/spawn:/metrics#0/sql#0
  /metrics#0           →  / at spawn:/metrics#0
```

Changing one sub-agent's prompt is reported in that sub-agent's run:

```bash
go run ./examples/team -sql-instructions "Write efficient SQL." replay <trace-id>
```

```
DIVERGED in /metrics#0/sql#0 at llm#0 (step 0) — request_mismatch
  system[0].text changed:
    - You write one SQL query per question against the metrics database and report the…
    + Write efficient SQL.
```

Fork the failure at the `sql` agent's first model call with a fixed prompt, with a baseline arm without it:

```bash
go run ./examples/team fork <trace-id> -path /metrics#0/sql#0 -effect llm#0 \
    -system "$(go run ./examples/team -print-fix)" -samples 3 -baseline
```

```
FORK 01a2195d-2a5b  at /metrics#0/sql#0 llm#0   overrides: set_config
  treatment  3/3 pass  100%  [44%, 100%]
  baseline   0/3 pass    0%  [ 0%,  56%]
  (small samples: the intervals are wide)
  treatment  reuse per sample (median): runs 1 replayed / 3 live / 1 new · effects 4 from recording / 5 live · ~45 tokens saved
  baseline   reuse per sample (median): runs 4 replayed / 1 live / 0 new · effects 6 from recording / 3 live · ~75 tokens saved
```

A sample passes when it completes with no failed expectation. The `logs` agent, which the fix doesn't reach, is answered entirely from the recording in every sample. To browse any trace, `export <trace-id> -html -o trace.html` writes one self-contained page: the tree, each run's effects and conversation, and the blame result.

The same team runs on Claude in `examples/team-live` (`ANTHROPIC_API_KEY` required; replay needs no key). On Claude Haiku 5.5, all three recorded runs failed the same way: the `sql` agent retried unfiltered queries until it gave up. Forking one of them with the fixed prompt passed 10 of 10 samples, against 0 of 9 for the baseline (the tenth baseline sample hit the fork's per-sample token budget). `diff` between a baseline sample and a treatment sample places the change at `/metrics#0`'s delegated query and the runs downstream of it:

```bash
go run ./examples/team-live                     # a live run, usually failing
go run ./examples/team-live fork <trace-id> -path /metrics#0/sql#0 -effect llm#0 \
    -system "$(go run ./examples/team-live -print-fix)" -samples 10 -baseline
go run ./examples/team-live diff <baseline-sample> <treatment-sample>
```

Once a fork shows that a fix works, keep it fixed. Compare the arms, change the code, then promote a passing sample into a cassette:

```bash
go run ./examples/team diff -fork <group>        # a failing sample against a passing one
go run ./examples/team promote <sample> -o testdata/agentflow/sql-filters-by-service.trace.jsonl
```

```
not promoted: the current code doesn't reproduce sample 01a223e7-e304 yet.
Without the fork's overrides, the replay differs here; make the code do what the fork did:

DIVERGED in /metrics#0/sql#0 at llm#0 (step 0) — request_mismatch
  system[0].text changed:
    - …chema: latency(minute TEXT 'HH:MM' UTC, service TEXT, p99_ms INTEGER), one row per service per minute. Always filter by …
    + …chema: latency(minute TEXT 'HH:MM' UTC, p99_ms INTEGER), the site-wide p99 latency per minute.
```

`promote` replays the sample against your current code without the fork's overrides, so it succeeds only once the code contains the fix. The file it writes is that replay: as a cassette, it passes with the fix and fails if the fix is reverted. (A fork sample exported as is would pass either way, because the fork's overrides would supply the fix.) Run `promote` again with the fixed code (here, `-sql-instructions "$(go run ./examples/team -print-fix)"`), and it writes the file.

Other examples that call real providers are in `examples/anthropic-agent`, `examples/openai-agent`, `examples/mcp-agent`, and `examples/otel-agent`.

## In code

```go
agent, _ := agentflow.NewAgent(agentflow.AgentConfig{
    Name:         "calculator",
    Model:        anthropic.New(os.Getenv("ANTHROPIC_API_KEY")),
    ModelName:    "claude-opus-5-5",
    Instructions: "Use the calculator tool for arithmetic.",
    Tools:        []agentflow.Tool{calculator},
    Store:        store, // e.g. filestore.Open(".agentflow", filestore.Options{})
})
res, err := agent.Run(ctx, "What is 6*7?")

// Later, after changing the code: replay the recorded run.
rep, err := replay.Run(ctx, agent, store, res.TraceID, replay.Options{})
```

In tests, a recorded run becomes a regression test that fails with a divergence report when behavior changes:

```go
func TestCalculator(t *testing.T) {
    agentflowtest.Cassette(t, "testdata/calculator.trace.jsonl", newAgent(), "What is 6*7?",
        // Also run read-only tools and context providers, and compare their
        // results with the recording, to catch changes inside them.
        agentflowtest.Verify("tool:*", "effect:context.*"))
}
```

A directory of cassettes runs as one test, one subtest per file. Promoted cassettes go there:

```go
func TestRegressions(t *testing.T) {
    agentflowtest.Cassettes(t, "testdata/agentflow", newTriage(), agentflowtest.Verify("tool:*"))
}
```

Without `Verify`, tool and context-provider results come from the recording: replay checks what your code asks for and what it does with the answers, not the code behind the effect. Verify only what is deterministic in tests; a tool that reads a live database will differ for reasons unrelated to your code.

A conversation is one run with several turns. Each `Send` is a turn; `Close` ends the run:

```go
sess, _ := agent.NewSession(ctx, agentflow.WithStore(store))
t1, _ := sess.Send(ctx, "Why is checkout slow?")         // turn 1: the task
t2, _ := sess.Send(ctx, "Which service should I page?")  // turn 2
res, _ := sess.Close(ctx)                                 // res.Turns == 2
```

`agentflow.WithTurns("…", "…")` runs a scripted conversation in one `Run` call, and `agentflowtest.Turns(...)` records a cassette as one. Replay sends the recorded turns again. A fork's samples end after the turn the fork point is in, because later turns were written in reply to answers the fork changes (`ForkOptions.ContinueTurns` sends them anyway).

Teams are built from the same agents. A delegate tool lets one agent's model start another agent; a workflow starts agents from Go code. Every run lands in one trace, and `replay.Run` and cassettes accept a workflow as well as an agent:

```go
sql, _ := agentflow.NewAgent(agentflow.AgentConfig{Name: "sql" /* … */})
metrics, _ := agentflow.NewAgent(agentflow.AgentConfig{Name: "metrics",
    Tools: []agentflow.Tool{agentflow.Delegate(sql, agentflow.DelegateOptions{ToolName: "query_db"})} /* … */})

triage := agentflow.NewWorkflow("incident-triage", func(ctx context.Context, incident string) (string, error) {
    found, err := agentflow.SpawnAll(ctx, []agentflow.SpawnSpec{   // in parallel
        {Agent: logs, Task: "Find errors related to: " + incident},
        {Agent: metrics, Task: "Find anomalies related to: " + incident},
    })
    if err != nil {
        return "", err
    }
    sum, err := agentflow.Spawn(ctx, summarizer, found[0].OutputText()+"\n"+found[1].OutputText())
    if err != nil {
        return "", err
    }
    return sum.OutputText(), nil
})
res, err := triage.Run(ctx, "checkout latency spike at 14:05 UTC", agentflow.WithStore(store))
```

A fork takes a fork point, overrides, and a check:

```go
res, err := replay.Fork(ctx, triage, store, traceID, replay.ForkOptions{
    At:        &replay.Point{Path: "/metrics#0/sql#0", Effect: "llm#0"},
    Overrides: []replay.Override{replay.SetConfig{System: llm.Blocks{llm.Text{Text: fixedPrompt}}}},
    Samples:   5,
    Baseline:  true, // also 5 samples without the change
    Check: func(r *agentflow.RunResult) replay.Verdict {
        return replay.Verdict{Pass: strings.Contains(r.OutputText(), "payment-gateway")}
    },
})
fmt.Println(res) // pass rates with 95% intervals, reuse per arm
```

## In CI

Every inspection and replay command takes `-json` and prints one JSON document, with the same exit codes: 0 ok, 1 error, 2 usage, 3 diverged (a replay that diverged, a fork whose treatment had failing samples, a refused promotion). The documents are specified in [`docs/spec/reports-v1.md`](docs/spec/reports-v1.md), with a JSON Schema.

- **Gate on cassettes.** `go test ./...` replays every cassette strictly: no model calls, no API key.
- **Say where a change diverged.** In your own binary (`cli.Main` with your agents), `replay <trace-id> -json` exits 3 on a divergence, and `divergences[0]` has the run path, the effect and the field diffs for a PR comment.
- **Track a fix on live models.** A scheduled job with a key runs `fork … -samples 10 -baseline -json` and records `treatment.pass_rate` with its interval (`low95`, `high95`).

```bash
mytool replay "$TRACE" -json > replay.json || code=$?
if [ "${code:-0}" = 3 ]; then jq -r '.divergences[0] | "\(.path) \(.effect): \(.kind)"' replay.json; fi
```

## Recording Claude Code sessions

A Claude Code session, with its sub-agents, can be recorded as a trace tree: the main conversation is the root run, and each sub-agent (`Explore`, `Plan`, your own agents) a child run. `show`, `diff`, `blame` and `export -html` then work on it. Recording is read-only: agentflow doesn't run Claude Code, so these traces can't be replayed or forked.

```bash
go install github.com/kumarlokesh/agentflow/cmd/agentflow@latest
agentflow import claude-code ~/.claude/projects/<project>        # every session in a project
agentflow hook claude-code -settings                             # hooks that keep traces current as you work
```

Add the printed hooks to `.claude/settings.json`: each turn, sub-agent and session end then updates the trace in the project's `.agentflow/`. Credentials found in transcripts (API keys, tokens) are redacted by default.

Each prompt you type is a turn, and `blame` explains a failure from its own turn: in a long session, what went wrong hours earlier isn't blamed for what goes wrong now. `blame -across-turns` lifts that, and the report says how many earlier anomalies it left out. Text Claude Code adds as a user message (IDE context alone, background agents' results, command output) doesn't start a turn. Sessions imported before turns were recorded get them when re-imported into a new store.

To give your own program the CLI, with `replay` and `fork` for your agents:

```go
func main() {
    cli.Main(cli.Config{Entrypoints: []agentflow.Entrypoint{triage}}) // runs, show, diff, blame, export, replay, fork
}
```

How it works: [ARCHITECTURE.md](ARCHITECTURE.md). The trace format is specified in [docs/spec/trace-v1.md](docs/spec/trace-v1.md), with a [JSON Schema](docs/spec/trace-v1.schema.json).

## Development

```bash
make test    # tests with the race detector
make check   # fmt, vet, lint, test, trace schema conformance
```

## License

[Apache 2.0](LICENSE)
