# agentflow

A Go runtime for single- and multi-agent systems in which every run is recorded as a causal trace that can be replayed against new code, diffed, and forked at any step.

> **Status: v0.1.0, the first release.** The trace format and the CLI's JSON reports are stable (v1). The Go API may still change before 1.0; every change is listed in the [CHANGELOG](CHANGELOG.md).

When an agent, or a team of agents, fails, two questions are hard to answer: **which agent's action caused it**, and **does my fix actually fix that failure?** agentflow records every model call, tool call and side effect, so you can:

- **Blame** a failure: find its root cause, in whichever agent it happened.
- **Replay** a recorded run against your current code. Replay stops at the first request that differs and shows the field that changed.
- **Fork** a run at any step of any agent with a changed prompt, model or result, and continue live. Run samples with and without the change to measure whether it fixes the failure.
- **Test** for regressions with recorded runs as `go test` fixtures, with no network calls.
- **Diff** two traces run by run, browse them as a tree, or export one HTML page.
- **Record Claude Code sessions**, sub-agents included, and inspect them with the same tools.

![A team fails; blame finds the cause; a fork shows the fix works; promote turns it into a regression test](examples/team/demo.gif)

## Install

```bash
go install github.com/kumarlokesh/agentflow/cmd/agentflow@latest   # or a binary from the releases page
go get github.com/kumarlokesh/agentflow                             # the library
go get github.com/kumarlokesh/agentflow/providers/anthropic         # also: providers/openai, providers/retry, observe/otel
```

Go 1.24 or later. All modules are released together, at the same version.

## Try it

`examples/team` is an offline team of agents (no API key) whose recorded run fails: the `sql` agent's prompt documents a stale schema, its queries time out, and the team's own check fails. The example's binary is the agentflow CLI plus `replay`, `fork` and `promote` for its team.

```bash
go run ./examples/team                     # record a run
go run ./examples/team blame <trace-id>    # the root cause
```

```
BLAME  symptom: / — expectation: "impact measured" failed: …
root cause 1: /metrics#0/sql#0 tool:run_query(sql_1) — error_result: "query timed out after 30s"
  /metrics#0/sql#0     →  /metrics#0 at tool:metrics_1/spawn:/metrics#0/sql#0
  /metrics#0           →  / at spawn:/metrics#0
```

Fork the `sql` agent's first model call with a fixed prompt, against a baseline without it. The agents the fix doesn't reach are answered from the recording:

```bash
go run ./examples/team fork <trace-id> -path /metrics#0/sql#0 -effect llm#0 \
    -system "$(go run ./examples/team -print-fix)" -samples 3 -baseline
```

```
FORK 01a2195d-2a5b  at /metrics#0/sql#0 llm#0   overrides: set_config
  treatment  3/3 pass  100%  [44%, 100%]
  baseline   0/3 pass    0%  [ 0%,  56%]
```

Then `promote <sample> -o file.trace.jsonl` turns a passing sample into a cassette. It's refused until your code contains the fix, so the cassette fails if the fix is reverted. The same team runs on Claude in `examples/team-live`. There, Claude Haiku 5.5 failed 3 of 3 recordings; the fork passed 10 of 10 samples, against 0 of 9 for the baseline.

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

// After changing the code: replay the recorded run against it.
rep, err := replay.Run(ctx, agent, store, res.TraceID, replay.Options{})
```

A recorded run becomes a regression test that fails with the divergence report when behavior changes:

```go
func TestCalculator(t *testing.T) {
    agentflowtest.Cassette(t, "testdata/calculator.trace.jsonl", newAgent(), "What is 6*7?")
}
```

The same API covers:
- teams: `Delegate` makes an agent a tool, and a `Workflow` starts agents with `Spawn` and `SpawnAll`;
- conversations: `Agent.NewSession`;
- forks: `replay.Fork`.

The [package documentation](https://pkg.go.dev/github.com/kumarlokesh/agentflow) has runnable examples of each. To give your own program the CLI, with `replay`, `fork` and `promote` for your agents, call `cli.Main(cli.Config{Entrypoints: …})`.

## In CI

- **Gate on cassettes.** `go test ./...` replays them strictly, with no model calls and no key.
- **Report where a change diverged.** Inspection and replay commands take `-json`, and exit 3 on a divergence or a failing fork. The reports are specified in [docs/spec/reports-v1.md](docs/spec/reports-v1.md).

## Claude Code sessions

```bash
agentflow import claude-code ~/.claude/projects/<project>   # every session in a project
agentflow hook claude-code -settings                        # hooks that keep traces current as you work
agentflow export <trace-id> -html -summary -o session.html
```

Each sub-agent is a child run, and each prompt you type is a turn. `blame` explains a failure within its own turn. Credentials in transcripts are redacted by default. Imported traces are for reading: agentflow doesn't run Claude Code, so they can't be replayed.

## More

- [ARCHITECTURE.md](ARCHITECTURE.md): how recording, replay, fork and blame work.
- [docs/spec/trace-v1.md](docs/spec/trace-v1.md): the trace format, with a JSON Schema, for tools in any language.
- Development: `make test`, `make check` (fmt, vet, lint, tests, spec conformance).

## License

[Apache 2.0](LICENSE)
