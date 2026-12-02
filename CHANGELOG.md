# Changelog

All notable changes to agentflow are listed here. Versions follow [Semantic Versioning](https://semver.org/). Before 1.0, a minor version may change the Go API; such changes are listed under **Breaking**. The trace format and the CLI reports have their own versions (see below) and are not broken within a major version.

## [0.1.0] - 2026-12-02

The first release. agentflow records every run of an agent, or a team of agents, as a causal trace that can be replayed against new code, diffed, blamed, and forked at any step.

### Modules

| Module | Contents |
|---|---|
| `github.com/kumarlokesh/agentflow` | Runtime, trace format and stores, replay and fork, inspection, CLI, test helpers. Depends only on the standard library and `google/uuid`. |
| `…/providers/anthropic` | Anthropic Messages API model, including reasoning blocks. |
| `…/providers/openai` | OpenAI Chat Completions model, and OpenAI-compatible servers. |
| `…/providers/retry` | Retries with backoff for any model; attempts are recorded. |
| `…/observe/otel` | OpenTelemetry traces and metrics from agentflow runs. |

All modules are released together, at the same version. Go 1.24 or later (1.25 for `observe/otel`).

### Recording

- Agents with tools, MCP tools, context providers (memory, RAG) and interceptors (permissions, token budgets, rate limits, timeouts). Every model call, tool call, context lookup and user-declared side effect (`agentflow.Do`, `Now`, `NewID`) crosses one effect boundary and is recorded there.
- Teams as one trace tree: an agent delegates to another as a tool (`Delegate`), or a workflow starts agents in sequence or in parallel (`Spawn`, `SpawnAll`). Each run has a stable path, e.g. `/metrics#0/sql#0`. Tree-wide limits on depth, number of runs and concurrency.
- Parallel tool calls and parallel children are recorded in a deterministic order, whatever their timing.
- Conversations: `Agent.NewSession` / `Send` / `Close` record a multi-turn session as one run, one turn per message; `WithTurns` runs a scripted one.
- Expectations (`agentflow.Expect`) record application-level checks in the trace.
- Optional declarations of the shared resources a tool reads and writes, used by blame and fork.

### Trace format and storage

- Trace format v1: append-only JSONL per run, with a per-run sequence and causal links. Requests are stored once and reconstructed from the conversation, so storage grows linearly with run length. Large values go to content-addressed blobs.
- Specified in `docs/spec/trace-v1.md`, with a JSON Schema and a conformance suite. Stable as of this release.
- File store (`trace/filestore`), in-memory store, portable bundles (one file per trace).
- Opt-in secret redaction at write time (`trace.SecretPatterns` covers common credential formats). Fingerprints are computed before redaction, so redacted traces still replay.

### Replay and regression tests

- `replay.Run` runs your current code against a recorded trace. Each request is matched by fingerprint and answered from the recording; the first difference is reported as a divergence with field-level paths and values, in the run where it happened.
- After a divergence: stop (default), go live for the diverging run only, or ignore. `Ignore` patterns for known-irrelevant fields. Opaque children are answered from the recording instead of re-run.
- Verify mode executes selected tools and context providers during replay and compares their results with the recording.
- `agentflowtest.Cassette` and `Cassettes` turn recorded traces into `go test` regression tests that make no network calls.

### Fork

- `replay.Fork` re-runs a recorded trace to any step of any agent, applies overrides there (system prompt, model, params, disabled tools, an injected message, a child's task, a substituted outcome, stripped reasoning), and continues live. Runs the change doesn't reach are answered from the recording.
- Several samples, an optional baseline arm without the change, pass rates with 95% intervals, per-sample token budgets, and tool safety (destructive tools are denied unless allowed).
- Every sample is a trace with lineage, and replays like any other.
- `replay.Promote` turns a passing sample into a cassette, but only once the current code reproduces it without the fork's overrides, so the cassette fails if the fix is reverted.

### Inspection and CLI

- `agentflow` command: `runs`, `show` (run tree, anomalies marked), `diff` (tree-aware, normalizing call IDs and provider noise; `-fork` compares a fork's arms), `blame` (root causes of a failure, across agents and, in conversations, within the failing turn), `export -html` (one self-contained page; `-summary` for a smaller one to share), `import claude-code`, `hook claude-code`.
- `cli.Main` gives your own binary the same commands plus `replay`, `fork` and `promote` for your agents.
- `-json` on every inspection and replay command prints one report document, specified in `docs/spec/reports-v1.md` with a JSON Schema. Exit codes: 0 ok, 1 error, 2 usage, 3 diverged.

### External recording

- Claude Code sessions, with their sub-agents, import as trace trees: incrementally, idempotently, with credentials redacted by default, and kept current through Claude Code hooks. Each typed prompt is a turn. Imported traces are for reading: they can't be replayed or forked.

### Known limitations

- `export -html` of a very long session is still sizable without `-summary` (about 5 MB for a 23 MB transcript; 2.5 MB with it).
- Blame's shared-state links follow one declared write → read hop; chains aren't followed.
- In imported Claude Code traces, a background sub-agent is joined where its launching tool call completed, not where its result was delivered.
- Two model providers (Anthropic, OpenAI). Agents must be written in Go to be replayed or forked; other languages can produce and inspect traces through the published format.
