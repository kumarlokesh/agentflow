# agentflow CLI reports, version 1

This document specifies the JSON that agentflow commands print with `-json`. It is written for scripts and CI jobs that read those reports: a PR check that posts where a change diverged, a gate on a fork's pass rate, a dashboard of failures.

- **Status:** stable as of v0.1.0. Changes follow [§5 Versioning](#5-versioning).
- **Schema:** [`reports-v1.schema.json`](reports-v1.schema.json) (JSON Schema 2020-12). Objects it refers to from traces (origins, errors, usage, events) are defined in [`trace-v1.schema.json`](trace-v1.schema.json).
- **Reference implementation:** the Go package `github.com/kumarlokesh/agentflow/cli`. The agentflow command, and any program built with `cli.Main`, prints these reports.

The key words MUST, MUST NOT, SHOULD and MAY are used as in RFC 2119.

## 1. Output and exit codes

With `-json`, a command writes exactly one JSON object to stdout, followed by a newline, and nothing else to stdout. Messages for people (warnings, the text of an error) MAY go to stderr. `-json` can be given anywhere among a command's arguments.

The exit code is the same with and without `-json`:

| Exit | Meaning | Document |
|---|---|---|
| 0 | The command succeeded. | the command's report |
| 1 | The command failed. | `agentflow.error`, or the command's report when it has one for the failure (`promote` of a failing sample) |
| 2 | The command was misused: unknown command, bad flags or arguments. | `agentflow.error` |
| 3 | A replay diverged, a fork's treatment had failing or errored samples, or a promotion was refused because the code doesn't reproduce the sample. | the command's report |

A command that fails therefore still prints one parseable document. A reader SHOULD branch on the exit code, then on `report`.

## 2. The envelope

Every document starts with two fields:

| Field | Type | Meaning |
|---|---|---|
| `report` | string | The document type: `agentflow.runs`, `agentflow.show`, `agentflow.diff`, `agentflow.blame`, `agentflow.replay`, `agentflow.fork`, `agentflow.promote` or `agentflow.error`. |
| `v` | integer | The report version, `1` for this document. |

Arrays are never `null`: an empty list is `[]`. A field that can be absent is marked optional below. A field marked "or null" is always present.

Times are RFC 3339 strings. Trace and run IDs are the trace format's IDs ([trace spec §3](trace-v1.md#3-identifiers-and-paths)). Effect labels and run paths are as in the trace spec ([§10.1](trace-v1.md#10-fingerprints)): `llm#0`, `tool:toolu_01`, `spawn:/sql#0`, `/metrics#0/sql#0`.

## 3. Reports

### 3.1 `agentflow.runs`

From `runs`: the traces in the store, newest first.

| Field | Type | Meaning |
|---|---|---|
| `traces` | array | One entry per trace, for its root run. |
| `traces[].trace_id` | string | |
| `traces[].agent` | string | The root run's agent or workflow name. |
| `traces[].status` | string | `completed`, `failed`, `cancelled`, `max_steps`, `diverged`, or `incomplete` (no `run.finished` yet). |
| `traces[].origin` | origin or null | The root run's origin (trace spec §7). Null for a live trace recorded without one. |
| `traces[].started` | time | |
| `traces[].finished` | time or null | Null while incomplete. |

### 3.2 `agentflow.show`

From `show`: the run tree and the anomalies. It has no inputs, outputs or conversations, so it stays small for long traces; read those from the trace itself.

| Field | Type | Meaning |
|---|---|---|
| `trace_id` | string | |
| `origin` | origin or null | |
| `runs` | array | The runs, in path order (`/` first). With `-run <path>`, only that run. |
| `runs[].path`, `run_id`, `kind`, `agent`, `status` | | As in the trace. `kind` is `agent` or `workflow`. |
| `runs[].parent` | string or null | The parent's path; null for the root. |
| `runs[].error` | error or null | The run's error, if it ended with one. |
| `runs[].steps` | integer | Model steps. |
| `runs[].turns` | integer | Turns of the run's conversation; 1 for a single task (trace spec §6.2). |
| `runs[].usage` | usage | Tokens used by the run's own model calls. |
| `runs[].started`, `finished` | time; time or null | |
| `runs[].expectations` | array | `{seq, name, pass, detail?}`: the run's expectations (trace spec §6.6). |
| `runs[].effects` | array | The run's effects in order (below). |
| `runs[].events` | array, optional | With `-events`: the run's events, each as a trace event object. |
| `anomalies` | array | Every anomaly in the trace, in time order (§4.2). |

An effect is `{label, kind, name, step, seq, done}` plus optional fields:

| Field | Meaning |
|---|---|
| `label` | The effect's label. |
| `kind` | `llm`, `tool`, `effect` or `spawn`. |
| `name` | The model, tool, effect or child agent name. |
| `parent` (optional) | The enclosing tool call's label, for an effect nested in a tool. |
| `step`, `seq` | The model step it belongs to, and the seq of its start event. |
| `done` | Whether it has an outcome. |
| `child` (optional) | A spawn's child path. |
| `failure` (optional) | The error, if it failed. |
| `is_error`, `intercepted`, `override`, `replayed` (optional, true only) | A tool error result; an outcome made by an interceptor; an outcome set by a fork override; an outcome answered from a recording. |
| `turn` (optional) | The run's turn the effect started in, for a run with more than one. |

### 3.3 `agentflow.diff`

From `diff <a> <b>` and `diff -fork <group>`: how trace `b` differs from trace `a`, run by run. Tool calls are matched by step and position, not by call ID.

| Field | Type | Meaning |
|---|---|---|
| `a`, `b` | string | The traces compared. Empty when `fork.note` is set. |
| `identical` | boolean | No differences. |
| `runs` | array | Only the runs that differ, in path order: `{path, only_in?, entries}`. `only_in` is `a` or `b` for a run in one trace only. |
| `runs[].entries` | array | `{effect, what, diffs}`. `effect` is a normalized label (`tool@0.1` is the second tool call of step 0) or `run`. `what` is `request`, `outcome`, `only_in_a`, `only_in_b` or `output`. `diffs` are field diffs (§4.1). |
| `fork` | object, optional | With `-fork`: `{group, a, b, note?}`. `a` and `b` are `{arm, sample, pass}` or null. |

`diff -fork` compares, as `a`, the first failing baseline sample (or, without a baseline, the first failing treatment sample) with, as `b`, the first passing treatment sample. A sample passes when its root completed and no expectation failed. When there is no such pair, `a` and `b` are null and `note` says why. The exit code is still 0.

### 3.4 `agentflow.blame`

From `blame`: the anomalies that explain a symptom.

| Field | Type | Meaning |
|---|---|---|
| `trace_id` | string | |
| `symptom` | anomaly or null | What is explained. Null if nothing in the trace failed. |
| `root_causes` | array | `{anomaly, chain, shared_state?}`, in time order. `chain` is the hops from the root cause's run to the symptom's: `{from, to, effect, kind}`, with `kind` `joined` (a child's result into its parent), `task` (a parent's task into a child) or `shared_state` (a declared write read by another run; `shared_state` names the resource). |
| `consequences` | integer | Other anomalies upstream of the symptom, explained by the root causes. |
| `turn` | integer, optional | The symptom's turn, when its run has more than one. |
| `earlier_turns` | integer | Anomalies that would be upstream if causes could cross turns. By default, a cause must reach the symptom without leaving the turn it is in, within each run on its way; `-across-turns` lifts that and counts them in `root_causes` and `consequences` instead. |
| `anomalies` | array | Every anomaly in the trace. |

### 3.5 `agentflow.replay`

From `replay`: a replay against the current code.

| Field | Type | Meaning |
|---|---|---|
| `source_trace_id` | string | The trace replayed. |
| `trace_id` | string | The replay's own trace. |
| `status` | string | `identical` or `diverged`. |
| `divergences` | array | Divergences (§4.3), sorted by run path and seq; the first is the earliest. |
| `verified` | array | Effects executed and matched (`-verify`), e.g. `tool:list_orders(toolu_01)`, or prefixed with a run path for a child's. |
| `unverified` | array | Tools a `-verify` wildcard selected but that weren't run, because they aren't annotated read-only. |

### 3.6 `agentflow.fork`

From `fork`.

| Field | Type | Meaning |
|---|---|---|
| `group` | string | Shared by every sample; their origin's `group`. Pass it to `diff -fork`. |
| `source_trace_id` | string | |
| `at`, `actual_at` | point or null | The requested fork point, and the one used if it moved. A point is `{path, effect?, seq?}`. `at` is null when the fork was at the current code's first divergence. |
| `overrides` | array | As recorded in the samples' `origin.overrides`. |
| `treatment` | arm | The samples with the overrides. |
| `baseline` | arm or null | The samples without them (`-baseline`). |

An arm is:

| Field | Meaning |
|---|---|
| `name` | `treatment` or `baseline`. |
| `passed`, `failed`, `errored` | Sample counts. An errored sample couldn't run to a verdict (for example, it ran out of its token budget). |
| `pass_rate`, `low95`, `high95` | `passed / (passed + failed)`, with a Wilson 95% interval. |
| `samples` | `{index, trace_id, verdict, error?, reuse, divergences, assumptions, side_effects}`. `verdict` is `{pass, note?}`, or null when the sample errored, with `error` saying why. `reuse` counts what came from the recording: `runs_replayed`, `runs_live`, `runs_new`, `effects_replayed`, `effects_live`, `tokens_saved`. `divergences` are where runs went live. `assumptions` and `side_effects` are `{path, effect, tool}`: tool calls answered from the recording although a live tool may have changed shared state, and non-read-only tools that ran live. |

### 3.7 `agentflow.promote`

From `promote`: turning a fork sample into a regression test.

| Field | Type | Meaning |
|---|---|---|
| `sample_trace_id` | string | |
| `promoted` | boolean | Whether the cassette was written. |
| `output` | string, optional | The cassette file, when promoted. |
| `cassette_trace_id` | string, optional | The cassette's trace ID, when promoted. |
| `status` | string, optional | The strict replay of the sample against the current code, without the fork's overrides: `identical` or `diverged`. |
| `divergences` | array | Why it diverged: what the code must still change. |
| `verdict` | verdict or null | The sample's verdict, judged on the replay; null if the replay didn't get that far. |
| `verified`, `unverified` | array | As in `agentflow.replay`. |
| `cassette_options` | array | The `agentflowtest` options that match the promotion, in Go syntax, e.g. `agentflowtest.Verify("tool:*")`. |
| `error` | string, optional | Why the sample wasn't promoted. |

Exit codes: 0 promoted; 3 the replay diverged; 1 any other refusal (not a fork sample, the sample didn't pass).

### 3.8 `agentflow.error`

| Field | Type | Meaning |
|---|---|---|
| `exit` | integer | The exit code, 1 or 2. |
| `error` | string | The message. |

## 4. Shared objects

### 4.1 Field diff

`{path, op, recorded?, current?, text_diff?}`. `path` names the field, with semantic keys: `system[0].text`, `tools{search}.input_schema`, `messages[3].blocks[0].text`. `op` is `added`, `removed` or `changed`. `recorded` and `current` are the JSON values on each side (absent for `added` and `removed` respectively), never shortened. `text_diff` is a line diff when both sides are long or multi-line strings.

In `diff`, `recorded` is trace `a`'s value and `current` is trace `b`'s.

### 4.2 Anomaly

`{kind, path, seq, time, effect?, summary}`. `kind` is `failure` (an effect failed), `denial` (an effect was denied, or over a limit), `error_result` (a tool returned an error result), `divergence`, `expectation` (an expectation failed) or `run_failed` (a run ended failed, max_steps or diverged). `path` and `seq` locate the event that records it.

### 4.3 Divergence

`{kind, path, effect, step, seq, source_seq, diffs, summary}`. `kind` is `request_mismatch`, `unexpected_effect`, `missing_effect`, `output_mismatch` or `outcome_mismatch`. `seq` is in the new trace and `source_seq` in the recording (0 when not applicable). `diffs` are field diffs, with `recorded` from the recording and `current` from the current code. `summary` is the human-readable report.

## 5. Versioning

- Adding a report type, an optional field, or a value to an enumeration is an additive change and keeps `v`. Readers MUST ignore fields they don't know.
- Removing or renaming a field, changing its type or meaning, or making an optional field required is a breaking change: `v` is incremented, and this document is copied to a new version.
- The schema allows unknown fields. The conformance suite validates everything the reference implementation writes in a strict mode that forbids them.
