package cli

import (
	"encoding/json"
	"time"

	"github.com/kumarlokesh/agentflow/inspect"
	"github.com/kumarlokesh/agentflow/llm"
	"github.com/kumarlokesh/agentflow/replay"
	"github.com/kumarlokesh/agentflow/trace"
)

// ReportVersion is the version of the -json report schema
// (docs/spec/reports-v1.md).
const ReportVersion = 1

// The documents -json writes. Each is one JSON object with the envelope's
// fields first. Slices are never null.

type envelope struct {
	Report string `json:"report"`
	V      int    `json:"v"`
}

func newEnvelope(report string) envelope {
	return envelope{Report: "agentflow." + report, V: ReportVersion}
}

type errorReport struct {
	envelope
	Exit  int    `json:"exit"`
	Error string `json:"error"`
}

type runsReport struct {
	envelope
	Traces []runsEntry `json:"traces"`
}

type runsEntry struct {
	TraceID  string          `json:"trace_id"`
	Agent    string          `json:"agent"`
	Status   trace.RunStatus `json:"status"`
	Origin   *trace.Origin   `json:"origin"`
	Started  time.Time       `json:"started"`
	Finished *time.Time      `json:"finished"`
}

type showReport struct {
	envelope
	TraceID   string             `json:"trace_id"`
	Origin    *trace.Origin      `json:"origin"`
	Runs      []showRun          `json:"runs"`
	Anomalies []*inspect.Anomaly `json:"anomalies"`
}

type showRun struct {
	Path         string                  `json:"path"`
	Parent       *string                 `json:"parent"`
	RunID        string                  `json:"run_id"`
	Kind         trace.RunKind           `json:"kind"`
	Agent        string                  `json:"agent"`
	Status       trace.RunStatus         `json:"status"`
	Error        *trace.Error            `json:"error"`
	Steps        int                     `json:"steps"`
	Turns        int                     `json:"turns"`
	Usage        llm.Usage               `json:"usage"`
	Started      time.Time               `json:"started"`
	Finished     *time.Time              `json:"finished"`
	Expectations []inspect.ExpectationAt `json:"expectations"`
	Effects      []showEffect            `json:"effects"`
	// Events is set with -events: the run's events in the trace format.
	Events []json.RawMessage `json:"events,omitempty"`
}

type showEffect struct {
	Label       string       `json:"label"`
	Kind        string       `json:"kind"`
	Name        string       `json:"name"`
	Parent      string       `json:"parent,omitempty"`
	Step        int          `json:"step"`
	Seq         uint64       `json:"seq"`
	Done        bool         `json:"done"`
	Child       string       `json:"child,omitempty"`
	Failure     *trace.Error `json:"failure,omitempty"`
	IsError     bool         `json:"is_error,omitempty"`
	Intercepted bool         `json:"intercepted,omitempty"`
	Override    bool         `json:"override,omitempty"`
	Replayed    bool         `json:"replayed,omitempty"`
	Turn        int          `json:"turn,omitempty"`
}

type diffReport struct {
	envelope
	A         string            `json:"a"`
	B         string            `json:"b"`
	Identical bool              `json:"identical"`
	Runs      []inspect.RunDiff `json:"runs"`
	Fork      *diffFork         `json:"fork,omitempty"`
}

// diffFork says which samples diff -fork compared.
type diffFork struct {
	Group string     `json:"group"`
	A     *sampleRef `json:"a"`
	B     *sampleRef `json:"b"`
	Note  string     `json:"note,omitempty"`
}

type sampleRef struct {
	Arm    string `json:"arm"`
	Sample int    `json:"sample"`
	Pass   bool   `json:"pass"`
}

type blameReport struct {
	envelope
	TraceID string `json:"trace_id"`
	*inspect.BlameResult
}

type replayReport struct {
	envelope
	SourceTraceID string              `json:"source_trace_id"`
	TraceID       string              `json:"trace_id"`
	Status        replay.Status       `json:"status"`
	Divergences   []replay.Divergence `json:"divergences"`
	Verified      []string            `json:"verified"`
	Unverified    []string            `json:"unverified"`
}

type forkReport struct {
	envelope
	Group         string          `json:"group"`
	SourceTraceID string          `json:"source_trace_id"`
	At            *replay.Point   `json:"at"`
	ActualAt      *replay.Point   `json:"actual_at"`
	Overrides     json.RawMessage `json:"overrides"`
	Treatment     forkArm         `json:"treatment"`
	Baseline      *forkArm        `json:"baseline"`
}

type forkArm struct {
	Name     string       `json:"name"`
	Passed   int          `json:"passed"`
	Failed   int          `json:"failed"`
	Errored  int          `json:"errored"`
	PassRate float64      `json:"pass_rate"`
	Low95    float64      `json:"low95"`
	High95   float64      `json:"high95"`
	Samples  []forkSample `json:"samples"`
}

type forkSample struct {
	Index       int                 `json:"index"`
	TraceID     string              `json:"trace_id"`
	Verdict     *replay.Verdict     `json:"verdict"`
	Error       string              `json:"error,omitempty"`
	Reuse       replay.ReuseStats   `json:"reuse"`
	Divergences []replay.Divergence `json:"divergences"`
	Assumptions []replay.Assumption `json:"assumptions"`
	SideEffects []replay.SideEffect `json:"side_effects"`
}

type promoteReport struct {
	envelope
	SampleTraceID   string              `json:"sample_trace_id"`
	Promoted        bool                `json:"promoted"`
	Output          string              `json:"output,omitempty"`
	CassetteTraceID string              `json:"cassette_trace_id,omitempty"`
	Status          replay.Status       `json:"status,omitempty"`
	Divergences     []replay.Divergence `json:"divergences"`
	Verdict         *replay.Verdict     `json:"verdict"`
	Verified        []string            `json:"verified"`
	Unverified      []string            `json:"unverified"`
	// CassetteOptions are the agentflowtest options matching the
	// promotion, in Go syntax.
	CassetteOptions []string `json:"cassette_options"`
	Error           string   `json:"error,omitempty"`
}

// nonNil returns s, or an empty slice for nil, so documents never have
// null arrays.
func nonNil[T any](s []T) []T {
	if s == nil {
		return []T{}
	}
	return s
}

func divergences(ds []replay.Divergence) []replay.Divergence {
	out := make([]replay.Divergence, len(ds))
	for i, d := range ds {
		d.Diffs = nonNil(d.Diffs)
		out[i] = d
	}
	return out
}

func treeDiffRuns(rs []inspect.RunDiff) []inspect.RunDiff {
	out := make([]inspect.RunDiff, len(rs))
	for i, r := range rs {
		r.Entries = nonNil(r.Entries)
		for j := range r.Entries {
			r.Entries[j].Diffs = nonNil(r.Entries[j].Diffs)
		}
		out[i] = r
	}
	return out
}

func blameResult(b *inspect.BlameResult) *inspect.BlameResult {
	c := *b
	c.RootCauses = nonNil(c.RootCauses)
	for i := range c.RootCauses {
		c.RootCauses[i].Chain = nonNil(c.RootCauses[i].Chain)
	}
	c.Anomalies = nonNil(c.Anomalies)
	return &c
}

func timePtr(t time.Time) *time.Time {
	if t.IsZero() {
		return nil
	}
	return &t
}
