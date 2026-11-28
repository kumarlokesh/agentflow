package replay

import (
	"bytes"
	"context"
	"errors"
	"fmt"

	"github.com/kumarlokesh/agentflow"
	"github.com/kumarlokesh/agentflow/trace"
	"github.com/kumarlokesh/agentflow/trace/memstore"
)

// ErrNotForkSample is returned by Promote for a trace that isn't a fork
// sample.
var ErrNotForkSample = errors.New("replay: not a fork sample")

// ErrSampleFailed is returned by Promote for a sample whose verdict is not
// a pass.
var ErrSampleFailed = errors.New("replay: the sample didn't pass")

// PromoteOptions configure Promote. Verify, Ignore, Opaque and
// Interceptors mean what they mean in Options; pass the ones the cassette
// test will use.
type PromoteOptions struct {
	Verify       []string
	Ignore       []string
	Opaque       []string
	Interceptors []agentflow.Interceptor
	// Check decides whether the sample passed, as ForkOptions.Check does
	// (pass the same function). It sees the strict replay of the sample,
	// which reproduces the sample exactly. Default: the run completed and
	// no expectation failed.
	Check func(*agentflow.RunResult) Verdict
	// Force promotes the sample whatever its verdict.
	Force bool
}

// PromoteResult reports a promotion.
type PromoteResult struct {
	SampleTraceID string
	// Replay is the strict replay of the sample against the current code,
	// with the fork's overrides not re-applied.
	Replay *Result
	// Verdict is the sample's verdict, judged on the replay; zero if the
	// replay diverged.
	Verdict Verdict
	// Bundle is the cassette: the replay's trace, as a bundle. It is set
	// only when the sample was promoted.
	Bundle []byte
}

// Promote turns a passing fork sample into a regression test for the code
// that fixed it.
//
// It strict-replays the sample against e, the current code, without
// re-applying the fork's overrides. That succeeds only once the code
// reproduces what the overrides did: if it doesn't yet, Promote returns an
// error wrapping a *DivergenceError that says what still differs, at the
// fork point. When the replay is identical and the sample passed, the
// replay's trace becomes the cassette: it has no fork lineage, so as an
// agentflowtest.Cassette it fails if the fix is reverted.
//
// The replay is recorded in memory; src is only read.
func Promote(ctx context.Context, e agentflow.Entrypoint, src trace.Store, sampleTraceID string, opts PromoteOptions) (*PromoteResult, error) {
	runs, err := sourceRuns(ctx, src, sampleTraceID)
	if err != nil {
		return nil, err
	}
	if o := runs["/"].Origin; o == nil || o.Kind != trace.OriginFork {
		kind := trace.OriginLive
		if o != nil {
			kind = o.Kind
		}
		return nil, fmt.Errorf("%w: trace %s is a %s trace", ErrNotForkSample, sampleTraceID, kind)
	}
	dest := memstore.New()
	res, err := Run(ctx, e, src, sampleTraceID, Options{
		Verify: opts.Verify, Ignore: opts.Ignore, Opaque: opts.Opaque, Interceptors: opts.Interceptors,
		SkipForkOverrides: true, Dest: dest,
	})
	out := &PromoteResult{SampleTraceID: sampleTraceID, Replay: res}
	if err != nil {
		return out, err
	}
	if res.Status != Identical || res.Run == nil {
		return out, fmt.Errorf("replay: the replay of %s was %s", sampleTraceID, res.Status)
	}
	if opts.Check != nil {
		out.Verdict = opts.Check(res.Run)
	} else if out.Verdict, err = defaultVerdict(ctx, res.Run); err != nil {
		return out, err
	}
	if !out.Verdict.Pass && !opts.Force {
		note := out.Verdict.Note
		if note == "" {
			note = "the check failed"
		}
		return out, fmt.Errorf("%w: %s", ErrSampleFailed, note)
	}
	var buf bytes.Buffer
	if err := trace.Export(ctx, &buf, dest, res.TraceID, trace.BundleOptions{}); err != nil {
		return out, err
	}
	out.Bundle = buf.Bytes()
	return out, nil
}
