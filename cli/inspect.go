package cli

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"sort"
	"strings"
	"text/tabwriter"
	"time"

	"github.com/kumarlokesh/agentflow/inspect"
	"github.com/kumarlokesh/agentflow/llm"
	"github.com/kumarlokesh/agentflow/trace"
)

func (c *env) runs(ctx context.Context, args []string) error {
	fs := flag.NewFlagSet("runs", flag.ContinueOnError)
	all := fs.Bool("all", false, "include replay and fork traces")
	n := fs.Int("n", 20, "maximum traces to list")
	c.jsonFlag(fs)
	if _, err := parse(fs, args, 0, "runs [-all] [-n N] [-json]"); err != nil {
		return err
	}
	s, err := c.open()
	if err != nil {
		return err
	}
	f := trace.RunFilter{RootsOnly: true, Limit: *n}
	if !*all {
		f.Origins = []trace.OriginKind{trace.OriginLive}
	}
	var runs []trace.RunInfo
	for info, err := range s.Runs(ctx, f) {
		if err != nil {
			return err
		}
		runs = append(runs, info)
	}
	if c.json {
		doc := runsReport{envelope: newEnvelope("runs"), Traces: []runsEntry{}}
		for _, r := range runs {
			doc.Traces = append(doc.Traces, runsEntry{TraceID: r.TraceID, Agent: r.Agent, Status: r.Status,
				Origin: r.Origin, Started: r.Started, Finished: timePtr(r.Finished)})
		}
		return c.emit(doc)
	}
	if len(runs) == 0 {
		_, err := fmt.Fprintln(c.out, "No traces found.")
		return err
	}
	tw := tabwriter.NewWriter(c.out, 0, 4, 2, ' ', 0)
	p := &printer{w: tw}
	p.printf("TRACE\tAGENT\tSTATUS\tORIGIN\tSTARTED\n")
	for _, r := range runs {
		origin := string(trace.OriginLive)
		if r.Origin != nil {
			origin = string(r.Origin.Kind)
			if r.Origin.SourceTraceID != "" {
				origin += " of " + shortID(r.Origin.SourceTraceID)
			}
		}
		p.printf("%s\t%s\t%s\t%s\t%s\n", r.TraceID, r.Agent, r.Status, origin, r.Started.Local().Format(time.DateTime))
	}
	if p.err != nil {
		return p.err
	}
	return tw.Flush()
}

func (c *env) show(ctx context.Context, args []string) error {
	fs := flag.NewFlagSet("show", flag.ContinueOnError)
	events := fs.Bool("events", false, "list every event instead of the run tree")
	only := fs.String("run", "", "only the run at this path (with -events or -json)")
	c.jsonFlag(fs)
	pos, err := parse(fs, args, 1, "show <id> [-events] [-run path] [-json]")
	if err != nil {
		return err
	}
	s, traceID, err := c.resolve(ctx, pos[0])
	if err != nil {
		return err
	}
	t, err := inspect.Load(ctx, s, traceID)
	if err != nil {
		return err
	}
	if c.json {
		return c.showJSON(t, *only, *events)
	}
	if !*events {
		return inspect.RenderTree(c.out, t)
	}
	p := &printer{w: c.out}
	p.printf("trace %s\n", traceID)
	found := false
	for _, r := range t.Runs {
		if *only != "" && r.Path != *only {
			continue
		}
		found = true
		p.printf("\nrun %s  %s  agent=%s  status=%s\n", r.Path, r.RunID, r.Agent, r.Status)
		for _, e := range r.Events {
			p.printf("  %4d  %-21s %s\n", e.Seq, e.Kind(), describe(e))
		}
	}
	if !found {
		return fmt.Errorf("no run at %s", *only)
	}
	return p.err
}

func (c *env) diff(ctx context.Context, args []string) error {
	fs := flag.NewFlagSet("diff", flag.ContinueOnError)
	exact := fs.Bool("exact", false, "compare call IDs, reasoning, provider extensions and usage too")
	group := fs.String("fork", "", "compare the first failing and first passing samples of this fork group")
	c.jsonFlag(fs)
	synopsis := "diff <id-a> <id-b> [-exact] [-json]  or  diff -fork <group> [-exact] [-json]"
	var a, b string
	var s trace.Store
	var fk *diffFork
	if pos, err := parse(fs, args, -1, synopsis); err != nil {
		return err
	} else if *group != "" {
		if len(pos) != 0 {
			return usageErr("usage: %s", synopsis)
		}
		if s, a, b, fk, err = c.forkPair(ctx, *group); err != nil {
			return err
		}
		if fk.Note != "" {
			if c.json {
				return c.emit(diffReport{envelope: newEnvelope("diff"), Identical: true, Runs: []inspect.RunDiff{}, Fork: fk})
			}
			_, err := fmt.Fprintln(c.out, fk.Note)
			return err
		}
	} else {
		if len(pos) != 2 {
			return usageErr("usage: %s", synopsis)
		}
		if s, a, err = c.resolve(ctx, pos[0]); err != nil {
			return err
		}
		if _, b, err = c.resolve(ctx, pos[1]); err != nil {
			return err
		}
	}
	d, err := inspect.Diff(ctx, s, a, b, inspect.DiffOptions{Exact: *exact})
	if err != nil {
		return err
	}
	if c.json {
		return c.emit(diffReport{envelope: newEnvelope("diff"), A: a, B: b, Identical: d.Identical(), Runs: treeDiffRuns(d.Runs), Fork: fk})
	}
	p := &printer{w: c.out}
	if fk != nil {
		p.printf("fork %s: a = %s sample %d (%s), b = %s sample %d (%s)\n", shortID(fk.Group),
			fk.A.Arm, fk.A.Sample, passFail(fk.A.Pass), fk.B.Arm, fk.B.Sample, passFail(fk.B.Pass))
	}
	p.printf("%s\n", d.String())
	return p.err
}

func passFail(pass bool) string {
	if pass {
		return "pass"
	}
	return "fail"
}

func (c *env) blame(ctx context.Context, args []string) error {
	fs := flag.NewFlagSet("blame", flag.ContinueOnError)
	at := fs.String("at", "", "the symptom: a run path, or <path>@<seq> (default: the root's failure)")
	across := fs.Bool("across-turns", false, "let causes cross turns of a conversation (by default a symptom is explained from its own turn)")
	c.jsonFlag(fs)
	pos, err := parse(fs, args, 1, "blame <id> [-at path[@seq]] [-across-turns] [-json]")
	if err != nil {
		return err
	}
	s, traceID, err := c.resolve(ctx, pos[0])
	if err != nil {
		return err
	}
	t, err := inspect.Load(ctx, s, traceID)
	if err != nil {
		return err
	}
	b, err := inspect.Blame(t, inspect.BlameOptions{At: *at, AcrossTurns: *across})
	if err != nil {
		return err
	}
	if c.json {
		return c.emit(blameReport{envelope: newEnvelope("blame"), TraceID: traceID, BlameResult: blameResult(b)})
	}
	_, err = fmt.Fprintln(c.out, b.String())
	return err
}

func (c *env) showJSON(t *inspect.Trace, only string, events bool) error {
	doc := showReport{envelope: newEnvelope("show"), TraceID: t.ID, Origin: t.Origin, Runs: []showRun{}, Anomalies: nonNil(t.Anomalies)}
	for _, r := range t.Runs {
		if only != "" && r.Path != only {
			continue
		}
		sr := showRun{Path: r.Path, RunID: r.RunID, Kind: r.Kind, Agent: r.Agent, Status: r.Status, Error: r.Error,
			Steps: r.Steps, Turns: len(r.Turns), Usage: r.Usage, Started: r.Started, Finished: timePtr(r.Finished),
			Expectations: nonNil(r.Expectations), Effects: []showEffect{}}
		if r.ParentPath != "" {
			parent := r.ParentPath
			sr.Parent = &parent
		}
		for _, e := range r.Effects {
			sr.Effects = append(sr.Effects, showEffect{Label: e.Label, Kind: e.Kind, Name: e.Name, Parent: e.Parent, Step: e.Step,
				Seq: e.Seq, Done: e.Done, Child: e.Child, Failure: e.Failure, IsError: e.IsError,
				Intercepted: e.Intercepted, Override: e.Override, Replayed: e.Replayed, Turn: e.Turn})
		}
		if events {
			sr.Events = []json.RawMessage{}
			for _, e := range r.Events {
				line, err := trace.EncodeEvent(e, trace.EncodeOptions{})
				if err != nil {
					return err
				}
				sr.Events = append(sr.Events, line)
			}
		}
		doc.Runs = append(doc.Runs, sr)
	}
	if only != "" && len(doc.Runs) == 0 {
		return fmt.Errorf("no run at %s", only)
	}
	return c.emit(doc)
}

func (c *env) export(ctx context.Context, args []string) error {
	fs := flag.NewFlagSet("export", flag.ContinueOnError)
	out := fs.String("o", "", "output file (default: stdout)")
	html := fs.Bool("html", false, "write one self-contained HTML page (with the blame result) instead of a bundle")
	summary := fs.Bool("summary", false, "with -html: a smaller page to share; cuts long values (see -max-string) and leaves out conversations")
	maxString := fs.Int("max-string", inspect.DefaultMaxString, "with -html: cut longer strings to this many bytes; 0 for no cap (-summary: 2048)")
	pos, err := parse(fs, args, 1, "export <id> [-html [-summary] [-max-string n]] [-o file]")
	if err != nil {
		return err
	}
	s, traceID, err := c.resolve(ctx, pos[0])
	if err != nil {
		return err
	}
	w := c.out
	if *out != "" {
		f, err := os.OpenFile(*out, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o600)
		if err != nil {
			return err
		}
		defer func() { _ = f.Close() }()
		w = f
	}
	if !*html {
		return trace.Export(ctx, w, s, traceID, trace.BundleOptions{})
	}
	t, err := inspect.Load(ctx, s, traceID)
	if err != nil {
		return err
	}
	b, err := inspect.Blame(t, inspect.BlameOptions{})
	if err != nil {
		return err
	}
	opts := inspect.HTMLOptions{Blame: b, Summary: *summary, MaxString: *maxString}
	if *summary && !flagSet(fs, "max-string") {
		opts.MaxString = inspect.SummaryMaxString
	}
	if opts.MaxString == 0 {
		opts.MaxString = -1 // no cap
	}
	return inspect.WriteHTML(w, t, opts)
}

// flagSet reports whether the flag name was given on the command line.
func flagSet(fs *flag.FlagSet, name string) bool {
	set := false
	fs.Visit(func(f *flag.Flag) { set = set || f.Name == name })
	return set
}

// describe summarizes an event on one line.
func describe(e trace.Event) string {
	switch b := e.Body.(type) {
	case *trace.RunStarted:
		s := fmt.Sprintf("task=%q", preview(llm.TextOf(b.Task)))
		if b.Origin != nil && b.Origin.Kind != trace.OriginLive {
			s += fmt.Sprintf(" origin=%s of %s", b.Origin.Kind, shortID(b.Origin.SourceTraceID))
		}
		return s
	case *trace.RunFinished:
		s := fmt.Sprintf("status=%s steps=%d tokens=%d/%d", b.Status, b.Steps, b.Usage.InputTokens, b.Usage.OutputTokens)
		if b.Error != nil {
			s += " error=" + preview(b.Error.Message)
		}
		return s
	case *trace.MessageAppended:
		if b.SourceSeq != nil {
			return fmt.Sprintf("assistant message from seq %d", *b.SourceSeq)
		}
		s := fmt.Sprintf("%s %q", b.Message.Role, preview(blocksText(b.Message.Blocks)))
		if b.Turn > 0 {
			s = fmt.Sprintf("── turn %d ── %s", b.Turn, s)
		}
		return s
	case *trace.LLMStarted:
		return fmt.Sprintf("step=%d messages=%d ephemeral=%d", b.Step, b.Context.Messages, len(b.Ephemeral))
	case *trace.LLMCompleted:
		return fmt.Sprintf("stop=%s tokens=%d/%d %q", b.StopReason, b.Usage.InputTokens, b.Usage.OutputTokens, preview(blocksText(b.Message.Blocks)))
	case *trace.LLMFailed:
		return fmt.Sprintf("%s: %s", b.Error.Code, preview(b.Error.Message))
	case *trace.ToolStarted:
		return fmt.Sprintf("%s(%s) %s", b.Tool, b.CallID, preview(string(b.Input)))
	case *trace.ToolCompleted:
		s := fmt.Sprintf("%s %q", b.CallID, preview(llm.TextOf(b.Content)))
		if b.IsError {
			s += " (error result)"
		}
		return s
	case *trace.ToolFailed:
		return fmt.Sprintf("%s %s: %s", b.CallID, b.Error.Code, preview(b.Error.Message))
	case *trace.EffectStarted:
		return fmt.Sprintf("%s %s", b.Name, preview(string(b.Input)))
	case *trace.EffectCompleted:
		return fmt.Sprintf("%s %s", b.Name, preview(string(b.Output)))
	case *trace.EffectFailed:
		return fmt.Sprintf("%s %s: %s", b.Name, b.Error.Code, preview(b.Error.Message))
	case *trace.RunSpawned:
		return fmt.Sprintf("%s %s task=%q", b.Path, b.Agent, preview(llm.TextOf(b.Task)))
	case *trace.RunJoined:
		s := fmt.Sprintf("status=%s tokens=%d/%d %q", b.Status, b.Usage.InputTokens, b.Usage.OutputTokens, preview(llm.TextOf(b.Output)))
		if b.Error != nil {
			s += fmt.Sprintf(" error=%s: %s", b.Error.Code, preview(b.Error.Message))
		}
		if b.Intercepted {
			s += " (intercepted)"
		}
		return s
	case *trace.RunModeChanged:
		return fmt.Sprintf("now %s (%s)", b.Mode, b.Reason)
	case *trace.ConfigChanged:
		raw, _ := json.Marshal(b)
		return preview(string(raw))
	case *trace.ConversationReplaced:
		return fmt.Sprintf("%d messages", len(b.Messages))
	case *trace.Annotation:
		return fmt.Sprintf("%s=%s", b.Key, preview(string(b.Value)))
	}
	raw, _ := json.Marshal(e.Body)
	return preview(string(raw))
}

func blocksText(bs llm.Blocks) string {
	var parts []string
	for _, b := range bs {
		switch v := b.(type) {
		case llm.Text:
			parts = append(parts, v.Text)
		case llm.ToolUse:
			parts = append(parts, fmt.Sprintf("[call %s]", v.Name))
		case llm.ToolResult:
			parts = append(parts, fmt.Sprintf("[result %s: %s]", v.CallID, llm.TextOf(v.Content)))
		case llm.Reasoning:
			parts = append(parts, "[reasoning]")
		default:
			parts = append(parts, "["+string(b.BlockType())+"]")
		}
	}
	return strings.Join(parts, " ")
}

func preview(s string) string {
	s = strings.Join(strings.Fields(s), " ")
	if len(s) > 80 {
		return s[:77] + "..."
	}
	return s
}

func shortID(id string) string {
	if len(id) > 13 {
		return id[:13]
	}
	return id
}

// forkPair finds the fork group that id names (a unique prefix or suffix)
// and picks the samples diff -fork compares: a is the first failing
// baseline sample (or, without one, the first failing treatment sample),
// b the first passing treatment sample. A sample passes as the default
// fork verdict judges: it completed and no expectation failed. If there is
// no such pair, the returned diffFork has a Note and no traces.
func (c *env) forkPair(ctx context.Context, id string) (trace.Store, string, string, *diffFork, error) {
	s, err := c.open()
	if err != nil {
		return nil, "", "", nil, err
	}
	if len(id) < 6 {
		return nil, "", "", nil, usageErr("fork group %q is too short (use at least 6 characters)", id)
	}
	type sample struct {
		traceID, arm string
		index        int
	}
	groups := map[string][]sample{}
	for r, err := range s.Runs(ctx, trace.RunFilter{RootsOnly: true, Origins: []trace.OriginKind{trace.OriginFork}}) {
		if err != nil {
			return nil, "", "", nil, err
		}
		o := r.Origin
		if o == nil || o.Group == "" || o.Sample == nil {
			continue
		}
		if strings.HasPrefix(o.Group, id) || strings.HasSuffix(o.Group, id) {
			groups[o.Group] = append(groups[o.Group], sample{r.TraceID, o.Arm, *o.Sample})
		}
	}
	if len(groups) != 1 {
		if len(groups) == 0 {
			return nil, "", "", nil, fmt.Errorf("no fork group matches %q", id)
		}
		var ids []string
		for g := range groups {
			ids = append(ids, g)
		}
		sort.Strings(ids)
		return nil, "", "", nil, fmt.Errorf("%q is ambiguous; it matches fork groups:\n  %s", id, strings.Join(ids, "\n  "))
	}
	var group string
	var samples []sample
	for g, ss := range groups {
		group, samples = g, ss
	}
	sort.Slice(samples, func(i, j int) bool {
		if samples[i].arm != samples[j].arm {
			return samples[i].arm == "treatment"
		}
		return samples[i].index < samples[j].index
	})
	fk := &diffFork{Group: group}
	var failingBaseline, failingTreatment *sampleRef
	var aID, bID, ftID string
	for _, smp := range samples {
		t, err := inspect.Load(ctx, s, smp.traceID)
		if err != nil {
			return nil, "", "", nil, err
		}
		ref := &sampleRef{Arm: smp.arm, Sample: smp.index, Pass: passes(t)}
		switch {
		case ref.Pass && smp.arm == "treatment" && fk.B == nil:
			fk.B, bID = ref, smp.traceID
		case !ref.Pass && smp.arm == "baseline" && failingBaseline == nil:
			failingBaseline, aID = ref, smp.traceID
		case !ref.Pass && smp.arm == "treatment" && failingTreatment == nil:
			failingTreatment, ftID = ref, smp.traceID
		}
	}
	fk.A = failingBaseline
	if fk.A == nil {
		fk.A, aID = failingTreatment, ftID
	}
	switch {
	case fk.B == nil:
		fk.A, fk.B, fk.Note = nil, nil, "no treatment sample passed: nothing to compare a failure with"
	case fk.A == nil:
		fk.A, fk.B, fk.Note = nil, nil, "every sample passed: nothing to compare"
	}
	return s, aID, bID, fk, nil
}

// passes is the default fork verdict, judged on a recorded sample: the
// root completed and no expectation failed.
func passes(t *inspect.Trace) bool {
	if t.Root == nil || t.Root.Status != trace.StatusCompleted {
		return false
	}
	for _, r := range t.Runs {
		for _, x := range r.Expectations {
			if !x.Pass {
				return false
			}
		}
	}
	return true
}
