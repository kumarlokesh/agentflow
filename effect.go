package agentflow

import (
	"context"
	"encoding/json"
	"sync/atomic"

	"github.com/kumarlokesh/agentflow/llm"
	"github.com/kumarlokesh/agentflow/trace"
)

// EffectKind is the kind of an effect: an interaction with the
// nondeterministic world.
type EffectKind string

const (
	EffectLLM    EffectKind = "llm"
	EffectTool   EffectKind = "tool"
	EffectCustom EffectKind = "custom"
	// EffectSpawn starts a child run (Spawn, SpawnAll, a delegate tool).
	EffectSpawn EffectKind = "spawn"
)

// Mode says whether a run's effects are answered from a recording (replay)
// or by the real world (live).
type Mode string

const (
	ModeLive   Mode = "live"
	ModeReplay Mode = "replay"
)

// Call is one effect passing through the interceptor chain. Interceptors
// must treat it as read-only.
type Call struct {
	Kind EffectKind
	// Name is the model name (llm), tool name (tool), effect name (custom),
	// or the child's agent name (spawn).
	Name string
	// Request is *llm.Request, *ToolCall, *CustomCall, or *SpawnCall.
	Request     any
	Fingerprint string
	Meta        CallMeta

	// reached is set when the call passes the user interceptors; if it
	// never does, an interceptor produced the outcome.
	reached atomic.Bool
	// patched is an outcome a Patch substituted: the call isn't executed.
	patched *Outcome
}

// CallMeta locates a call within its trace.
type CallMeta struct {
	TraceID string
	RunID   string
	Path    string
	// Seq is the seq of the call's *.started event. It is zero for effects
	// nested in a parallel batch, whose events are written when the batch
	// completes.
	Seq    uint64
	Step   int
	CallID string // tool calls
	// Key identifies the call for replay matching: "llm#0", "tool:toolu_01",
	// "effect:clock.now#0", "spawn:/researcher#0", or a scoped key such as
	// "tool:toolu_01/effect:clock.now#0" for nested effects.
	Key string
	// Label is a human-readable name, e.g. "tool:calculator(toolu_01)".
	Label string
	// Nested is true for effects started inside a tool call.
	Nested bool
	// Mode is the run's mode when the call started.
	Mode Mode
	// Verify is set during replay for a matched call that is executed for
	// real and compared with the recording instead of being answered from
	// it (replay.Options.Verify).
	Verify bool
	// Transparent is set during replay for a matched spawn or delegate tool
	// call that runs instead of being answered from the recording: its
	// child run is replayed against its own recording and reports its own
	// divergences, so the call's outcome isn't compared.
	Transparent bool
}

// ToolCall is the request of a tool effect.
type ToolCall struct {
	CallID string
	Name   string
	Input  json.RawMessage
	// Annotations are the tool's spec annotations (nil if the tool is
	// unknown or has none). They are not part of the request sent anywhere.
	Annotations *llm.ToolAnnotations
	// Delegate is, for a delegate tool (see Delegate), the name of the agent
	// it starts.
	Delegate string
	// Accesses are the shared resources the call declared it touches (see
	// AccessDeclarer); nil if unknown.
	Accesses *[]trace.Access
}

// CustomCall is the request of a custom effect (see Do).
type CustomCall struct {
	Name  string
	Input json.RawMessage
	fn    func(ctx context.Context) (any, error)
	conv  []llm.Message
}

// Conversation returns, for a context provider's call, the conversation the
// provider receives (its recorded input holds only a fingerprint of it). It
// is nil for other custom effects.
func (c *CustomCall) Conversation() []llm.Message { return c.conv }

// Outcome is what an effect produced. Response is *llm.Response (llm),
// ToolOutput (tool), json.RawMessage (custom), or the child's *RunResult
// (spawn). Failure is set instead
// for a failure that is recorded and replayed: a rate-limited model, a tool
// timeout, a policy denial.
type Outcome struct {
	Response any
	Failure  *trace.Error
}

// Fail returns an Outcome carrying a recordable failure.
func Fail(code, message string) *Outcome {
	return &Outcome{Failure: &trace.Error{Code: code, Message: message}}
}

// Invoker calls the rest of the chain.
type Invoker func(ctx context.Context, call *Call) (*Outcome, error)

// Interceptor sees every effect. It may allow (call next),
// deny or otherwise fail the call (return an Outcome with Failure), delay,
// or observe, but must not modify the request. A non-nil error aborts the
// run; use it only for failures of the runtime itself.
//
// Interceptors run in live and replay mode alike, so they must be
// deterministic given the trace so far, or check call.Meta.Mode. Calls in
// one parallel tool batch go through the chain concurrently; an interceptor
// whose decisions depend on their order needs MaxParallelTools = 1.
type Interceptor interface {
	Intercept(ctx context.Context, call *Call, next Invoker) (*Outcome, error)
}

// InterceptorFunc adapts a function to Interceptor.
type InterceptorFunc func(ctx context.Context, call *Call, next Invoker) (*Outcome, error)

// Intercept implements Interceptor.
func (f InterceptorFunc) Intercept(ctx context.Context, call *Call, next Invoker) (*Outcome, error) {
	return f(ctx, call, next)
}

// Replayer answers effects from a recording. Package replay implements it,
// and installs it with WithReplayer; programs normally don't implement or
// call it themselves.
type Replayer interface {
	// Begin is called right after an effect's start event is written,
	// before user interceptors run: for every effect at run level, for
	// effects nested in a verified or transparent call, and for every
	// spawn. It matches
	// the effect against the recording and returns the run's mode for this
	// call. An error that wraps ErrDiverged ends the run with status
	// "diverged".
	Begin(ctx context.Context, call *Call) (Decision, error)
	// Interceptor answers calls in replay mode at the replayer slot of the
	// chain, and passes live calls to next.
	Interceptor
	// Finish is called when the run ends (except when Begin already ended
	// it). An error that wraps ErrDiverged changes the run's status to
	// "diverged".
	Finish(ctx context.Context, status trace.RunStatus, output llm.Blocks) error
	// Complete is called for every call Begin saw, after it executes and
	// before its completion event is written. out is the outcome the run
	// will use; intercepted reports whether a user interceptor produced it.
	// It returns a mode switch to record before the completion, if any. An
	// error that wraps ErrDiverged ends the run with status "diverged".
	Complete(ctx context.Context, call *Call, out *Outcome, intercepted bool) (*trace.RunModeChanged, error)
}

// Patcher is implemented by a Replayer that changes effects before they
// start, as a fork does at its fork point (see replay.Fork). Patch is called
// with an effect's replay key just before the effect is built; a nil Patch
// changes nothing. The runtime applies the parts that fit the effect: Config,
// StripReasoning and Message before a model call, Task before a spawn, and
// Outcome to any effect.
type Patcher interface {
	Patch(ctx context.Context, key string) (*Patch, error)
}

// Patch is a change to one effect (see Patcher).
type Patch struct {
	// Config changes the run's model configuration from this model call on,
	// recorded as config.changed.
	Config *ConfigPatch
	// StripReasoning removes reasoning blocks from the conversation,
	// recorded as conversation.replaced.
	StripReasoning bool
	// Message is appended to the conversation (a user message) just before
	// the model call.
	Message *llm.Message
	// Task replaces a spawn's task.
	Task llm.Blocks
	// Outcome is recorded as the effect's outcome (with override: true)
	// instead of executing it. Its Response must fit the effect's kind.
	Outcome *Outcome
}

// ConfigPatch changes a run's model configuration. Nil fields are unchanged.
type ConfigPatch struct {
	Model  *string
	System *llm.Blocks
	Params *llm.Params
	// DisableTools removes tools from the requests; a call to one fails with
	// "not_found".
	DisableTools []string
}

// Decision is a Replayer's verdict for one call (see Replayer).
type Decision struct {
	Mode Mode
	// Switch, if set, is written as a run.mode_changed event: the run
	// stops being answered from the recording at this call.
	Switch *trace.RunModeChanged
	// Verify executes the call for real (in replay mode) so the replayer
	// can compare its outcome with the recording. Effects the call starts
	// are then matched against the recording too.
	Verify bool
	// Transparent executes a spawn or delegate tool call (in replay mode)
	// without comparing its outcome; effects it starts are matched against
	// the recording.
	Transparent bool
	// Child, for a spawn, is the replayer of the child run; nil runs the
	// child live.
	Child Replayer
	// NewRun, for a spawn, says the child has no recording to replay: it
	// runs live from its start, which it records (run.mode_changed
	// "new_run").
	NewRun bool
}
