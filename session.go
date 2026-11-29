package agentflow

import (
	"context"
	"errors"
	"sync"

	"github.com/kumarlokesh/agentflow/llm"
)

// ErrSessionClosed is returned by Session.Send after the session ended:
// closed, or ended by a turn that didn't complete.
var ErrSessionClosed = errors.New("agentflow: the session has ended")

// TurnResult is one turn of a conversation.
type TurnResult struct {
	// Turn is the turn's number: 1 for the task, then 2, 3, …
	Turn   int
	Output llm.Blocks
	// Steps and Usage are the turn's own.
	Steps int
	Usage llm.Usage
}

// OutputText returns the text of the turn's output.
func (t *TurnResult) OutputText() string { return llm.TextOf(t.Output) }

// conversation supplies the turns of a run after its first.
type conversation interface {
	// turnContext returns the context a turn runs in, and a function to
	// call when the turn ends.
	turnContext(ctx context.Context) (context.Context, func())
	// next is called after each completed turn: it reports the turn and
	// returns the next turn's message, or ok false to end the run.
	next(ctx context.Context, r *TurnResult) (msg llm.Blocks, ok bool, err error)
}

// WithTurns makes an agent's run a conversation: after the task (turn 1),
// each message is sent as the next turn, in order, once the agent has
// answered the previous one. The run ends after the last turn, or at the
// first turn that doesn't complete. MaxSteps applies per turn.
//
// Replay drives a recorded conversation the same way, with its recorded
// turns. A workflow can't run a conversation.
func WithTurns(msgs ...string) RunOption {
	blocks := make([]llm.Blocks, len(msgs))
	for i, m := range msgs {
		blocks[i] = llm.Blocks{llm.Text{Text: m}}
	}
	return WithTurnBlocks(blocks...)
}

// WithTurnBlocks is WithTurns with content blocks.
func WithTurnBlocks(msgs ...llm.Blocks) RunOption {
	return func(o *runOptions) { o.turns = append([]llm.Blocks{}, msgs...) }
}

// scripted is a conversation whose turns are given in advance.
type scripted struct{ turns []llm.Blocks }

func (s *scripted) turnContext(ctx context.Context) (context.Context, func()) { return ctx, func() {} }

func (s *scripted) next(context.Context, *TurnResult) (llm.Blocks, bool, error) {
	if len(s.turns) == 0 {
		return nil, false, nil
	}
	m := s.turns[0]
	s.turns = s.turns[1:]
	return m, true, nil
}

// Session is a conversation with an agent, recorded as one run: each Send
// is a turn, and Close ends the run.
//
//	sess, _ := agent.NewSession(ctx, agentflow.WithStore(store))
//	t1, err := sess.Send(ctx, "Why is checkout slow?")
//	t2, err := sess.Send(ctx, "Which service should I page?")
//	res, err := sess.Close(ctx)
//
// The first Send's message is the run's task. A turn that doesn't complete
// (the model failed, MaxSteps was reached, the Send's context was
// cancelled) ends the session: the run is recorded with that status, and
// Send returns the *RunError. Sends are serialized. Cancelling the context
// given to NewSession ends the session as cancelled.
type Session struct {
	agent *Agent
	ctx   context.Context
	opts  []RunOption

	mu      sync.Mutex // serializes Send and Close
	started bool
	in      chan sessionInput
	out     chan *TurnResult
	done    chan struct{} // closed when the run has returned
	res     *RunResult
	err     error

	sendCtx context.Context // the current turn's Send context
}

type sessionInput struct {
	msg   llm.Blocks
	ctx   context.Context
	close bool
}

// NewSession prepares a conversation with the agent. It takes the run
// options Run takes, except WithTaskBlocks and WithTurns: the first Send is
// the task. The run starts at the first Send, in a context derived from
// ctx; called inside a run in progress, it is an error (a child run takes
// one task).
func (a *Agent) NewSession(ctx context.Context, opts ...RunOption) (*Session, error) {
	if scopeFrom(ctx) != nil {
		return nil, errors.New("agentflow: a session can't start inside a run")
	}
	var o runOptions
	for _, opt := range opts {
		opt(&o)
	}
	if o.task != nil || o.turns != nil {
		return nil, errors.New("agentflow: NewSession takes no task or turns; Send them")
	}
	return &Session{agent: a, ctx: ctx, opts: opts, in: make(chan sessionInput), out: make(chan *TurnResult), done: make(chan struct{})}, nil
}

// Send sends a message as the next turn and returns the agent's answer.
func (s *Session) Send(ctx context.Context, msg string) (*TurnResult, error) {
	return s.SendBlocks(ctx, llm.Blocks{llm.Text{Text: msg}})
}

// SendBlocks is Send with content blocks.
func (s *Session) SendBlocks(ctx context.Context, msg llm.Blocks) (*TurnResult, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.ended() {
		return nil, ErrSessionClosed
	}
	if !s.started {
		s.started, s.sendCtx = true, ctx
		opts := append(append([]RunOption{}, s.opts...), WithTaskBlocks(msg), func(o *runOptions) { o.conversation = s })
		go func() {
			s.res, s.err = runEntrypoint(s.ctx, s.agent, "", opts)
			close(s.done)
		}()
	} else {
		select {
		case s.in <- sessionInput{msg: msg, ctx: ctx}:
		case <-s.done:
			return nil, ErrSessionClosed
		}
	}
	select {
	case r := <-s.out:
		return r, nil
	case <-s.done:
		if s.err == nil {
			return nil, ErrSessionClosed
		}
		return nil, s.err
	}
}

// Close ends the session and returns the run's result. Closing an ended
// session returns its result again. A session that was never sent to
// records nothing and returns nil.
func (s *Session) Close(context.Context) (*RunResult, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if !s.started {
		return nil, nil
	}
	if !s.ended() {
		select {
		case s.in <- sessionInput{close: true}:
		case <-s.done:
		}
		<-s.done
	}
	return s.res, s.err
}

func (s *Session) ended() bool {
	select {
	case <-s.done:
		return true
	default:
		return false
	}
}

// turnContext implements conversation: the turn is cancelled with its
// Send's context.
func (s *Session) turnContext(ctx context.Context) (context.Context, func()) {
	tctx, cancel := context.WithCancel(ctx)
	stop := context.AfterFunc(s.sendCtx, cancel)
	return tctx, func() { stop(); cancel() }
}

// next implements conversation: it hands the turn to the waiting Send and
// waits for the next Send or Close.
func (s *Session) next(ctx context.Context, r *TurnResult) (llm.Blocks, bool, error) {
	select {
	case s.out <- r:
	case <-ctx.Done():
		return nil, false, ctx.Err()
	}
	select {
	case in := <-s.in:
		if in.close {
			return nil, false, nil
		}
		s.sendCtx = in.ctx
		return in.msg, true, nil
	case <-ctx.Done():
		return nil, false, ctx.Err()
	}
}
