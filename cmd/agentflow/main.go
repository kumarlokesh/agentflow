// Command agentflow inspects recorded traces.
//
// Usage:
//
//	agentflow [-store dir] <command> [arguments]
//
// Commands:
//
//	runs     List recorded traces
//	show     Show a trace's run tree, or its events
//	diff     Compare two traces run by run, or the arms of a fork
//	blame    Find the root causes of a failure
//	export   Write a trace as a portable bundle, or as one HTML page
//	import   Import external sessions as traces (claude-code)
//	hook     Keep imported traces current from an external tool's hooks
//	version  Print version information
//
// Every inspection command takes -json and prints one report document
// (docs/spec/reports-v1.md).
//
// Replay and fork need your agents' code, so they aren't commands here: call
// cli.Main with your agents in your own program to get them (package cli),
// or use replay.Run and replay.Fork directly.
package main

import (
	"runtime/debug"

	"github.com/kumarlokesh/agentflow/cli"
)

// Build-time variables, set via ldflags by release builds.
var (
	version = ""
	commit  = ""
)

func main() {
	cli.Main(cli.Config{Name: "agentflow", Version: versionString()})
}

// versionString is the ldflags version, or else the module version that
// go install recorded (e.g. "v0.1.0"), or "dev" for a local build.
func versionString() string {
	v, c := version, commit
	if info, ok := debug.ReadBuildInfo(); ok {
		if v == "" && info.Main.Version != "" && info.Main.Version != "(devel)" {
			v = info.Main.Version
		}
		for _, s := range info.Settings {
			if s.Key == "vcs.revision" && c == "" && len(s.Value) >= 7 {
				c = s.Value[:7]
			}
		}
	}
	if v == "" {
		v = "dev"
	}
	if c == "" {
		return v
	}
	return v + " (" + c + ")"
}
