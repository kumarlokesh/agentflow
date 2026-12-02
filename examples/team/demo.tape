# The README demo: a team fails, blame finds the cause, a fork shows the fix
# works, and promote turns it into a regression test. Offline; no API key.
#
# Render from the repository root with VHS (https://github.com/charmbracelet/vhs):
#
#   vhs examples/team/demo.tape        # writes examples/team/demo.gif

Output examples/team/demo.gif

Set Shell "bash"
Set FontSize 14
Set Width 1500
Set Height 460
Set Padding 20
Set TypingSpeed 35ms
Set Theme "Builtin Dark"

# Setup, not recorded: build the example, use a fresh store, and keep each
# command's output so trace IDs can be picked up between steps.
Hide
Type "set +m && D=$(mktemp -d) && go build -o $D/team ./examples/team && cd $D" Enter
Type `team() { ./team -store st "$@" | tee last.txt; }` Enter
Type `pick() { awk "/$1/ {sub(\":\",\"\",\$$2); print \$$2}" last.txt; }` Enter
Type `FIX="$(./team -print-fix)" && export PS1='$ ' && clear` Enter
Sleep 10s
Show

Type "# A team of agents triages an incident. Its own check fails:" Enter
Type "team" Enter
Sleep 3s
Hide
Type `T=$(pick "^recorded trace" 3) && clear` Enter
Show

Type "# Which agent's action caused it?" Enter
Type "team blame $T" Enter
Sleep 5s
Hide
Type "clear" Enter
Show

Type "# Fork the sql agent's first model call with a fixed prompt, against a baseline:" Enter
Type `team fork $T -path /metrics#0/sql#0 -effect llm#0 -system "$FIX" -samples 3 -baseline` Enter
Sleep 6s
Hide
Type `S=$(pick "^treatment sample 0" 4) && clear` Enter
Show

Type "# Keep it fixed: promote a passing sample to a cassette. Refused until the code has the fix:" Enter
Type "team promote $S -o fixed.trace.jsonl" Enter
Sleep 5s
Hide
Type "clear" Enter
Show

Type "# With the fix in the code (here, a flag), the sample becomes a go test regression test:" Enter
Type `team -sql-instructions "$FIX" promote $S -o fixed.trace.jsonl` Enter
Sleep 6s
