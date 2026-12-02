#!/usr/bin/env bash
# Prepares a release of every published module at one version.
#
#   scripts/release.sh v0.2.0
#
# The repository holds several Go modules. Published modules other than the
# root point at the root through a `replace` directive, which Go ignores for
# anyone who depends on them, so their `require` must name a real root
# version. This script:
#
#   1. checks that CHANGELOG.md has an entry for the version;
#   2. sets every module's requirement on the root (and examples' on the
#      published submodules) to the version;
#   3. vets and tests every module;
#   4. prints the tag commands, one tag per published module.
#
# It never commits, tags, or pushes: review the changes, commit them, then
# run the printed commands. All tags must point at the same commit.
set -euo pipefail

version="${1:-}"
if [[ ! "$version" =~ ^v[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.-]+)?$ ]]; then
	echo "usage: $0 vMAJOR.MINOR.PATCH" >&2
	exit 2
fi

root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
mod="github.com/kumarlokesh/agentflow"

# Modules users depend on, tagged at each release ("." is the root).
published=(. providers/anthropic providers/openai providers/retry observe/otel)
# Modules that are built and tested but not tagged.
unpublished=(examples/anthropic-agent examples/openai-agent examples/otel-agent examples/mcp-agent examples/team-live docs/spec/conformance)

if ! grep -q "^## \[${version#v}\]" CHANGELOG.md; then
	echo "CHANGELOG.md has no \"## [${version#v}]\" entry" >&2
	exit 1
fi

# Every module that requires one of the published modules gets it at $version.
for dir in "${published[@]:1}" "${unpublished[@]}"; do
	for dep in "${published[@]}"; do
		path="$mod"
		[[ "$dep" != "." ]] && path="$mod/$dep"
		[[ "$dir" == "$dep" ]] && continue
		if (cd "$dir" && go list -m "$path" >/dev/null 2>&1); then
			(cd "$dir" && go mod edit -require="$path@$version")
		fi
	done
done

for dir in "${published[@]}" "${unpublished[@]}"; do
	echo "== $dir"
	(cd "$dir" && go vet ./... && go test -race -count=1 ./...)
done

echo
echo "All modules pass. After committing, tag that commit:"
echo
tags=()
for dir in "${published[@]}"; do
	if [[ "$dir" == "." ]]; then tags+=("$version"); else tags+=("$dir/$version"); fi
done
for t in "${tags[@]}"; do
	echo "  git tag -a $t -m \"agentflow $version\""
done
# GitHub creates no push events when more than three tags are pushed at
# once, so the root tag, which starts the release workflow, goes on its own.
echo "  git push origin ${tags[*]:1}"
echo "  git push origin ${tags[0]}"
