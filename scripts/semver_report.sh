#!/usr/bin/env bash
# Report API compatibility with the latest crates.io release of raso, for CI.
#
# Runs cargo-semver-checks and writes a one-line headline plus the full output
# to $GITHUB_STEP_SUMMARY; without it (locally) both go to stdout once.
# Breaking changes are a report, not a failure: the script exits 0 whether or
# not the tool finds any. It fails only when the tool itself could not run.
# `make semver` runs the tool directly, with its real exit code.
set -uo pipefail

out=$(cargo semver-checks --package raso 2>&1)
code=$?

baseline=$(sed -n 's/.*Checking raso v\([0-9]*\.[0-9]*\.[0-9]*\) -> .*/\1/p' <<<"$out" | head -n 1)
summary=$(sed -n 's/^ *Summary //p' <<<"$out" | head -n 1)

# The smallest version compatible with the reported changes. Cargo treats 0.y
# as the major version, so a breaking change in 0.3.0 needs 0.4.0 and an
# additive one 0.3.1.
next_version() {
	local level=$1 major minor patch
	IFS=. read -r major minor patch <<<"$baseline"
	if [ "$level" = major ]; then
		if [ "$major" = 0 ]; then echo "0.$((minor + 1)).0"; else echo "$((major + 1)).0.0"; fi
	else
		if [ "$major" = 0 ]; then echo "0.$minor.$((patch + 1))"; else echo "$major.$((minor + 1)).0"; fi
	fi
}

case $code in
0)
	headline="semver: no breaking changes since ${baseline:-the latest release}"
	;;
100)
	if [[ $summary == *"new major version"* ]]; then
		level=major
		count=$(sed -n 's/.*: \([0-9][0-9]*\) major.*/\1/p' <<<"$summary")
	else
		level=minor
		count=$(sed -n 's/.* \([0-9][0-9]*\) minor.*/\1/p' <<<"$summary")
	fi
	if [ -n "$baseline" ] && [ -n "$count" ]; then
		if [ "$level" = major ]; then
			headline="semver: next release must be $(next_version major); $count major changes since $baseline"
		else
			headline="semver: next release must be at least $(next_version minor); $count minor changes since $baseline"
		fi
	else
		# The tool's output format changed; quote it rather than guess a version.
		headline="semver: changes found, but the report could not be parsed: ${summary:-no Summary line}"
	fi
	;;
*)
	headline="semver: cargo-semver-checks could not run (exit $code)"
	;;
esac

report() {
	echo "### $headline"
	echo
	echo '```'
	printf '%s\n' "$out"
	echo '```'
}
if [ -n "${GITHUB_STEP_SUMMARY:-}" ]; then
	# The job log gets the full output and the headline once each.
	printf '%s\n' "$out"
	echo "$headline"
	report >>"$GITHUB_STEP_SUMMARY"
else
	report
fi

if [ "$code" = 0 ] || [ "$code" = 100 ]; then
	exit 0
fi
exit "$code"
