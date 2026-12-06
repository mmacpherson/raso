#!/usr/bin/env bash
# Pre-release check: run release.yml's dry run on a ref by hand, wait for it,
# and print the commit it verified. The dry run is the full CI matrix (every
# Python on Linux x86, Linux ARM, Windows, and macOS, plus sdist and every
# cp311-abi3 wheel) and the npm tarball's build and test; its publishing jobs
# are skipped. release.yml's check-tag job requires a successful one on the
# tagged commit. A dispatched workflow must be on the default branch.
#
#     scripts/release_check.sh [ref]      # default: main
#
# Exits nonzero unless the run succeeded. Tag only the commit it names.
set -euo pipefail

ref=${1:-main}
sha=$(gh api "repos/{owner}/{repo}/commits/$ref" --jq .sha)
since=$(date -u +%Y-%m-%dT%H:%M:%SZ)
gh workflow run release.yml --ref "$ref"

run=
for _ in $(seq 60); do
  run=$(gh run list --workflow release.yml --event workflow_dispatch --branch "$ref" \
    --json databaseId,createdAt,headSha \
    --jq "[.[] | select(.createdAt >= \"$since\" and .headSha == \"$sha\")][0].databaseId // empty")
  [ -n "$run" ] && break
  sleep 5
done
if [ -z "$run" ]; then
  echo "no dispatch run of release.yml on $ref appeared" >&2
  exit 1
fi

echo "release dry run on $ref at $sha: run $run"
if gh run watch "$run" --exit-status --interval 60 >/dev/null; then
  echo "passed: tag $sha"
else
  echo "failed: see $(gh run view "$run" --json url --jq .url)" >&2
  exit 1
fi
