#!/usr/bin/env python3
"""Require a successful release dry run on the commit being released.

    release_evidence.py --repo OWNER/NAME --sha SHA

The tag's check-tag job runs this. It asks GitHub, through ``gh api`` with the
job's token, for successful workflow_dispatch runs of release.yml on SHA (the
dry run that ``make release-check`` starts):

    repos/OWNER/NAME/actions/workflows/release.yml/runs
        ?event=workflow_dispatch&head_sha=SHA&status=success&per_page=1

It passes only on positive evidence: ``total_count`` a positive integer, and
the returned run itself a workflow_dispatch run on SHA, completed with
conclusion success. Anything else, including a failed ``gh`` call, output that
is not JSON, a missing or null count, or a run that does not match, fails.

The standard library only.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections.abc import Callable

WORKFLOW = "release.yml"
FULL_SHA = re.compile(r"[0-9a-f]{40}")

# Runs a command; returns (exit status, stdout, stderr).
Run = Callable[[list[str]], tuple[int, str, str]]


class EvidenceError(Exception):
    """No acceptable evidence of a dry run."""


def run(command: list[str]) -> tuple[int, str, str]:
    """Run a command and capture its output."""
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    return done.returncode, done.stdout, done.stderr


def endpoint(repo: str, sha: str) -> str:
    """Return the API path that lists successful dry runs on ``sha``."""
    return (
        f"repos/{repo}/actions/workflows/{WORKFLOW}/runs"
        f"?event=workflow_dispatch&head_sha={sha}&status=success&per_page=1"
    )


def evidence(sh: Run, repo: str, sha: str) -> int:
    """Return the run id of a successful dry run on ``sha``; raise if there is none."""
    if not FULL_SHA.fullmatch(sha):
        raise EvidenceError(f"{sha!r} is not a full commit SHA")
    code, out, err = sh(["gh", "api", endpoint(repo, sha)])
    if code != 0:
        raise EvidenceError(f"gh api failed ({code}): {err.strip()}")
    try:
        answer = json.loads(out)
    except ValueError as error:
        raise EvidenceError(f"gh api gave no JSON: {error}") from error
    if not isinstance(answer, dict):
        raise EvidenceError("gh api gave no object")
    count = answer.get("total_count")
    # bool is an int in Python; True is not a count.
    if not isinstance(count, int) or isinstance(count, bool) or count < 1:
        raise EvidenceError(
            f"no successful dry run of {WORKFLOW} on {sha} (total_count {count!r})"
        )
    runs = answer.get("workflow_runs")
    if not isinstance(runs, list) or not runs or not isinstance(runs[0], dict):
        raise EvidenceError("total_count is positive but no run was returned")
    found = runs[0]
    expected = {
        "event": "workflow_dispatch",
        "head_sha": sha,
        "status": "completed",
        "conclusion": "success",
    }
    wrong = {k: found.get(k) for k, v in expected.items() if found.get(k) != v}
    if wrong:
        raise EvidenceError(f"the returned run does not match: {wrong}")
    run_id = found.get("id")
    if not isinstance(run_id, int) or isinstance(run_id, bool):
        raise EvidenceError("the returned run has no id")
    return run_id


def main(argv: list[str], sh: Run = run) -> int:
    """Check for the dry run; print an annotation on failure."""
    parser = argparse.ArgumentParser(
        prog="release_evidence.py", description=__doc__.splitlines()[0]
    )
    parser.add_argument("--repo", required=True)
    parser.add_argument("--sha", required=True)
    args = parser.parse_args(argv[1:])
    try:
        run_id = evidence(sh, args.repo, args.sha)
    except EvidenceError as error:
        print(
            f"::error::{error}. Run make release-check on main first, "
            "then tag the commit it names."
        )
        return 1
    print(f"dry run {run_id} passed on {args.sha}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
