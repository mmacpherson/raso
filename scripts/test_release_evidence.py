"""Tests of scripts/release_evidence.py, with the standard library only.

Run them with ``python3 scripts/test_release_evidence.py``. ``gh`` is a fake:
no test runs it or reaches GitHub.
"""

from __future__ import annotations

import contextlib
import io
import json
import unittest

import release_evidence as re_

REPO = "owner/raso"
SHA = "0123456789abcdef0123456789abcdef01234567"


def good_run(**changes: object) -> dict:
    """Return a matching dry-run entry, with ``changes`` applied."""
    entry = {
        "id": 42,
        "event": "workflow_dispatch",
        "head_sha": SHA,
        "status": "completed",
        "conclusion": "success",
    }
    entry.update(changes)
    return entry


class Gh:
    """A fake gh api: one scripted answer, and the calls it saw."""

    def __init__(self, code: int = 0, out: str = "", err: str = "") -> None:
        """Script the answer."""
        self.answer = (code, out, err)
        self.calls: list[list[str]] = []

    def __call__(self, command: list[str]) -> tuple[int, str, str]:
        """Return the scripted answer."""
        self.calls.append(command)
        return self.answer


def answer(total: object, runs: object) -> Gh:
    """Return a fake gh whose JSON has ``total_count`` and ``workflow_runs``."""
    return Gh(out=json.dumps({"total_count": total, "workflow_runs": runs}))


class Evidence(unittest.TestCase):
    """Only positive, matching evidence passes (review F3)."""

    def test_passes_on_a_matching_run(self) -> None:
        """A positive count and a matching run: the run id."""
        gh = answer(1, [good_run()])
        self.assertEqual(re_.evidence(gh, REPO, SHA), 42)
        self.assertEqual(
            gh.calls,
            [
                [
                    "gh", "api",
                    f"repos/{REPO}/actions/workflows/release.yml/runs"
                    f"?event=workflow_dispatch&head_sha={SHA}&status=success&per_page=1",
                ]
            ],
        )  # fmt: skip

    def test_count_must_be_a_positive_integer(self) -> None:
        """0, null, missing, a string, a bool or a negative all fail."""
        for total in (0, None, "1", "", True, -1, 1.0):
            with self.subTest(total=total), self.assertRaises(re_.EvidenceError):
                re_.evidence(answer(total, [good_run()]), REPO, SHA)
        missing = Gh(out=json.dumps({"workflow_runs": [good_run()]}))
        with self.assertRaises(re_.EvidenceError):
            re_.evidence(missing, REPO, SHA)

    def test_output_must_be_a_json_object(self) -> None:
        """Empty output, not JSON, or not an object fail."""
        for out in ("", "0", "null", "[]", "<html>"):
            with self.subTest(out=out), self.assertRaises(re_.EvidenceError):
                re_.evidence(Gh(out=out), REPO, SHA)

    def test_gh_failure_fails(self) -> None:
        """A failed gh call is never evidence."""
        with self.assertRaises(re_.EvidenceError):
            re_.evidence(Gh(code=1, err="HTTP 403"), REPO, SHA)

    def test_returned_run_must_match(self) -> None:
        """No run, or one with another event, commit, status or conclusion."""
        for runs in (
            [],
            None,
            ["x"],
            [good_run(event="push")],
            [good_run(head_sha="f" * 40)],
            [good_run(status="in_progress")],
            [good_run(conclusion="failure")],
            [good_run(conclusion=None)],
            [good_run(id=None)],
        ):
            with self.subTest(runs=runs), self.assertRaises(re_.EvidenceError):
                re_.evidence(answer(1, runs), REPO, SHA)

    def test_sha_must_be_full(self) -> None:
        """A short or odd SHA is refused before any call."""
        gh = answer(1, [good_run()])
        for sha in ("abc123", SHA.upper(), "", f"{SHA}\n"):
            with self.subTest(sha=sha), self.assertRaises(re_.EvidenceError):
                re_.evidence(gh, REPO, sha)
        self.assertEqual(gh.calls, [])

    def test_main(self) -> None:
        """Exit 0 on evidence; 1 with an annotation otherwise."""
        for gh, status in ((answer(2, [good_run()]), 0), (answer(None, []), 1)):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = re_.main(
                    ["release_evidence.py", "--repo", REPO, "--sha", SHA], sh=gh
                )
            self.assertEqual(code, status)
            self.assertEqual(out.getvalue().startswith("::error::"), status == 1)


if __name__ == "__main__":
    unittest.main()
