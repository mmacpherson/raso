#!/usr/bin/env python3
"""Check that ty and ruff run at one version wherever they are pinned.

    scripts/check_tool_pins.py

ty comes from bindings/python/uv.lock under `make lint-python` and from the
ty-pre-commit hook's `rev` under pre-commit. ruff is `uvx ruff@X` in the
Makefile and the ruff-pre-commit hook's `rev`. A Dependabot bump moves one
place and not the other, so `make lint-python` runs this to fail on a
difference. Errors are printed as GitHub annotations.
"""

from __future__ import annotations

import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

LOCK = "bindings/python/uv.lock"
HOOKS = ".pre-commit-config.yaml"
MAKEFILE = "Makefile"


def locked_version(lock: str, package: str) -> str:
    """Return the version of ``package`` in the text of a uv.lock."""
    for entry in tomllib.loads(lock)["package"]:
        if entry["name"] == package:
            return entry["version"]
    raise KeyError(f"{package} is not in {LOCK}")


def hook_version(config: str, repo_name: str) -> str:
    """Return the ``rev`` (without its ``v``) of the hook repository ``repo_name``."""
    repo = None
    for line in config.splitlines():
        stripped = line.strip().removeprefix("- ")
        if stripped.startswith("repo:"):
            repo = stripped.split(":", 1)[1].strip().rstrip("/").rsplit("/", 1)[-1]
        elif stripped.startswith("rev:") and repo == repo_name:
            return stripped.split(":", 1)[1].strip().strip("'\"").removeprefix("v")
    raise KeyError(f"{repo_name} is not in {HOOKS}")


def problems(lock: str, config: str, makefile: str) -> list[str]:
    """Describe each tool whose pins differ, naming the file to change."""
    found: list[str] = []
    ty_lock = locked_version(lock, "ty")
    ty_hook = hook_version(config, "ty-pre-commit")
    if ty_lock != ty_hook:
        found.append(
            f"ty is {ty_lock} in {LOCK} but {ty_hook} in {HOOKS}: set the"
            f" ty-pre-commit rev in {HOOKS} to v{ty_lock}"
        )
    ruff_make = sorted(set(re.findall(r"ruff@(\d[\w.]*)", makefile)))
    ruff_hook = hook_version(config, "ruff-pre-commit")
    if ruff_make != [ruff_hook]:
        shown = ", ".join(ruff_make) or "no version"
        found.append(
            f"ruff is {shown} in {MAKEFILE} but {ruff_hook} in {HOOKS}: make"
            f" `uvx ruff@X` in {MAKEFILE} and the ruff-pre-commit rev the same"
        )
    return found


def main() -> int:
    """Check, print the outcome, and return the exit status."""
    errors = problems(
        (ROOT / LOCK).read_text(encoding="utf-8"),
        (ROOT / HOOKS).read_text(encoding="utf-8"),
        (ROOT / MAKEFILE).read_text(encoding="utf-8"),
    )
    for error in errors:
        print(f"::error::{error}")
    if not errors:
        print("ty and ruff pins agree")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
