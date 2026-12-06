#!/usr/bin/env python3
"""Check that ty and ruff run at one version wherever they are pinned.

    scripts/check_tool_pins.py

ty comes from bindings/python/uv.lock under `make lint-python` and from the
ty-pre-commit hook's `rev` under pre-commit. ruff is pinned as `ruff@X` or
`ruff==X` wherever a command runs it (the Makefile, the workflows, local
hooks) and in the ruff-pre-commit hook's `rev`. A Dependabot bump moves one
place and not the other, so `make lint-python` runs this to fail on a
difference. Every hook entry for a repository counts, a plain command that runs
ruff or ty without a version is an error (it cannot be compared), and
comments are ignored. It compares the pins it finds and catches the plain
unpinned forms; it does not parse every way of writing a command. Errors are
printed as GitHub annotations.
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
# Every file that can run ruff or ty: the Makefile, the workflows and the hooks.
SCANNED = (MAKEFILE, HOOKS, ".github/workflows/*.yml", ".github/workflows/*.yaml")


def locked_version(lock: str, package: str) -> str:
    """Return the version of ``package`` in the text of a uv.lock."""
    for entry in tomllib.loads(lock)["package"]:
        if entry["name"] == package:
            return entry["version"]
    raise KeyError(f"{package} is not in {LOCK}")


def _value(text: str) -> str:
    """Return a YAML scalar's text: no trailing comment, no quotes."""
    return text.split(" #", 1)[0].strip().strip("'\"")


def hook_versions(config: str, repo_name: str) -> list[str]:
    """Return the ``rev`` (without its ``v``) of every entry for ``repo_name``."""
    repo = None
    revs: list[str] = []
    for line in config.splitlines():
        stripped = line.strip().removeprefix("- ")
        if stripped.startswith("repo:"):
            url = _value(stripped.split(":", 1)[1]).rstrip("/").removesuffix(".git")
            repo = url.rsplit("/", 1)[-1]
        elif stripped.startswith("rev:") and repo == repo_name:
            revs.append(_value(stripped.split(":", 1)[1]).removeprefix("v"))
    return revs


def pins(files: dict[str, str], tool: str) -> tuple[dict[str, set[str]], list[str]]:
    """Find the versions ``tool`` is pinned to, and the commands that run it unpinned.

    A pin is ``tool@X`` or ``tool==X``. A command is ``uvx``, ``uv tool run``,
    ``pipx run`` or ``--with`` followed by the tool, possibly after option flags
    that take no value and with the tool name quoted. Comments (whole-line and
    trailing ``#``) are removed first. Other ways of writing a command are not
    recognised.
    """
    pinned: dict[str, set[str]] = {}
    unpinned: list[str] = []
    spelled = re.compile(rf"(?<![\w.-]){tool}(?:@|==)([\w.]+)")
    command = re.compile(
        rf"(?:uvx|tool run|pipx run|--with)(?:\s+--?[\w-]+)*"
        rf"\s+[\"']?{tool}[\"']?(?![\w.@=-])"
    )
    for path, text in files.items():
        for number, raw in enumerate(text.splitlines(), 1):
            line = re.split(r"(?:^|\s)#", raw, maxsplit=1)[0]
            if not line.strip():
                continue
            for version in spelled.findall(line):
                pinned.setdefault(path, set()).add(version)
            if command.search(line):
                unpinned.append(f"{path}:{number}")
    return pinned, unpinned


def _compare(
    tool: str,
    source: str,
    wanted: set[str],
    hook: list[str],
    files: dict[str, str],
) -> list[str]:
    """Describe where ``tool``'s pins disagree with the hook's ``rev``."""
    found: list[str] = []
    if len(set(hook)) != 1:
        shown = ", ".join(hook) or "none"
        return [
            f"{tool} has {len(set(hook))} distinct hook revs in {HOOKS} ({shown}):"
            " keep one entry, or entries that agree"
        ]
    (rev,) = set(hook)
    pinned, unpinned = pins(files, tool)
    for place in unpinned:
        found.append(
            f"{place} runs {tool} without a version: write {tool}@{rev}"
            " so this check can compare it"
        )
    for versions in pinned.values():
        wanted = wanted | versions
    if wanted != {rev}:
        found.append(
            f"{tool} is {', '.join(sorted(wanted))} in {source} but {rev} in {HOOKS}:"
            f" make the {tool}-pre-commit rev and {source} the same"
        )
    return found


def problems(lock: str, config: str, files: dict[str, str]) -> list[str]:
    """Describe each tool whose pins differ, naming the files to change."""
    ty_lock = locked_version(lock, "ty")
    found = _compare(
        "ty", LOCK, {ty_lock}, hook_versions(config, "ty-pre-commit"), files
    )
    # ruff has no lock: its commands are the source, and the hook must match them.
    ruff_hook = hook_versions(config, "ruff-pre-commit")
    pinned, _ = pins(files, "ruff")
    commands = set().union(*pinned.values()) if pinned else set()
    if not commands:
        scanned = ", ".join(SCANNED)
        found.append(f"no ruff@X or ruff==X in {scanned}: nothing to compare")
    else:
        found += _compare("ruff", "its commands", commands, ruff_hook, files)
    return found


def scanned_files(root: Path = ROOT) -> dict[str, str]:
    """Read every file in SCANNED, keyed by its path under ``root``."""
    files: dict[str, str] = {}
    for pattern in SCANNED:
        for path in sorted(root.glob(pattern)):
            files[str(path.relative_to(root))] = path.read_text(encoding="utf-8")
    return files


def main() -> int:
    """Check, print the outcome, and return the exit status."""
    errors = problems(
        (ROOT / LOCK).read_text(encoding="utf-8"),
        (ROOT / HOOKS).read_text(encoding="utf-8"),
        scanned_files(),
    )
    for error in errors:
        print(f"::error::{error}")
    if not errors:
        print(f"ty and ruff pins agree (scanned {', '.join(scanned_files())})")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
