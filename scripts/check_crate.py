#!/usr/bin/env python3
"""Check what the published crate would contain, and how big it is.

Fails if ``cargo package`` would ship a file of a class not listed here, if a
file the package must carry is missing, or if the packed ``.crate`` is over
budget. Uncommitted files are included (``--allow-dirty``), so a stray file in
a working tree shows up before it is committed.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# The packed size allowed, in bytes. The crate measured 975,894 bytes when this
# was set, so this leaves about 174,000 bytes (18%) for growth. Raise it only
# after looking at what grew. (crates.io's own limit is 10 MiB.)
BUDGET = 1_150_000

REQUIRED = ("Cargo.toml", "LICENSE", "README.md", "THIRD_PARTY_NOTICES", "src/lib.rs")

# Every packaged path must match one of these, whole. A new kind of file is a
# decision: either exclude it in Cargo.toml or add its class here.
ALLOWED = {
    "cargo metadata": r"Cargo\.(toml|toml\.orig|lock)|\.cargo_vcs_info\.json",
    "documents": r"(README|CHANGELOG|CONTRIBUTING|SECURITY)\.md|LICENSE"
    r"|THIRD_PARTY_NOTICES",
    "tool settings": r"(clippy|deny|ruff)\.toml"
    r"|\.(gitignore|gitleaks\.toml|pre-commit-config\.yaml)",
    "library source": r"src/(.+/)?[^/]+\.rs",
    "tests": r"tests/(.+/)?[^/]+\.rs|tests/compile_fail\.md",
    "test data": r"tests/(fixtures|umap_helpers)/(.+/)?[^/]+\.json",
    "fixture generators": r"tests/fixtures/generate/(.+/)?([^/]+\.(py|R|jl|sh|toml)"
    r"|\.gitignore)|tests/umap_helpers/generate_[^/]+\.py",
}


def cargo(*args: str) -> str:
    """Run cargo in the repository and return its standard output."""
    done = subprocess.run(
        ["cargo", *args], cwd=ROOT, check=True, stdout=subprocess.PIPE, text=True
    )
    return done.stdout


def classify(path: str) -> str | None:
    """Return the allowed class of a packaged path, or None."""
    for name, pattern in ALLOWED.items():
        if re.fullmatch(pattern, path):
            return name
    return None


def main() -> int:
    """Package the crate, then check its file list and packed size."""
    files = cargo("package", "--list", "--allow-dirty", "--locked").splitlines()
    cargo("package", "--allow-dirty", "--locked")
    metadata = json.loads(cargo("metadata", "--no-deps", "--format-version", "1"))
    package = next(p for p in metadata["packages"] if p["name"] == "raso")
    crate = (
        Path(metadata["target_directory"])
        / "package"
        / f"raso-{package['version']}.crate"
    )
    size = crate.stat().st_size

    counts: dict[str, int] = {}
    problems = []
    for path in files:
        name = classify(path)
        if name is None:
            problems.append(f"unexpected kind of file in the package: {path}")
        else:
            counts[name] = counts.get(name, 0) + 1
    problems += [f"missing from the package: {p}" for p in REQUIRED if p not in files]
    if size > BUDGET:
        problems.append(f"packed size {size:,} bytes is over the budget {BUDGET:,}")

    for name in ALLOWED:
        print(f"{counts.get(name, 0):5d}  {name}")
    print(f"{len(files):5d}  files in all")
    print(
        f"{crate.name}: {size:,} bytes packed; budget {BUDGET:,}; "
        f"headroom {BUDGET - size:,}"
    )
    for problem in problems:
        print(f"error: {problem}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
