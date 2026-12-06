#!/usr/bin/env python3
"""Check that every released package carries one version, and the tag's.

    scripts/check_versions.py            # the versions agree
    scripts/check_versions.py v0.4.0     # ... and equal the tag

The release workflow runs it with the pushed tag; CI and `make
check-versions` run it without one, so a bump that misses a file fails before
anything is tagged. Errors are printed as GitHub annotations.
"""

from __future__ import annotations

import json
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Every manifest whose version ships: the crate, the Python package and its
# extension crate, the npm package and its wasm crate.
TOML = {
    "Cargo.toml": ("package", "version"),
    "bindings/python/Cargo.toml": ("package", "version"),
    "bindings/python/pyproject.toml": ("project", "version"),
    "bindings/wasm/Cargo.toml": ("package", "version"),
}
JSON = {"bindings/wasm/js/package.json": ("version",)}


def versions(root: Path = ROOT) -> dict[str, str]:
    """Return each manifest's version, keyed by its path under ``root``."""
    found: dict[str, str] = {}
    for path, keys in TOML.items():
        value = tomllib.loads((root / path).read_text(encoding="utf-8"))
        for key in keys:
            value = value[key]
        found[path] = value
    for path, keys in JSON.items():
        value = json.loads((root / path).read_text(encoding="utf-8"))
        for key in keys:
            value = value[key]
        found[path] = value
    return found


def problems(found: dict[str, str], tag: str | None) -> list[str]:
    """Describe what is wrong: versions that differ, or a tag that does not match."""
    distinct = sorted(set(found.values()))
    if len(distinct) > 1:
        listing = ", ".join(f"{path} {version}" for path, version in found.items())
        return [f"the package versions differ: {listing}"]
    version = distinct[0]
    if tag is not None and tag != f"v{version}":
        return [
            f"tag {tag} does not match the package version {version}"
            f" (expected v{version})"
        ]
    return []


def main(argv: list[str]) -> int:
    """Check, print the outcome, and return the exit status."""
    args = argv[1:]
    if len(args) > 1:
        print(__doc__, file=sys.stderr)
        return 2
    tag = args[0] if args else None
    found = versions()
    errors = problems(found, tag)
    for error in errors:
        print(f"::error::{error}")
    if not errors:
        version = next(iter(found.values()))
        where = f"tag {tag}" if tag else "no tag given"
        print(f"versions agree: {version} in {len(found)} manifests ({where})")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
