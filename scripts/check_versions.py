#!/usr/bin/env python3
"""Check that every released package carries one version, and the tag's.

    scripts/check_versions.py                  # the versions agree
    scripts/check_versions.py v0.4.0           # ... and equal the tag
    scripts/check_versions.py --release [vX]   # ... and print the release's
                                               # versions, npm dist-tag and
                                               # prerelease flag

A release tag is ``vX.Y.Z`` or a prerelease ``vX.Y.Z-alpha.N``,
``vX.Y.Z-beta.N`` or ``vX.Y.Z-rc.N``. The crates and package.json carry the
semver form (``0.4.0-rc.1``); pyproject.toml carries the PEP 440 form
(``0.4.0rc1``). A stable release goes to npm's ``latest`` dist-tag and a
prerelease to ``next``, and a prerelease is marked as one on GitHub. Any other
tag is refused.

``--release`` prints ``key=value`` lines for $GITHUB_OUTPUT: ``tag``,
``version``, ``pypi_version``, ``dist_tag`` and ``prerelease``. Without a tag
it uses the manifests' version (the release workflow's dry run).

The release workflow runs it with the pushed tag; CI and `make
check-versions` run it without one, so a bump that misses a file fails before
anything is tagged. Errors are printed as GitHub annotations.
"""

from __future__ import annotations

import json
import re
import sys
import tomllib
from dataclasses import dataclass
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
# The one manifest that carries the PEP 440 form.
PEP440 = "bindings/python/pyproject.toml"

NUMBER = r"(?:0|[1-9][0-9]*)"
CORE = rf"{NUMBER}\.{NUMBER}\.{NUMBER}"
TAG = re.compile(rf"v(?P<core>{CORE})(?:-(?P<kind>alpha|beta|rc)\.(?P<n>{NUMBER}))?")
PYPI = re.compile(rf"(?P<core>{CORE})(?:(?P<kind>a|b|rc)(?P<n>{NUMBER}))?")
PEP440_KIND = {"alpha": "a", "beta": "b", "rc": "rc"}
SEMVER_KIND = {short: kind for kind, short in PEP440_KIND.items()}


@dataclass(frozen=True)
class Release:
    """What one release tag means for each registry."""

    tag: str
    version: str  # semver: the crates and npm
    pypi_version: str  # PEP 440: pyproject.toml and PyPI
    dist_tag: str  # npm
    prerelease: bool  # npm and GitHub


def release(tag: str) -> Release | None:
    """Return what ``tag`` releases, or None if it is not a release tag."""
    match = TAG.fullmatch(tag)
    if match is None:
        return None
    core, kind, n = match["core"], match["kind"], match["n"]
    if kind is None:
        return Release(tag, core, core, "latest", prerelease=False)
    return Release(
        tag,
        f"{core}-{kind}.{n}",
        f"{core}{PEP440_KIND[kind]}{n}",
        "next",
        prerelease=True,
    )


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


def semver_of(path: str, version: str) -> str | None:
    """Return a manifest's version in semver form; None if not a release form."""
    if path != PEP440:
        meant = release(f"v{version}")
        return meant.version if meant is not None else None
    match = PYPI.fullmatch(version)
    if match is None:
        return None
    if match["kind"] is None:
        return match["core"]
    return f"{match['core']}-{SEMVER_KIND[match['kind']]}.{match['n']}"


def problems(found: dict[str, str], tag: str | None) -> list[str]:
    """Describe what is wrong with the versions and the tag.

    A version not in its release form, versions that differ, a tag that is not
    a release tag, or a tag that does not match.
    """
    semver = {}
    errors = []
    for path, version in found.items():
        meant = semver_of(path, version)
        if meant is None:
            form = (
                "X.Y.Z[aN|bN|rcN]"
                if path == PEP440
                else "X.Y.Z[-alpha.N|-beta.N|-rc.N]"
            )
            errors.append(f"{path} version {version} is not of the form {form}")
        else:
            semver[path] = meant
    if errors:
        return errors
    distinct = sorted(set(semver.values()))
    if len(distinct) > 1:
        listing = ", ".join(f"{path} {version}" for path, version in found.items())
        return [f"the package versions differ: {listing}"]
    version = distinct[0]
    if tag is not None:
        meant = release(tag)
        if meant is None:
            return [
                f"tag {tag} is not a release tag "
                "(vX.Y.Z, or vX.Y.Z-alpha.N, -beta.N or -rc.N)"
            ]
        if meant.version != version:
            return [
                f"tag {tag} does not match the package version {version}"
                f" (expected v{version})"
            ]
    return []


def main(argv: list[str]) -> int:
    """Check, print the outcome, and return the exit status."""
    args = argv[1:]
    show = args[:1] == ["--release"]
    if show:
        args = args[1:]
    if len(args) > 1 or any(arg.startswith("-") for arg in args):
        print(__doc__, file=sys.stderr)
        return 2
    tag = args[0] if args else None
    found = versions()
    errors = problems(found, tag)
    for error in errors:
        print(f"::error::{error}")
    if errors:
        return 1
    version = semver_of(PEP440, found[PEP440])
    if show:
        meant = release(tag if tag is not None else f"v{version}")
        if meant is None:  # problems() accepted the versions, so unreachable
            return 1
        print(f"tag={meant.tag}")
        print(f"version={meant.version}")
        print(f"pypi_version={meant.pypi_version}")
        print(f"dist_tag={meant.dist_tag}")
        print(f"prerelease={'true' if meant.prerelease else 'false'}")
        return 0
    where = f"tag {tag}" if tag else "no tag given"
    print(f"versions agree: {version} in {len(found)} manifests ({where})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
