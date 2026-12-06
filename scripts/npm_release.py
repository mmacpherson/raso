#!/usr/bin/env python3
"""The npm side of the release workflow: inspect the tarball, and the registry lookups.

    npm_release.py inspect <tgz> --version V
    npm_release.py check   <tgz> --version V --dist-tag T
    npm_release.py verify  <tgz> --version V --dist-tag T [--tries 5] [--wait 30]
    npm_release.py npm-version

``inspect`` (build-npm) checks the packed package.json (name, version, not
private, public access) and prints ``integrity=sha512-…`` for $GITHUB_OUTPUT.

``check`` (publish-npm, before publishing) reads the package document,
``GET https://registry.npmjs.org/<name with / as %2f>``, once:

- 404, or 200 without the version: print ``action=publish``.
- 200 with the version, our integrity, and the dist-tag on it: print
  ``action=skip`` (these bytes are published and tagged; provenance is
  reported, not required).
- 200 with the version and another integrity, or the dist-tag elsewhere: fail
  and report. The workflow never repairs a tag.
- Any other status, a network error, or a malformed document: fail. Never
  "absent".

``verify`` (after ``npm publish``) repeats the lookup until the version
carries our integrity and the dist-tag points at it, up to ``--tries`` times
``--wait`` seconds apart. Only "not visible yet" (absent, or the tag not yet
moved) is retried; anything else fails at once.

``npm-version`` fails unless ``npm --version`` is at least 11.5.1, trusted
publishing's minimum (https://docs.npmjs.com/trusted-publishers/).

The publish command itself is in release.yml's publish-npm job, not here. The
standard library only; no credentials are read or sent.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

REGISTRY = "https://registry.npmjs.org/"
TIMEOUT = 30
NOT_FOUND = 404
OK = 200
SEMVER_PARTS = 3
MIN_NPM = (11, 5, 1)

# (status, body) for a GET; raises OSError on a network failure.
Fetch = Callable[[str], tuple[int, bytes]]


def log(message: str) -> None:
    """Report progress on stderr; stdout carries only key=value lines."""
    print(message, file=sys.stderr)


class ReleaseError(Exception):
    """A condition the release must stop on."""


def fetch(url: str) -> tuple[int, bytes]:
    """GET ``url`` with no credentials; return the status and body."""
    request = urllib.request.Request(url, headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def document_url(name: str) -> str:
    """Return the package document's URL: a scoped name's / is encoded."""
    return REGISTRY + name.replace("/", "%2f")


def integrity_of(path: Path) -> str:
    """Return the tarball's integrity string, as npm records it (sha512, base64)."""
    digest = hashlib.sha512(path.read_bytes()).digest()
    return "sha512-" + base64.b64encode(digest).decode("ascii")


def packed_manifest(path: Path) -> dict:
    """Return the package.json inside an npm tarball."""
    with tarfile.open(path, "r:gz") as tar:
        try:
            handle = tar.extractfile("package/package.json")
        except KeyError:
            handle = None
        if handle is None:
            raise ReleaseError(f"{path.name} has no package/package.json")
        try:
            manifest = json.loads(handle.read())
        except ValueError as error:
            raise ReleaseError(f"{path.name}'s package.json is not JSON") from error
    if not isinstance(manifest, dict):
        raise ReleaseError(f"{path.name}'s package.json is not an object")
    return manifest


def package_name(path: Path) -> str:
    """Return the packed package's name; raise unless it is a non-empty string."""
    name = packed_manifest(path).get("name")
    if not isinstance(name, str) or not name:
        raise ReleaseError(f"{path.name}'s package.json has no name")
    return name


def inspect(path: Path, version: str) -> list[str]:
    """Describe what is wrong with the tarball's manifest for this release."""
    manifest = packed_manifest(path)
    errors = []
    if manifest.get("version") != version:
        errors.append(
            f"the tarball is version {manifest.get('version')}, the release {version}"
        )
    if "private" in manifest:
        errors.append(
            "the tarball's package.json sets private; npm refuses to publish it"
        )
    if (manifest.get("publishConfig") or {}).get("access") != "public":
        errors.append('the tarball\'s package.json lacks publishConfig.access "public"')
    if not manifest.get("name"):
        errors.append("the tarball's package.json has no name")
    return errors


@dataclass(frozen=True)
class State:
    """What the registry holds for one version."""

    kind: str  # "absent" | "published" | "tag-elsewhere"
    detail: str
    provenance: bool = False


def state(
    fetched: tuple[int, bytes], name: str, version: str, integrity: str, dist_tag: str
) -> State:
    """Classify one package-document response; raise ReleaseError on anything unsafe."""
    status, body = fetched
    if status == NOT_FOUND:
        return State("absent", f"{name} is not on the registry")
    if status != OK:
        raise ReleaseError(
            f"the registry answered {status} for {name}; not treated as absent"
        )
    try:
        document = json.loads(body)
    except ValueError as error:
        raise ReleaseError(
            f"the registry's document for {name} is not JSON: {error}"
        ) from error
    if not isinstance(document, dict) or document.get("name") != name:
        raise ReleaseError(f"the registry's document is not {name}'s")
    versions = document.get("versions")
    tags = document.get("dist-tags")
    if not isinstance(versions, dict) or not isinstance(tags, dict):
        raise ReleaseError(
            f"the registry's document for {name} lacks versions or dist-tags"
        )
    if not all(isinstance(v, str) for v in tags.values()):
        raise ReleaseError(f"the registry's dist-tags for {name} are malformed")
    # Absent means no such key; a key with a malformed entry is an error.
    if version not in versions:
        return State("absent", f"{name}@{version} is not published")
    entry = versions[version]
    dist = entry.get("dist") if isinstance(entry, dict) else None
    if not isinstance(dist, dict):
        raise ReleaseError(f"the registry's entry for {name}@{version} is malformed")
    recorded = dist.get("integrity")
    if not isinstance(recorded, str) or not recorded:
        raise ReleaseError(f"{name}@{version} has no recorded integrity")
    if recorded != integrity:
        raise ReleaseError(
            f"{name}@{version} is published with other bytes: "
            f"registry {recorded}, ours {integrity}"
        )
    provenance = bool(dist.get("attestations"))
    if tags.get(dist_tag) != version:
        return State(
            "tag-elsewhere",
            f"{name}@{version} is published with our bytes, but dist-tag "
            f"{dist_tag} is {tags.get(dist_tag)!r} "
            f"(all tags: {json.dumps(tags, sort_keys=True)})",
            provenance,
        )
    return State(
        "published",
        f"{name}@{version} is published with our bytes as {dist_tag}",
        provenance,
    )


def lookup(get: Fetch, name: str, version: str, integrity: str, dist_tag: str) -> State:
    """Fetch the package document once and classify it."""
    try:
        fetched = get(document_url(name))
    except OSError as error:
        raise ReleaseError(f"the registry lookup failed: {error}") from error
    return state(fetched, name, version, integrity, dist_tag)


def check(get: Fetch, name: str, version: str, integrity: str, dist_tag: str) -> str:
    """Before publishing: return "publish" or "skip"; raise to stop the release."""
    found = lookup(get, name, version, integrity, dist_tag)
    log(found.detail)
    if found.kind == "absent":
        return "publish"
    if found.kind == "tag-elsewhere":
        raise ReleaseError(
            found.detail + ". The workflow does not move tags: run "
            f"`npm dist-tag add {name}@{version} {dist_tag}` by hand if it should."
        )
    log(f"provenance attestations recorded: {'yes' if found.provenance else 'no'}")
    return "skip"


def verify(
    get: Fetch,
    name: str,
    version: str,
    integrity: str,
    dist_tag: str,
    *,
    tries: int,
    wait: float,
    sleep: Callable[[float], None] = time.sleep,
) -> State:
    """After publishing: wait until the version and its tag are visible."""
    for attempt in range(1, tries + 1):
        found = lookup(get, name, version, integrity, dist_tag)
        log(f"attempt {attempt}/{tries}: {found.detail}")
        if found.kind == "published":
            log(
                "provenance attestations recorded: "
                f"{'yes' if found.provenance else 'no'}"
            )
            return found
        if attempt < tries:
            sleep(wait)
    raise ReleaseError(
        f"{name}@{version} with dist-tag {dist_tag} not visible after {tries} lookups"
    )


def npm_version_ok(text: str) -> bool:
    """Return whether an ``npm --version`` output is at least MIN_NPM."""
    try:
        parts = tuple(int(p) for p in text.strip().split("-")[0].split("."))
    except ValueError:
        return False
    return len(parts) == SEMVER_PARTS and parts >= MIN_NPM


def main(argv: list[str], get: Fetch = fetch) -> int:
    """Run one subcommand; print errors as GitHub annotations."""
    parser = argparse.ArgumentParser(
        prog="npm_release.py", description=__doc__.splitlines()[0]
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("inspect", "check", "verify"):
        each = sub.add_parser(command)
        each.add_argument("tarball", type=Path)
        each.add_argument("--version", required=True)
        if command != "inspect":
            each.add_argument("--dist-tag", required=True)
        if command == "verify":
            each.add_argument("--tries", type=int, default=5)
            each.add_argument("--wait", type=float, default=30.0)
    sub.add_parser("npm-version")
    args = parser.parse_args(argv[1:])
    try:
        if args.command == "npm-version":
            text = subprocess.run(
                ["npm", "--version"], check=True, capture_output=True, text=True
            ).stdout
            if not npm_version_ok(text):
                raise ReleaseError(
                    f"npm {text.strip()} is older than trusted publishing's 11.5.1"
                )
            log(f"npm {text.strip()}")
            return 0
        name = package_name(args.tarball)
        integrity = integrity_of(args.tarball)
        if args.command == "inspect":
            errors = inspect(args.tarball, args.version)
            if errors:
                raise ReleaseError("; ".join(errors))
            print(f"integrity={integrity}")
            print(f"name={name}")
            return 0
        if args.command == "check":
            print(f"action={check(get, name, args.version, integrity, args.dist_tag)}")
            return 0
        verify(
            get, name, args.version, integrity, args.dist_tag,
            tries=args.tries, wait=args.wait,
        )  # fmt: skip
        return 0
    except ReleaseError as error:
        print(f"::error::{error}")
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
