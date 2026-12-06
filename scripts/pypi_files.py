#!/usr/bin/env python3
"""Choose which Python distributions the release still has to upload to PyPI.

    pypi_files.py --dist DIR --upload-dir DIR --version V [--project raso]
                  [--sdists 1] [--wheels 5]

The expected inventory is DIR's files: exactly ``--sdists`` sdists
(``<project>-<V>.tar.gz``) and ``--wheels`` wheels (``<project>-<V>-*.whl``),
never empty. It reads ``GET https://pypi.org/pypi/<project>/<V>/json`` once:

- 404: nothing is uploaded yet; every file is missing.
- 200: each of our files is compared by filename and SHA-256 with the
  release's ``urls``. Equal: already uploaded, skipped. Absent: missing.
  Different: an error. Every entry needs a non-empty filename and a
  64-hex-digit SHA-256, and no filename may appear twice.
- Any other status, a network error, a malformed document (not JSON, no
  ``info`` or ``urls``, an entry without ``filename`` or ``digests.sha256``),
  or another project or version: an error.

The whole comparison is made before anything is copied. On success the
missing files are copied (never moved) into the upload directory, which must
not exist or be empty, and ``missing=N`` is printed for $GITHUB_OUTPUT. With
``missing=0`` the release skips its upload step and the job succeeds. A rerun
after a partial upload compares again and copies only what is still missing.

The standard library only; no credentials are read or sent.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

INDEX = "https://pypi.org/pypi/"
TIMEOUT = 30
NOT_FOUND = 404
OK = 200
SHA256 = re.compile(r"[0-9a-f]{64}")

Fetch = Callable[[str], tuple[int, bytes]]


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


def normalized(name: str) -> str:
    """PEP 503 normalisation of a project name."""
    return re.sub(r"[-_.]+", "-", name).lower()


def sha256_of(path: Path) -> str:
    """Return a file's SHA-256, hex."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inventory(
    dist: Path, project: str, version: str, sdists: int, wheels: int
) -> list[Path]:
    """Return the expected files; raise unless they are exactly the expected kinds."""
    files = sorted(p for p in dist.iterdir() if p.is_file()) if dist.is_dir() else []
    stem = project.replace("-", "_")
    found_sdists = [p for p in files if p.name == f"{stem}-{version}.tar.gz"]
    found_wheels = [
        p
        for p in files
        if p.name.startswith(f"{stem}-{version}-") and p.name.endswith(".whl")
    ]
    others = [p.name for p in files if p not in found_sdists and p not in found_wheels]
    problems = []
    if not files:
        problems.append(f"{dist} holds no distributions")
    if len(found_sdists) != sdists:
        problems.append(f"{len(found_sdists)} sdists for {version}, expected {sdists}")
    if len(found_wheels) != wheels:
        problems.append(f"{len(found_wheels)} wheels for {version}, expected {wheels}")
    if others:
        problems.append(f"unexpected files: {', '.join(others)}")
    if problems:
        raise ReleaseError("; ".join(problems))
    return files


@dataclass(frozen=True)
class Plan:
    """The outcome of the comparison."""

    present: list[str]
    missing: list[Path]


def recorded(fetched: tuple[int, bytes], project: str, version: str) -> dict[str, str]:
    """Return PyPI's filename -> SHA-256 for the release; {} if it has none."""
    status, body = fetched
    if status == NOT_FOUND:
        return {}
    if status != OK:
        raise ReleaseError(
            f"PyPI answered {status} for {project} {version}; not treated as absent"
        )
    try:
        document = json.loads(body)
    except ValueError as error:
        raise ReleaseError(f"PyPI's document is not JSON: {error}") from error
    info = document.get("info") if isinstance(document, dict) else None
    urls = document.get("urls") if isinstance(document, dict) else None
    if not isinstance(info, dict) or not isinstance(urls, list):
        raise ReleaseError("PyPI's document lacks info or urls")
    if (
        normalized(str(info.get("name"))) != normalized(project)
        or info.get("version") != version
    ):
        raise ReleaseError(
            f"PyPI's document is for {info.get('name')} {info.get('version')}, "
            f"not {project} {version}"
        )
    digests: dict[str, str] = {}
    for entry in urls:
        # Every entry is validated, including files this run did not build.
        filename = entry.get("filename") if isinstance(entry, dict) else None
        found = entry.get("digests") if isinstance(entry, dict) else None
        sha256 = found.get("sha256") if isinstance(found, dict) else None
        if not isinstance(filename, str) or not filename:
            raise ReleaseError(
                f"PyPI's document has an entry without a filename: {entry!r}"
            )
        if not isinstance(sha256, str) or not SHA256.fullmatch(sha256):
            raise ReleaseError(
                f"PyPI's document has no valid sha256 for {filename}: {entry!r}"
            )
        if filename in digests:
            raise ReleaseError(f"PyPI's document lists {filename} twice")
        digests[filename] = sha256
    return digests


def plan(get: Fetch, files: list[Path], project: str, version: str) -> Plan:
    """Compare every file with PyPI; raise on any mismatch before deciding anything."""
    url = f"{INDEX}{project}/{version}/json"
    try:
        fetched = get(url)
    except OSError as error:
        raise ReleaseError(f"the PyPI lookup failed: {error}") from error
    remote = recorded(fetched, project, version)
    present, missing, mismatched = [], [], []
    for path in files:
        theirs = remote.get(path.name)
        if theirs is None:
            missing.append(path)
        elif theirs == sha256_of(path):
            present.append(path.name)
        else:
            mismatched.append(f"{path.name} (PyPI {theirs}, ours {sha256_of(path)})")
    if mismatched:
        raise ReleaseError("already on PyPI with other bytes: " + "; ".join(mismatched))
    extra = sorted(set(remote) - {p.name for p in files})
    if extra:
        print(
            f"on PyPI but not in this run (left alone): {', '.join(extra)}",
            file=sys.stderr,
        )
    return Plan(present, missing)


def stage(missing: list[Path], upload_dir: Path) -> None:
    """Copy the missing files into an empty upload directory."""
    if upload_dir.exists() and any(upload_dir.iterdir()):
        raise ReleaseError(f"{upload_dir} is not empty")
    upload_dir.mkdir(parents=True, exist_ok=True)
    for path in missing:
        shutil.copy2(path, upload_dir / path.name)


def main(argv: list[str], get: Fetch = fetch) -> int:
    """Run the comparison; print missing=N, or an error annotation."""
    parser = argparse.ArgumentParser(
        prog="pypi_files.py", description=__doc__.splitlines()[0]
    )
    parser.add_argument("--dist", type=Path, required=True)
    parser.add_argument("--upload-dir", type=Path, required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--project", default="raso")
    parser.add_argument("--sdists", type=int, default=1)
    parser.add_argument("--wheels", type=int, default=5)
    args = parser.parse_args(argv[1:])
    try:
        files = inventory(
            args.dist, args.project, args.version, args.sdists, args.wheels
        )
        decided = plan(get, files, args.project, args.version)
        stage(decided.missing, args.upload_dir)
    except ReleaseError as error:
        print(f"::error::{error}")
        return 1
    for name in decided.present:
        print(f"already on PyPI with the same SHA-256: {name}", file=sys.stderr)
    for path in decided.missing:
        print(f"to upload: {path.name}", file=sys.stderr)
    print(f"missing={len(decided.missing)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
