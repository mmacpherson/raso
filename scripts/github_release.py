#!/usr/bin/env python3
"""Create the GitHub release for a tag, or complete one a failed run left.

    github_release.py --repo OWNER/NAME --tag vX --prerelease true|false FILE...

Through the ``gh`` CLI with the job's token:

0. Every FILE must be a regular file, checked before any gh call, so an
   empty or missing assets directory cannot create an empty release.
1. ``gh release view <tag> --json isDraft,isPrerelease,assets``. "release not
   found" means absent; any other failure stops the run (never treated as
   absent). ``isDraft`` and ``isPrerelease`` must be real booleans.
2. Absent: ``gh release create <tag> --verify-tag --title <tag>
   --generate-notes`` (plus ``--prerelease`` for a prerelease), with no assets.
   ``gh release create`` without ``--draft`` publishes the release at once.
   Present as a draft: the run fails. This workflow never makes drafts, so a
   draft for the tag was made by hand; publishing it would publish notes and
   assets nobody here checked. The error says how to recover: delete the draft
   (``gh release delete <tag>``, which keeps the tag) and re-run the job, or
   publish it by hand after checking it.
   Present and published: its prerelease flag must be the expected one, or
   the run fails and reports it (it is not repaired).
3. Every asset already on the release is compared with our file of that name
   by SHA-256, from the asset's ``digest`` when gh reports one, else by
   downloading it. All comparisons finish before anything is uploaded: a
   different file, or an asset not in the "uploaded" state, fails the run.
4. The missing files are uploaded with ``gh release upload`` (no
   ``--clobber``, so nothing on the release is ever replaced). A rerun after a
   partial upload uploads only what is still missing.

The standard library only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

# Runs a command; returns (exit status, stdout, stderr).
Run = Callable[[list[str]], tuple[int, str, str]]


class ReleaseError(Exception):
    """A condition the release must stop on."""


def run(command: list[str]) -> tuple[int, str, str]:
    """Run a command and capture its output."""
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    return done.returncode, done.stdout, done.stderr


def sha256_of(path: Path) -> str:
    """Return a file's SHA-256, hex."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def view(sh: Run, repo: str, tag: str) -> dict | None:
    """Return the release's prerelease flag and assets, or None if it does not exist."""
    code, out, err = sh(
        [
            "gh",
            "release",
            "view",
            tag,
            "--repo",
            repo,
            "--json",
            "isDraft,isPrerelease,assets",
        ]
    )
    if code != 0:
        if "release not found" in err.lower():
            return None
        raise ReleaseError(f"gh release view {tag} failed ({code}): {err.strip()}")
    try:
        release = json.loads(out)
    except ValueError as error:
        raise ReleaseError(f"gh release view gave no JSON: {error}") from error
    if not isinstance(release, dict) or not isinstance(release.get("assets"), list):
        raise ReleaseError("gh release view gave no assets list")
    for flag in ("isDraft", "isPrerelease"):
        if not isinstance(release.get(flag), bool):
            raise ReleaseError(f"gh release view gave no boolean {flag}")
    return release


def remote_sha256(sh: Run, repo: str, tag: str, asset: dict) -> str:
    """Return an asset's SHA-256, from gh's digest or by downloading it."""
    digest = asset.get("digest")
    if isinstance(digest, str) and digest.startswith("sha256:"):
        return digest.removeprefix("sha256:")
    with tempfile.TemporaryDirectory() as scratch:
        code, _, err = sh(
            [
                "gh", "release", "download", tag, "--repo", repo,
                "--pattern", asset["name"], "--dir", scratch,
            ]
        )  # fmt: skip
        if code != 0:
            raise ReleaseError(
                f"downloading {asset['name']} failed ({code}): {err.strip()}"
            )
        return sha256_of(Path(scratch) / asset["name"])


def missing_assets(
    sh: Run, repo: str, tag: str, assets: list, files: list[Path]
) -> list[Path]:
    """Compare every existing asset with our files; return ours that are absent."""
    by_name = {}
    for asset in assets:
        if not isinstance(asset, dict) or not isinstance(asset.get("name"), str):
            raise ReleaseError(f"an asset without a name: {asset!r}")
        by_name[asset["name"]] = asset
    problems = []
    missing = []
    for path in files:
        asset = by_name.get(path.name)
        if asset is None:
            missing.append(path)
            continue
        if asset.get("state", "uploaded") != "uploaded":
            problems.append(
                f"{path.name} is in state {asset.get('state')!r} on the release"
            )
            continue
        theirs = remote_sha256(sh, repo, tag, asset)
        if theirs != sha256_of(path):
            problems.append(
                f"{path.name} differs (release {theirs}, ours {sha256_of(path)})"
            )
    if problems:
        raise ReleaseError(
            "the release already holds other assets: " + "; ".join(problems)
        )
    extra = sorted(set(by_name) - {p.name for p in files})
    if extra:
        print(
            f"on the release but not in this run (left alone): {', '.join(extra)}",
            file=sys.stderr,
        )
    return missing


def publish(
    sh: Run, repo: str, tag: str, prerelease: bool, files: list[Path]
) -> list[Path]:
    """Create or complete the release; return the files uploaded."""
    if not files:
        raise ReleaseError("no assets given")
    not_files = [str(p) for p in files if not p.is_file()]
    if not_files:
        raise ReleaseError(f"not regular files: {', '.join(not_files)}")
    names = [p.name for p in files]
    if len(set(names)) != len(names):
        raise ReleaseError(f"two assets share a name: {sorted(names)}")
    release = view(sh, repo, tag)
    if release is None:
        command = [
            "gh", "release", "create", tag, "--repo", repo,
            "--title", tag, "--generate-notes", "--verify-tag",
        ]  # fmt: skip
        if prerelease:
            command.append("--prerelease")
        code, _, err = sh(command)
        if code != 0:
            raise ReleaseError(
                f"gh release create {tag} failed ({code}): {err.strip()}"
            )
        missing = list(files)
    elif release["isDraft"]:
        raise ReleaseError(
            f"a draft release exists for {tag}; this workflow never makes drafts, "
            "so it was made by hand and is not published by the workflow. Check it, "
            f"then either delete it (`gh release delete {tag} --repo {repo}`, which "
            "keeps the tag) and re-run this job, or publish it by hand"
        )
    else:
        if release["isPrerelease"] != prerelease:
            raise ReleaseError(
                f"the release {tag} exists with "
                f"prerelease={release.get('isPrerelease')}, "
                f"expected {prerelease}; not changed by the workflow"
            )
        missing = missing_assets(sh, repo, tag, release["assets"], files)
    if missing:
        code, _, err = sh(
            ["gh", "release", "upload", tag, "--repo", repo, *[str(p) for p in missing]]
        )
        if code != 0:
            raise ReleaseError(f"gh release upload failed ({code}): {err.strip()}")
    return missing


def main(argv: list[str], sh: Run = run) -> int:
    """Create or complete the release; print an annotation on failure."""
    parser = argparse.ArgumentParser(
        prog="github_release.py", description=__doc__.splitlines()[0]
    )
    parser.add_argument("--repo", required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--prerelease", choices=["true", "false"], required=True)
    parser.add_argument("files", nargs="*", type=Path)
    args = parser.parse_args(argv[1:])
    try:
        uploaded = publish(
            sh, args.repo, args.tag, args.prerelease == "true", args.files
        )
    except ReleaseError as error:
        print(f"::error::{error}")
        return 1
    print(f"release {args.tag}: uploaded {len(uploaded)} of {len(args.files)} assets")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
