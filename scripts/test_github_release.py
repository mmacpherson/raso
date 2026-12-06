"""Tests of scripts/github_release.py, with the standard library only.

Run them with ``python3 scripts/test_github_release.py``. ``gh`` is a fake: no
test runs it or reaches GitHub.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import github_release as gr

REPO = "owner/raso"
TAG = "v0.4.0"


class Gh:
    """A fake gh: answers each subcommand from a script and records calls."""

    def __init__(
        self, release: dict | None = None, *, view_error: str = "", **codes: int
    ) -> None:
        """``release`` is what view returns (None: not found)."""
        self.release = release
        self.view_error = view_error
        self.codes = codes
        self.calls: list[list[str]] = []
        self.downloads: dict[str, bytes] = {}

    def __call__(self, command: list[str]) -> tuple[int, str, str]:
        """Answer one gh command."""
        self.calls.append(command)
        sub = command[2]
        code = self.codes.get(sub, 0)
        if sub == "view":
            if self.view_error:
                return 1, "", self.view_error
            if self.release is None:
                return 1, "", "release not found\n"
            return 0, json.dumps(self.release), ""
        if sub == "download" and code == 0:
            name = command[command.index("--pattern") + 1]
            directory = Path(command[command.index("--dir") + 1])
            (directory / name).write_bytes(self.downloads[name])
        return code, "", "boom" if code else ""

    def subcommands(self) -> list[str]:
        """Return the gh subcommands run, in order."""
        return [c[2] for c in self.calls]


class Release(unittest.TestCase):
    """Absent, present, partial and conflicting releases (R2.8)."""

    def setUp(self) -> None:
        """Write three assets."""
        self.dir = Path(tempfile.mkdtemp(dir=Path(__file__).parent))
        self.addCleanup(shutil.rmtree, self.dir)
        self.files = []
        for name in [
            "raso-0.4.0.tar.gz",
            "raso-0.4.0-cp311-abi3-win_amd64.whl",
            "mmacpherson-raso-0.4.0.tgz",
        ]:
            path = self.dir / name
            path.write_bytes(name.encode())
            self.files.append(path)

    def sha(self, path: Path) -> str:
        """Our SHA-256 of a file."""
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def asset(
        self, path: Path, *, digest: bool = True, state: str = "uploaded"
    ) -> dict:
        """Return an asset entry as gh reports it."""
        entry = {"name": path.name, "state": state}
        if digest:
            entry["digest"] = f"sha256:{self.sha(path)}"
        return entry

    def publish(self, gh: Gh, prerelease: bool = False) -> list[Path]:
        """Run publish quietly."""
        with contextlib.redirect_stderr(io.StringIO()):
            return gr.publish(gh, REPO, TAG, prerelease, self.files)

    def test_absent_creates_then_uploads(self) -> None:
        """Not found: create with --verify-tag and no assets, then upload all."""
        gh = Gh(None)
        self.assertEqual(self.publish(gh), self.files)
        self.assertEqual(gh.subcommands(), ["view", "create", "upload"])
        create = gh.calls[1]
        self.assertIn("--verify-tag", create)
        self.assertNotIn("--prerelease", create)
        self.assertNotIn("--clobber", gh.calls[2])

    def test_prerelease_is_marked(self) -> None:
        """A prerelease is created with --prerelease."""
        gh = Gh(None)
        self.publish(gh, prerelease=True)
        self.assertIn("--prerelease", gh.calls[1])

    def test_view_errors_fail(self) -> None:
        """Auth or network failure on view is never "absent"."""
        gh = Gh(None, view_error="HTTP 401: Bad credentials")
        with self.assertRaises(gr.ReleaseError):
            self.publish(gh)
        self.assertEqual(gh.subcommands(), ["view"])

    def test_malformed_view_fails(self) -> None:
        """A view without an assets list is refused."""
        with self.assertRaises(gr.ReleaseError):
            self.publish(Gh({"isDraft": False, "isPrerelease": False}))

    def test_flags_must_be_booleans(self) -> None:
        """A missing or non-boolean isDraft or isPrerelease is refused."""
        for release in (
            {"isPrerelease": False, "assets": []},
            {"isDraft": False, "assets": []},
            {"isDraft": None, "isPrerelease": False, "assets": []},
            {"isDraft": False, "isPrerelease": "false", "assets": []},
        ):
            gh = Gh(release)
            with self.subTest(release=release), self.assertRaises(gr.ReleaseError):
                self.publish(gh)
            self.assertEqual(gh.subcommands(), ["view"])

    def test_draft_is_refused(self) -> None:
        """A draft, complete or partial, fails with recovery steps and no change."""
        for assets in ([], [self.asset(p) for p in self.files]):
            gh = Gh({"isDraft": True, "isPrerelease": False, "assets": assets})
            with self.subTest(n=len(assets)), self.assertRaises(gr.ReleaseError) as e:
                self.publish(gh)
            self.assertIn("gh release delete", str(e.exception))
            self.assertEqual(gh.subcommands(), ["view"])

    def test_view_asks_for_draft(self) -> None:
        """The view requests isDraft."""
        gh = Gh(None)
        self.publish(gh)
        self.assertIn("isDraft,isPrerelease,assets", gh.calls[0])

    def test_complete_release_uploads_nothing(self) -> None:
        """Every asset there with our bytes: nothing to do."""
        gh = Gh(
            {
                "isDraft": False,
                "isPrerelease": False,
                "assets": [self.asset(p) for p in self.files],
            }
        )
        self.assertEqual(self.publish(gh), [])
        self.assertEqual(gh.subcommands(), ["view"])

    def test_partial_release_uploads_the_rest(self) -> None:
        """A rerun after a partial upload uploads only what is missing."""
        gh = Gh(
            {
                "isDraft": False,
                "isPrerelease": False,
                "assets": [self.asset(self.files[0])],
            }
        )
        self.assertEqual(self.publish(gh), self.files[1:])
        self.assertEqual(gh.subcommands(), ["view", "upload"])
        self.assertNotIn(str(self.files[0]), gh.calls[1])

    def test_digest_by_download(self) -> None:
        """Without gh's digest, the asset is downloaded and hashed."""
        gh = Gh(
            {
                "isDraft": False,
                "isPrerelease": False,
                "assets": [self.asset(self.files[0], digest=False)],
            }
        )
        gh.downloads[self.files[0].name] = self.files[0].read_bytes()
        self.assertEqual(self.publish(gh), self.files[1:])
        self.assertEqual(gh.subcommands(), ["view", "download", "upload"])

    def test_conflicts_fail_before_upload(self) -> None:
        """Other bytes, by digest or download, or an unfinished asset: no upload."""
        other = {
            "name": self.files[1].name,
            "digest": "sha256:" + "0" * 64,
            "state": "uploaded",
        }
        unfinished = self.asset(self.files[2], state="starter")
        for assets in (
            [other],
            [unfinished],
            [self.asset(self.files[0], digest=False)],
        ):
            gh = Gh({"isDraft": False, "isPrerelease": False, "assets": assets})
            gh.downloads[self.files[0].name] = b"other bytes"
            with self.subTest(assets=assets), self.assertRaises(gr.ReleaseError):
                self.publish(gh)
            self.assertNotIn("upload", gh.subcommands())

    def test_prerelease_flag_mismatch_fails(self) -> None:
        """An existing release with the other flag is reported, not changed."""
        gh = Gh({"isDraft": False, "isPrerelease": True, "assets": []})
        with self.assertRaises(gr.ReleaseError):
            self.publish(gh, prerelease=False)
        self.assertEqual(gh.subcommands(), ["view"])

    def test_command_failures_fail(self) -> None:
        """create, download and upload failures stop the run."""
        with self.assertRaises(gr.ReleaseError):
            self.publish(Gh(None, create=1))
        with self.assertRaises(gr.ReleaseError):
            self.publish(Gh(None, upload=1))
        gh = Gh(
            {
                "isDraft": False,
                "isPrerelease": False,
                "assets": [self.asset(self.files[0], digest=False)],
            },
            download=1,
        )
        with self.assertRaises(gr.ReleaseError):
            self.publish(gh)

    def test_extra_assets_are_left_alone(self) -> None:
        """An asset this run did not build is reported, not removed or an error."""
        stray = {
            "name": "notes.txt",
            "digest": "sha256:" + "1" * 64,
            "state": "uploaded",
        }
        gh = Gh(
            {
                "isDraft": False,
                "isPrerelease": False,
                "assets": [stray, *(self.asset(p) for p in self.files)],
            }
        )
        self.assertEqual(self.publish(gh), [])

    def test_bad_inputs(self) -> None:
        """No files, or two with one name, are refused before any gh call."""
        gh = Gh(None)
        with self.assertRaises(gr.ReleaseError):
            gr.publish(gh, REPO, TAG, False, [])
        twin = self.dir / "sub"
        twin.mkdir()
        (twin / self.files[0].name).write_bytes(b"x")
        with self.assertRaises(gr.ReleaseError):
            gr.publish(gh, REPO, TAG, False, [self.files[0], twin / self.files[0].name])
        self.assertEqual(gh.calls, [])

    def test_assets_must_be_files(self) -> None:
        """An unexpanded glob, a directory or a missing path: no gh call at all."""
        gh = Gh(None)
        for bad in (self.dir / "*", self.dir, self.dir / "missing.whl"):
            with self.subTest(bad=bad), self.assertRaises(gr.ReleaseError):
                gr.publish(gh, REPO, TAG, False, [*self.files, bad])
        self.assertEqual(gh.calls, [])

    def test_main_annotates_failures(self) -> None:
        """Main exits 1 with an error annotation."""
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            status = gr.main(
                [
                    "github_release.py", "--repo", REPO, "--tag", TAG,
                    "--prerelease", "false", *map(str, self.files),
                ],
                sh=Gh(None, view_error="network down"),
            )  # fmt: skip
        self.assertEqual(status, 1)
        self.assertTrue(out.getvalue().startswith("::error::"))


if __name__ == "__main__":
    unittest.main()
