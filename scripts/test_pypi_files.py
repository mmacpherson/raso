"""Tests of scripts/pypi_files.py, with the standard library only.

Run them with ``python3 scripts/test_pypi_files.py``. Every PyPI response is a
fake: no test opens a network connection.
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

import pypi_files as pf

VERSION = "0.4.0"
WHEELS = [
    f"raso-{VERSION}-cp311-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
    f"raso-{VERSION}-cp311-abi3-manylinux_2_17_aarch64.manylinux2014_aarch64.whl",
    f"raso-{VERSION}-cp311-abi3-macosx_11_0_arm64.whl",
    f"raso-{VERSION}-cp311-abi3-macosx_10_12_x86_64.whl",
    f"raso-{VERSION}-cp311-abi3-win_amd64.whl",
]
SDIST = f"raso-{VERSION}.tar.gz"


class Fake:
    """A scripted fetch: returns (status, body) pairs in turn, or raises."""

    def __init__(self, *responses: tuple[int, bytes] | Exception) -> None:
        """Queue the responses."""
        self.responses = list(responses)
        self.urls: list[str] = []

    def __call__(self, url: str) -> tuple[int, bytes]:
        """Return or raise the next response."""
        self.urls.append(url)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def document(
    entries: dict[str, str], *, name: str = "raso", version: str = VERSION
) -> bytes:
    """Return a PyPI release document listing ``entries`` (filename -> sha256)."""
    return json.dumps(
        {
            "info": {"name": name, "version": version},
            "urls": [
                {"filename": f, "digests": {"sha256": d}} for f, d in entries.items()
            ],
        }
    ).encode()


class Files(unittest.TestCase):
    """The four cases and every failure, before any side effect (R2.7)."""

    def setUp(self) -> None:
        """Write a release's six distributions into a scratch dist/."""
        self.root = Path(tempfile.mkdtemp(dir=Path(__file__).parent))
        self.addCleanup(shutil.rmtree, self.root)
        self.dist = self.root / "dist"
        self.dist.mkdir()
        for name in [SDIST, *WHEELS]:
            (self.dist / name).write_bytes(name.encode())
        self.upload = self.root / "upload"

    def sha(self, name: str) -> str:
        """Our SHA-256 for a file."""
        return hashlib.sha256(name.encode()).hexdigest()

    def run_main(self, fake: Fake, *extra: str) -> tuple[int, str]:
        """Run main over the scratch dist/ and return its status and stdout."""
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            status = pf.main(
                [
                    "pypi_files.py",
                    "--dist",
                    str(self.dist),
                    "--upload-dir",
                    str(self.upload),
                    "--version",
                    VERSION,
                    *extra,
                ],
                get=fake,
            )
        return status, out.getvalue()

    def uploaded(self) -> list[str]:
        """Return the files copied for upload."""
        return (
            sorted(p.name for p in self.upload.iterdir())
            if self.upload.exists()
            else []
        )

    def assert_dist_untouched(self) -> None:
        """dist/ still holds all six files."""
        self.assertEqual(
            sorted(p.name for p in self.dist.iterdir()), sorted([SDIST, *WHEELS])
        )

    def test_url(self) -> None:
        """One GET of the release's JSON."""
        fake = Fake((404, b""))
        self.run_main(fake)
        self.assertEqual(fake.urls, [f"https://pypi.org/pypi/raso/{VERSION}/json"])

    def test_nothing_uploaded_yet(self) -> None:
        """404: every file is copied."""
        self.assertEqual(self.run_main(Fake((404, b""))), (0, "missing=6\n"))
        self.assertEqual(self.uploaded(), sorted([SDIST, *WHEELS]))
        self.assert_dist_untouched()

    def test_all_match(self) -> None:
        """Every file already there with our bytes: missing=0, no copy, success."""
        fake = Fake((200, document({n: self.sha(n) for n in [SDIST, *WHEELS]})))
        self.assertEqual(self.run_main(fake), (0, "missing=0\n"))
        self.assertEqual(self.uploaded(), [])
        self.assert_dist_untouched()

    def test_some_match(self) -> None:
        """Only the missing files are copied; dist/ keeps them all."""
        fake = Fake((200, document({n: self.sha(n) for n in [SDIST, WHEELS[0]]})))
        self.assertEqual(self.run_main(fake), (0, "missing=4\n"))
        self.assertEqual(self.uploaded(), sorted(WHEELS[1:]))
        self.assert_dist_untouched()

    def test_rerun_after_partial_upload_resumes(self) -> None:
        """A second run, after two more files landed, copies only the rest."""
        self.run_main(Fake((200, document({SDIST: self.sha(SDIST)}))))
        shutil.rmtree(self.upload)  # a fresh runner has a fresh upload/
        landed = [SDIST, WHEELS[0], WHEELS[1]]
        status, out = self.run_main(
            Fake((200, document({n: self.sha(n) for n in landed})))
        )
        self.assertEqual((status, out), (0, "missing=3\n"))
        self.assertEqual(self.uploaded(), sorted(WHEELS[2:]))

    def test_extra_remote_files_are_left_alone(self) -> None:
        """A file on PyPI that this run did not build is reported, not an error."""
        entries = {n: self.sha(n) for n in [SDIST, *WHEELS]}
        entries[f"raso-{VERSION}-cp311-abi3-musllinux_1_2_x86_64.whl"] = "0" * 64
        self.assertEqual(
            self.run_main(Fake((200, document(entries)))), (0, "missing=0\n")
        )

    def assert_fails_before_upload(self, fake: Fake, *extra: str) -> None:
        """Assert the run fails with an annotation and copies nothing."""
        status, out = self.run_main(fake, *extra)
        self.assertEqual(status, 1)
        self.assertTrue(out.startswith("::error::"), out)
        self.assertEqual(self.uploaded(), [])
        self.assert_dist_untouched()

    def test_mismatch_fails_before_upload(self) -> None:
        """One file with other bytes stops everything, even with others missing."""
        self.assert_fails_before_upload(Fake((200, document({WHEELS[0]: "f" * 64}))))

    def test_bad_statuses_fail(self) -> None:
        """Auth, rate limit and server errors are failures, not absence."""
        for status in (401, 403, 429, 500, 502):
            with self.subTest(status=status):
                self.assert_fails_before_upload(Fake((status, b"")))

    def test_network_error_fails(self) -> None:
        """A connection failure is a failure."""
        self.assert_fails_before_upload(Fake(OSError("timed out")))

    def test_malformed_documents_fail(self) -> None:
        """Not JSON, no info or urls, an entry without filename or sha256."""
        bodies = [
            b"<html>",
            b"[]",
            json.dumps({"urls": []}).encode(),
            json.dumps({"info": {"name": "raso", "version": VERSION}}).encode(),
            json.dumps(
                {
                    "info": {"name": "raso", "version": VERSION},
                    "urls": [{"filename": SDIST}],
                }
            ).encode(),
            json.dumps(
                {
                    "info": {"name": "raso", "version": VERSION},
                    "urls": [{"digests": {"sha256": "a"}}],
                }
            ).encode(),
            json.dumps(
                {"info": {"name": "raso", "version": VERSION}, "urls": ["x"]}
            ).encode(),
        ]
        for body in bodies:
            with self.subTest(body=body[:40]):
                self.assert_fails_before_upload(Fake((200, body)))

    def test_invalid_entries_fail(self) -> None:
        """Empty filenames, bad digests (also on files we did not build)."""
        info = {"name": "raso", "version": VERSION}
        good = {"filename": SDIST, "digests": {"sha256": self.sha(SDIST)}}
        extra = f"raso-{VERSION}-cp311-abi3-musllinux_1_2_x86_64.whl"
        bad_entries = [
            [{"filename": "", "digests": {"sha256": "0" * 64}}],
            [{"filename": SDIST, "digests": "sha256"}],
            [{"filename": SDIST, "digests": ["x"]}],
            [{"filename": extra, "digests": {"sha256": "not-hex"}}],
            [{"filename": extra, "digests": {"sha256": "A" * 64}}],
            [{"filename": extra, "digests": {"sha256": "0" * 63}}],
            [good, {"filename": extra, "digests": {}}],
        ]
        for urls in bad_entries:
            body = json.dumps({"info": info, "urls": urls}).encode()
            with self.subTest(urls=urls):
                self.assert_fails_before_upload(Fake((200, body)))

    def test_duplicate_filename_cannot_hide_a_conflict(self) -> None:
        """A conflicting entry followed by a matching one for the same file fails."""
        info = {"name": "raso", "version": VERSION}
        urls = [
            {"filename": SDIST, "digests": {"sha256": "f" * 64}},
            {"filename": SDIST, "digests": {"sha256": self.sha(SDIST)}},
        ]
        body = json.dumps({"info": info, "urls": urls}).encode()
        self.assert_fails_before_upload(Fake((200, body)))

    def test_empty_release_is_absent(self) -> None:
        """A 200 with urls [] (no files yet) means every file is missing."""
        self.assertEqual(self.run_main(Fake((200, document({})))), (0, "missing=6\n"))

    def test_other_project_or_version_fails(self) -> None:
        """A document for another project or version is refused."""
        self.assert_fails_before_upload(Fake((200, document({}, name="other"))))
        self.assert_fails_before_upload(Fake((200, document({}, version="0.3.0"))))

    def test_name_normalisation(self) -> None:
        """PyPI's display name is compared after PEP 503 normalisation."""
        self.assertEqual(
            self.run_main(Fake((200, document({}, name="Raso")))), (0, "missing=6\n")
        )

    def test_inventory_must_be_complete(self) -> None:
        """An empty dist/, a missing wheel or a stray file fails before any request."""

        def fails(*extra: str) -> None:
            fake = Fake()
            status, out = self.run_main(fake, *extra)
            self.assertEqual(status, 1)
            self.assertTrue(out.startswith("::error::"), out)
            self.assertEqual(fake.urls, [])  # no request made
            self.assertEqual(self.uploaded(), [])

        (self.dist / WHEELS[0]).unlink()
        fails()
        (self.dist / WHEELS[0]).write_bytes(WHEELS[0].encode())
        (self.dist / "notes.txt").write_text("x")
        fails()
        (self.dist / "notes.txt").unlink()
        for path in self.dist.iterdir():
            path.unlink()
        fails("--sdists", "0", "--wheels", "0")

    def test_wrong_version_files_fail(self) -> None:
        """Distributions of another version do not count."""
        status, _ = self.run_main(Fake(), "--version", "0.4.1")
        self.assertEqual(status, 1)

    def test_upload_dir_must_be_empty(self) -> None:
        """A leftover upload directory is refused."""
        self.upload.mkdir()
        (self.upload / "old.whl").write_bytes(b"x")
        status, _ = self.run_main(Fake((404, b"")))
        self.assertEqual(status, 1)
        self.assertEqual(sorted(p.name for p in self.upload.iterdir()), ["old.whl"])


if __name__ == "__main__":
    unittest.main()
