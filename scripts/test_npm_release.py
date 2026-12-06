"""Tests of scripts/npm_release.py, with the standard library only.

Run them with ``python3 scripts/test_npm_release.py``. Every registry response
is a fake: no test opens a network connection.
"""

from __future__ import annotations

import contextlib
import io
import json
import shutil
import tarfile
import tempfile
import unittest
from pathlib import Path

import npm_release as nr

NAME = "@mmacpherson/raso"
VERSION = "0.4.0"
TAG = "latest"


def make_tarball(directory: Path, manifest: dict | None) -> Path:
    """Write an npm-style tarball holding ``manifest`` as package/package.json."""
    path = directory / "pkg.tgz"
    with tarfile.open(path, "w:gz") as tar:
        if manifest is not None:
            data = json.dumps(manifest).encode()
            info = tarfile.TarInfo("package/package.json")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        readme = b"# readme\n"
        info = tarfile.TarInfo("package/README.md")
        info.size = len(readme)
        tar.addfile(info, io.BytesIO(readme))
    return path


GOOD = {"name": NAME, "version": VERSION, "publishConfig": {"access": "public"}}


def document(
    integrity: str | None,
    *,
    tags: dict | None = None,
    attest: bool = False,
    version: str = VERSION,
) -> bytes:
    """Return a package document holding ``version`` with ``integrity``."""
    dist: dict = {}
    if integrity is not None:
        dist["integrity"] = integrity
    if attest:
        dist["attestations"] = {"url": "https://example.invalid/att", "provenance": {}}
    return json.dumps(
        {
            "name": NAME,
            "dist-tags": {"latest": version} if tags is None else tags,
            "versions": {version: {"dist": dist}},
        }
    ).encode()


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


class Tarball(unittest.TestCase):
    """The tarball's manifest and integrity."""

    def setUp(self) -> None:
        """Make a scratch directory."""
        self.dir = Path(tempfile.mkdtemp(dir=Path(__file__).parent))
        self.addCleanup(shutil.rmtree, self.dir)

    def test_integrity_is_npm_form(self) -> None:
        """sha512, base64, prefixed as npm records it."""
        path = self.dir / "x"
        path.write_bytes(b"abc")
        self.assertEqual(
            nr.integrity_of(path),
            "sha512-3a81oZNherrMQXNJriBBMRLm+k6JqX6iCp7u5ktV05ohkpkqJ0/BqDa6PCOj/uu9RU1EI2Q86A4qmslPpUyknw==",
        )

    def test_good_manifest(self) -> None:
        """A public, non-private manifest at the release version passes."""
        self.assertEqual(nr.inspect(make_tarball(self.dir, GOOD), VERSION), [])

    def test_bad_manifests(self) -> None:
        """Private, no public access, another version, no name: each is named."""
        cases = {
            "private": ({**GOOD, "private": True}, "private"),
            "access": (
                {k: v for k, v in GOOD.items() if k != "publishConfig"},
                "publishConfig",
            ),
            "restricted": (
                {**GOOD, "publishConfig": {"access": "restricted"}},
                "publishConfig",
            ),
            "version": ({**GOOD, "version": "0.3.0"}, "version 0.3.0"),
            "name": ({k: v for k, v in GOOD.items() if k != "name"}, "no name"),
        }
        for label, (manifest, message) in cases.items():
            with self.subTest(label):
                errors = nr.inspect(make_tarball(self.dir, manifest), VERSION)
                self.assertEqual(len(errors), 1)
                self.assertIn(message, errors[0])

    def test_no_manifest(self) -> None:
        """A tarball without package/package.json is an error."""
        with self.assertRaises(nr.ReleaseError):
            nr.inspect(make_tarball(self.dir, None), VERSION)


class State(unittest.TestCase):
    """Each registry response, classified (R2.5)."""

    integrity = "sha512-ours"

    def classify(self, status: int, body: bytes) -> nr.State:
        """Classify one response for the release."""
        return nr.state((status, body), NAME, VERSION, self.integrity, TAG)

    def test_404_is_absent(self) -> None:
        """No package at all: publish."""
        self.assertEqual(self.classify(404, b"{}").kind, "absent")

    def test_other_statuses_fail(self) -> None:
        """401, 403, 429 and 5xx are failures, never absence."""
        for status in (301, 401, 403, 429, 500, 503):
            with self.subTest(status=status), self.assertRaises(nr.ReleaseError):
                self.classify(status, b"")

    def test_malformed_documents_fail(self) -> None:
        """Not JSON, another package, no versions or no dist-tags: failures."""
        bodies = [
            b"<html>",
            b"[]",
            json.dumps({"name": "other", "versions": {}, "dist-tags": {}}).encode(),
            json.dumps({"name": NAME, "dist-tags": {}}).encode(),
            json.dumps({"name": NAME, "versions": {}}).encode(),
        ]
        for body in bodies:
            with self.subTest(body=body), self.assertRaises(nr.ReleaseError):
                self.classify(200, body)

    def test_malformed_version_entries_fail(self) -> None:
        """A version key that is present but null, not an object, or without dist."""
        for entry in (None, "x", [], {}, {"dist": None}, {"dist": "x"}):
            body = json.dumps(
                {"name": NAME, "dist-tags": {}, "versions": {VERSION: entry}}
            ).encode()
            with self.subTest(entry=entry), self.assertRaises(nr.ReleaseError):
                self.classify(200, body)

    def test_malformed_integrity_or_tags_fail(self) -> None:
        """An empty integrity, or a dist-tag that is not a version string."""
        with self.assertRaises(nr.ReleaseError):
            self.classify(200, document(""))
        with self.assertRaises(nr.ReleaseError):
            self.classify(200, document(self.integrity, tags={"latest": None}))

    def test_version_absent(self) -> None:
        """The package exists without this version (the placeholder case): publish."""
        found = self.classify(200, document(self.integrity, version="0.0.0-stage"))
        self.assertEqual(found.kind, "absent")

    def test_missing_integrity_fails(self) -> None:
        """A version without a recorded integrity is a failure."""
        with self.assertRaises(nr.ReleaseError):
            self.classify(200, document(None))

    def test_other_bytes_fail(self) -> None:
        """Another integrity is a failure naming both."""
        with self.assertRaises(nr.ReleaseError) as caught:
            self.classify(200, document("sha512-theirs"))
        self.assertIn("sha512-theirs", str(caught.exception))
        self.assertIn(self.integrity, str(caught.exception))

    def test_tag_elsewhere(self) -> None:
        """Our bytes, but the dist-tag on another version or missing."""
        for tags in ({"latest": "0.3.0"}, {"next": VERSION}, {}):
            with self.subTest(tags=tags):
                found = self.classify(200, document(self.integrity, tags=tags))
                self.assertEqual(found.kind, "tag-elsewhere")

    def test_published(self) -> None:
        """Our bytes with the tag on them; provenance is reported, not required."""
        plain = self.classify(200, document(self.integrity))
        self.assertEqual((plain.kind, plain.provenance), ("published", False))
        attested = self.classify(200, document(self.integrity, attest=True))
        self.assertEqual((attested.kind, attested.provenance), ("published", True))


class Lookups(unittest.TestCase):
    """check and verify over scripted responses."""

    integrity = "sha512-ours"

    def test_url_encodes_the_scope(self) -> None:
        """The scoped name's slash is encoded."""
        fake = Fake((404, b""))
        nr.lookup(fake, NAME, VERSION, self.integrity, TAG)
        self.assertEqual(fake.urls, ["https://registry.npmjs.org/@mmacpherson%2fraso"])

    def test_network_error_fails(self) -> None:
        """A connection failure is a failure, never absence."""
        with self.assertRaises(nr.ReleaseError):
            nr.check(Fake(OSError("timed out")), NAME, VERSION, self.integrity, TAG)

    def test_check_actions(self) -> None:
        """Absent publishes, published skips, tag elsewhere and other bytes fail."""
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(
                nr.check(Fake((404, b"")), NAME, VERSION, self.integrity, TAG),
                "publish",
            )
            self.assertEqual(
                nr.check(
                    Fake((200, document(self.integrity))),
                    NAME,
                    VERSION,
                    self.integrity,
                    TAG,
                ),
                "skip",
            )
            with self.assertRaises(nr.ReleaseError) as caught:
                nr.check(
                    Fake((200, document(self.integrity, tags={"latest": "0.3.0"}))),
                    NAME,
                    VERSION,
                    self.integrity,
                    TAG,
                )
            self.assertIn("npm dist-tag add", str(caught.exception))
            with self.assertRaises(nr.ReleaseError):
                nr.check(
                    Fake((200, document("sha512-x"))),
                    NAME,
                    VERSION,
                    self.integrity,
                    TAG,
                )

    def test_verify_waits_for_visibility(self) -> None:
        """Absent, then tag not moved, then published: two sleeps, success."""
        waits: list[float] = []
        fake = Fake(
            (404, b""),
            (200, document(self.integrity, tags={"latest": "0.3.0"})),
            (200, document(self.integrity, attest=True)),
        )
        with contextlib.redirect_stderr(io.StringIO()):
            found = nr.verify(
                fake, NAME, VERSION, self.integrity, TAG,
                tries=5, wait=30, sleep=waits.append,
            )  # fmt: skip
        self.assertEqual(found.kind, "published")
        self.assertEqual(waits, [30, 30])

    def test_verify_gives_up(self) -> None:
        """Never visible: fails after the last try, without a final sleep."""
        waits: list[float] = []
        with (
            contextlib.redirect_stderr(io.StringIO()),
            self.assertRaises(nr.ReleaseError),
        ):
            nr.verify(
                Fake(*[(404, b"")] * 3),
                NAME,
                VERSION,
                self.integrity,
                TAG,
                tries=3,
                wait=1,
                sleep=waits.append,
            )
        self.assertEqual(waits, [1, 1])

    def test_verify_stops_on_errors(self) -> None:
        """Other bytes, a bad status or a network error end verification at once."""
        for response in [(200, document("sha512-x")), (503, b""), OSError("reset")]:
            fake = Fake(response, (200, document(self.integrity)))
            with (
                self.subTest(response=repr(response)[:40]),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(nr.ReleaseError),
            ):
                nr.verify(
                    fake, NAME, VERSION, self.integrity, TAG,
                    tries=5, wait=0, sleep=lambda _: None,
                )  # fmt: skip
            # The good answer queued after the failure was never fetched.
            self.assertEqual(len(fake.responses), 1)


class Command(unittest.TestCase):
    """The command line, end to end over a fake fetch."""

    def setUp(self) -> None:
        """Make a scratch tarball."""
        self.dir = Path(tempfile.mkdtemp(dir=Path(__file__).parent))
        self.addCleanup(shutil.rmtree, self.dir)
        self.tgz = make_tarball(self.dir, GOOD)
        self.integrity = nr.integrity_of(self.tgz)

    def run_main(self, argv: list[str], fake: Fake | None = None) -> tuple[int, str]:
        """Run main and return its status and stdout."""
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            status = nr.main(["npm_release.py", *argv], get=fake or Fake())
        return status, out.getvalue()

    def test_inspect_prints_integrity(self) -> None:
        """Inspect prints key=value lines only."""
        status, out = self.run_main(["inspect", str(self.tgz), "--version", VERSION])
        self.assertEqual(status, 0)
        self.assertEqual(
            out.splitlines(), [f"integrity={self.integrity}", f"name={NAME}"]
        )

    def test_check_prints_action(self) -> None:
        """Check prints action=publish or action=skip, nothing else on stdout."""
        argv = ["check", str(self.tgz), "--version", VERSION, "--dist-tag", TAG]
        self.assertEqual(self.run_main(argv, Fake((404, b""))), (0, "action=publish\n"))
        self.assertEqual(
            self.run_main(argv, Fake((200, document(self.integrity)))),
            (0, "action=skip\n"),
        )

    def test_name_required(self) -> None:
        """A tarball without a usable name is refused before any request."""
        for manifest in (
            {"version": VERSION},
            {"name": "", "version": VERSION},
            {"name": 7, "version": VERSION},
        ):
            tgz = make_tarball(self.dir, manifest)
            fake = Fake()
            for command in ("check", "verify"):
                argv = [command, str(tgz), "--version", VERSION, "--dist-tag", TAG]
                with self.subTest(manifest=manifest, command=command):
                    status, out = self.run_main(argv, fake)
                    self.assertEqual(status, 1)
                    self.assertTrue(out.startswith("::error::"))
            self.assertEqual(fake.urls, [])

    def test_errors_are_annotations(self) -> None:
        """A failure exits 1 with a GitHub error annotation."""
        argv = ["check", str(self.tgz), "--version", VERSION, "--dist-tag", TAG]
        status, out = self.run_main(argv, Fake((500, b"")))
        self.assertEqual(status, 1)
        self.assertTrue(out.startswith("::error::"))

    def test_npm_versions(self) -> None:
        """11.5.1 and later pass; earlier, or unparsable, fail."""
        for text, ok in [
            ("11.5.1\n", True),
            ("11.21.3", True),
            ("12.0.0", True),
            ("11.5.0", False),
            ("10.9.2", False),
            ("11.6", False),
            ("", False),
            ("11.6.0-pre.1", True),
        ]:
            with self.subTest(text=text):
                self.assertEqual(nr.npm_version_ok(text), ok)


if __name__ == "__main__":
    unittest.main()
