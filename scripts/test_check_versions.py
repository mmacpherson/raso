"""Tests of scripts/check_versions.py, with the standard library only.

Run them with ``python3 scripts/test_check_versions.py``.
"""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

import check_versions as cv


class CheckVersions(unittest.TestCase):
    """The versions agree, a tag must match, and a stray manifest is named."""

    def setUp(self) -> None:
        """Copy the five manifests into a scratch tree."""
        self.root = Path(tempfile.mkdtemp(dir=Path(__file__).parent))
        self.addCleanup(shutil.rmtree, self.root)
        for path in [*cv.TOML, *cv.JSON]:
            (self.root / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(cv.ROOT / path, self.root / path)

    def set_npm_version(self, version: str) -> None:
        """Give the scratch package.json another version."""
        path = self.root / "bindings/wasm/js/package.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data["version"] = version
        path.write_text(json.dumps(data), encoding="utf-8")

    def test_the_repository_agrees(self) -> None:
        """The real manifests agree, with and without their tag."""
        found = cv.versions()
        self.assertEqual(len(found), 5)
        self.assertEqual(cv.problems(found, None), [])
        version = next(iter(found.values()))
        self.assertEqual(cv.problems(found, f"v{version}"), [])

    def test_a_tag_must_match(self) -> None:
        """Another version, or one without its v, is refused."""
        found = cv.versions(self.root)
        version = next(iter(found.values()))
        self.assertIn("does not match", cv.problems(found, "v9.9.9")[0])
        self.assertIn("not a release tag", cv.problems(found, f"v{version}.1")[0])
        self.assertIn("not a release tag", cv.problems(found, version)[0])  # no "v"

    def test_one_manifest_behind_is_named(self) -> None:
        """A manifest left at another version is named with it."""
        self.set_npm_version("0.0.1")
        errors = cv.problems(cv.versions(self.root), None)
        self.assertEqual(len(errors), 1)
        self.assertIn("bindings/wasm/js/package.json 0.0.1", errors[0])

    def set_all(self, semver: str, pep440: str) -> None:
        """Give every scratch manifest a version: semver, or PEP 440 for pyproject."""
        for path in cv.TOML:
            file = self.root / path
            text = file.read_text(encoding="utf-8")
            old = cv.versions(self.root)[path]
            new = pep440 if path == cv.PEP440 else semver
            file.write_text(
                text.replace(f'version = "{old}"', f'version = "{new}"', 1),
                encoding="utf-8",
            )
        self.set_npm_version(semver)

    def test_release_mapping(self) -> None:
        """Each release form maps to its PyPI version, dist-tag and flag."""
        rows = {
            "v0.4.0": ("0.4.0", "0.4.0", "latest", False),
            "v1.10.0": ("1.10.0", "1.10.0", "latest", False),
            "v0.4.0-rc.1": ("0.4.0-rc.1", "0.4.0rc1", "next", True),
            "v0.4.0-rc.0": ("0.4.0-rc.0", "0.4.0rc0", "next", True),
            "v0.4.0-beta.2": ("0.4.0-beta.2", "0.4.0b2", "next", True),
            "v0.4.0-alpha.12": ("0.4.0-alpha.12", "0.4.0a12", "next", True),
        }
        for tag, (version, pypi, dist_tag, pre) in rows.items():
            with self.subTest(tag=tag):
                meant = cv.release(tag)
                self.assertIsNotNone(meant)
                assert meant is not None
                self.assertEqual(
                    (
                        meant.version,
                        meant.pypi_version,
                        meant.dist_tag,
                        meant.prerelease,
                    ),
                    (version, pypi, dist_tag, pre),
                )

    def test_rejected_tags(self) -> None:
        """Forms outside the mapping are refused, not guessed."""
        for tag in [
            "v0.4.0-rc1",
            "v0.4.0-RC.1",
            "v0.4.0-pre.1",
            "v0.4.0+x",
            "v0.4.0-rc.1+x",
            "v0.4.0-rc.01",
            "v0.04.0",
            "v0.4",
            "0.4.0",
            "v0.4.0-bootstrap.0",
            "v0.4.0\n",
            "v0.4.0-rc.1\n",
        ]:
            with self.subTest(tag=tag):
                self.assertIsNone(cv.release(tag))
        # fullmatch: a trailing newline is not accepted in a manifest either.
        self.assertIsNone(cv.semver_of(cv.PEP440, "0.4.0\n"))
        self.assertIsNone(cv.semver_of("Cargo.toml", "0.4.0\n"))

    def test_prerelease_manifests_agree_across_forms(self) -> None:
        """Cargo and npm in semver form and pyproject in PEP 440 agree, with the tag."""
        for semver, pep440 in [
            ("0.4.0-rc.1", "0.4.0rc1"),
            ("0.4.0-beta.2", "0.4.0b2"),
            ("0.4.0-alpha.3", "0.4.0a3"),
        ]:
            with self.subTest(version=semver):
                self.set_all(semver, pep440)
                found = cv.versions(self.root)
                self.assertEqual(cv.problems(found, None), [])
                self.assertEqual(cv.problems(found, f"v{semver}"), [])

    def test_prerelease_mismatch_in_each_manifest(self) -> None:
        """Each manifest out of step, or in the other registry's form, is refused."""
        cases = {
            # pyproject in semver form, which is not its release form
            cv.PEP440: ("0.4.0-rc.1", "not of the form"),
            # a crate in PEP 440 form
            "Cargo.toml": ("0.4.0rc1", "not of the form"),
            "bindings/python/Cargo.toml": ("0.4.0-rc.2", "differ"),
            "bindings/wasm/Cargo.toml": ("0.4.0-beta.1", "differ"),
        }
        for path, (version, message) in cases.items():
            with self.subTest(path=path):
                self.set_all("0.4.0-rc.1", "0.4.0rc1")
                file = self.root / path
                old = cv.versions(self.root)[path]
                file.write_text(
                    file.read_text(encoding="utf-8").replace(
                        f'version = "{old}"', f'version = "{version}"', 1
                    ),
                    encoding="utf-8",
                )
                errors = cv.problems(cv.versions(self.root), None)
                self.assertEqual(len(errors), 1)
                self.assertIn(message, errors[0])
        self.set_all("0.4.0-rc.1", "0.4.0rc1")
        self.set_npm_version("0.4.0rc1")
        errors = cv.problems(cv.versions(self.root), None)
        self.assertIn("bindings/wasm/js/package.json version 0.4.0rc1", errors[0])

    def test_tag_checks_for_prereleases(self) -> None:
        """A stable tag on a prerelease, or a non-release tag, is refused."""
        self.set_all("0.4.0-rc.1", "0.4.0rc1")
        found = cv.versions(self.root)
        self.assertIn("does not match", cv.problems(found, "v0.4.0")[0])
        self.assertIn("does not match", cv.problems(found, "v0.4.0-rc.2")[0])
        self.assertIn("not a release tag", cv.problems(found, "v0.4.0-rc1")[0])


if __name__ == "__main__":
    unittest.main()
