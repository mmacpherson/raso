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
        self.assertIn("does not match", cv.problems(found, f"v{version}.1")[0])
        self.assertIn("does not match", cv.problems(found, version)[0])  # no "v"

    def test_one_manifest_behind_is_named(self) -> None:
        """A manifest left at another version is named with it."""
        self.set_npm_version("0.0.1")
        errors = cv.problems(cv.versions(self.root), None)
        self.assertEqual(len(errors), 1)
        self.assertIn("bindings/wasm/js/package.json 0.0.1", errors[0])


if __name__ == "__main__":
    unittest.main()
