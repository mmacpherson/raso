"""Tests of scripts/check_tool_pins.py, with the standard library only.

Run them with ``python3 scripts/test_check_tool_pins.py``.
"""

from __future__ import annotations

import unittest

import check_tool_pins as pins

LOCK = """[[package]]
name = "numpy"
version = "2.4.6"

[[package]]
name = "ty"
version = "1.1.0"
"""
CONFIG = """repos:
- repo: https://github.com/astral-sh/ruff-pre-commit
  rev: v0.17.6
  hooks:
  - id: ruff-check
- repo: https://github.com/astral-sh/ty-pre-commit
  rev: v1.1.0
  hooks:
  - id: ty
"""
MAKEFILE = "\tuvx ruff@0.17.6 check .\n\tuvx ruff@0.17.6 format --check .\n"


class CheckToolPins(unittest.TestCase):
    """Equal pins pass; a difference names the file to change."""

    def test_the_repository_agrees(self) -> None:
        """The real files agree."""
        self.assertEqual(
            pins.problems(
                (pins.ROOT / pins.LOCK).read_text(encoding="utf-8"),
                (pins.ROOT / pins.HOOKS).read_text(encoding="utf-8"),
                (pins.ROOT / pins.MAKEFILE).read_text(encoding="utf-8"),
            ),
            [],
        )

    def test_equal_pins_pass(self) -> None:
        """Matching ty and ruff pins give no problem."""
        self.assertEqual(pins.problems(LOCK, CONFIG, MAKEFILE), [])

    def test_a_ty_difference_names_the_hook(self) -> None:
        """An old hook rev is reported with the version to set."""
        found = pins.problems(LOCK, CONFIG.replace("v1.1.0", "v1.0.0"), MAKEFILE)
        self.assertEqual(len(found), 1)
        self.assertIn("rev in .pre-commit-config.yaml to v1.1.0", found[0])

    def test_a_ruff_difference_is_reported(self) -> None:
        """A Makefile ruff that differs from the hook is reported."""
        found = pins.problems(LOCK, CONFIG, MAKEFILE.replace("0.17.6", "0.17.5", 1))
        self.assertEqual(len(found), 1)
        self.assertIn("ruff", found[0])


if __name__ == "__main__":
    unittest.main()
