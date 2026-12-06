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
MAKEFILE = "\tuvx ruff@0.17.6 check .\n\tuvx ruff==0.17.6 format --check .\n"
FILES = {"Makefile": MAKEFILE}


class CheckToolPins(unittest.TestCase):
    """Equal pins pass; every kind of difference is reported by file."""

    def test_the_repository_agrees(self) -> None:
        """The real files agree."""
        self.assertEqual(
            pins.problems(
                (pins.ROOT / pins.LOCK).read_text(encoding="utf-8"),
                (pins.ROOT / pins.HOOKS).read_text(encoding="utf-8"),
                pins.scanned_files(),
            ),
            [],
        )

    def test_equal_pins_pass(self) -> None:
        """Matching ty and ruff pins give no problem, in either spelling."""
        self.assertEqual(pins.problems(LOCK, CONFIG, FILES), [])

    def test_a_ty_difference_names_the_hook(self) -> None:
        """An old hook rev is reported with the version to set."""
        found = pins.problems(LOCK, CONFIG.replace("v1.1.0", "v1.0.0"), FILES)
        self.assertEqual(len(found), 1)
        self.assertIn("ty is 1.1.0 in bindings/python/uv.lock but 1.0.0", found[0])

    def test_a_ruff_difference_is_reported(self) -> None:
        """A command whose ruff differs from the hook is reported."""
        files = {"Makefile": MAKEFILE.replace("0.17.6", "0.17.5", 1)}
        found = pins.problems(LOCK, CONFIG, files)
        self.assertEqual(len(found), 1)
        self.assertIn("ruff", found[0])

    def test_a_second_hook_entry_with_another_rev(self) -> None:
        """Two entries for one repository must agree, whichever comes first."""
        extra = (
            "- repo: https://github.com/astral-sh/ty-pre-commit\n"
            "  rev: v1.0.0\n  hooks:\n  - id: ty\n"
        )
        found = pins.problems(LOCK, CONFIG + extra, FILES)
        self.assertEqual(len(found), 1)
        self.assertIn("2 distinct hook revs", found[0])

    def test_mixed_pin_spellings_are_all_compared(self) -> None:
        """`ruff==Y` on one line counts as much as `ruff@X` on another."""
        files = {"Makefile": MAKEFILE.replace("==0.17.6", "==0.17.5")}
        found = pins.problems(LOCK, CONFIG, files)
        self.assertEqual(len(found), 1)
        self.assertIn("0.17.5, 0.17.6", found[0])

    def test_a_trailing_comment_and_quotes_are_ignored(self) -> None:
        """`rev: v1.1.0 # pinned` and a quoted URL are the same pin."""
        config = CONFIG.replace("rev: v1.1.0", "rev: 'v1.1.0'  # pinned").replace(
            "repo: https://github.com/astral-sh/ty-pre-commit",
            "repo: 'https://github.com/astral-sh/ty-pre-commit/'",
        )
        self.assertEqual(pins.problems(LOCK, config, FILES), [])

    def test_a_workflow_pin_is_checked(self) -> None:
        """A direct pin in a workflow counts like the Makefile's."""
        files = {**FILES, ".github/workflows/ci.yml": "run: uvx ty@1.0.0 check\n"}
        found = pins.problems(LOCK, CONFIG, files)
        self.assertEqual(len(found), 1)
        self.assertIn("ty is 1.0.0, 1.1.0", found[0])

    def test_an_unpinned_command_is_an_error(self) -> None:
        """A command that runs ruff without a version cannot be compared."""
        files = {**FILES, "Makefile": MAKEFILE + "\tuvx ruff check scripts\n"}
        found = pins.problems(LOCK, CONFIG, files)
        self.assertEqual(len(found), 1)
        self.assertIn("Makefile:3 runs ruff without a version", found[0])

    def test_comments_are_not_commands(self) -> None:
        """A whole-line comment naming another version is skipped."""
        files = {"Makefile": "# was uvx ruff@0.16.0\n" + MAKEFILE}
        self.assertEqual(pins.problems(LOCK, CONFIG, files), [])

    def test_a_pin_in_a_comment_is_not_a_pin(self) -> None:
        """Whole-line and trailing comments naming another version are skipped."""
        makefile = "# was ruff@0.16.0\n" + MAKEFILE.replace(
            "check .", "check . # formerly ruff@0.15.0", 1
        )
        self.assertEqual(pins.problems(LOCK, CONFIG, {"Makefile": makefile}), [])

    def test_unpinned_forms_with_flags_or_quotes(self) -> None:
        """`uvx --offline ruff` and `uvx "ruff"` are unpinned commands."""
        for command in ("uvx --offline ruff check .", 'uvx "ruff" check .'):
            files = {"Makefile": MAKEFILE + f"\t{command}\n"}
            found = pins.problems(LOCK, CONFIG, files)
            self.assertEqual(len(found), 1, command)
            self.assertIn("without a version", found[0])


if __name__ == "__main__":
    unittest.main()
