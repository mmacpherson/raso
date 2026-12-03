"""Regenerate every golden fixture in a scratch copy and compare it with the
committed one (`make fixtures-check`). Any difference other than the
`generated` date (and a recorded interpreter version) fails, as does a fixture
that is no longer produced or a new one.

    python3 tests/fixtures/generate/check_fixtures.py
"""

import json
import pathlib
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[3]
# Directories holding generated fixtures and their generators.
TREES = [pathlib.Path("tests/fixtures"), pathlib.Path("tests/umap_helpers")]
# Transcribed by hand from an upstream test, so no generator writes them.
BY_HAND = {"tests/fixtures/mds/multivariatestats_issue10_input.json"}
# Recorded for information, and different between interpreter patch releases.
IGNORED_KEYS = ["generated", "python"]


def fixtures(root):
    return {
        str(p.relative_to(root)): p
        for tree in TREES
        for p in (root / tree).rglob("*.json")
    }


def content(path):
    record = json.loads(path.read_text())
    for key in IGNORED_KEYS:
        record.pop(key, None)
    return record


def main():
    committed = fixtures(ROOT)
    with tempfile.TemporaryDirectory(prefix="raso-fixtures-") as directory:
        scratch = pathlib.Path(directory)
        for tree in TREES:
            shutil.copytree(
                ROOT / tree,
                scratch / tree,
                ignore=shutil.ignore_patterns("__pycache__"),
            )
        # Start without them, so that a fixture nothing writes any more shows up.
        for name, path in fixtures(scratch).items():
            if name not in BY_HAND:
                path.unlink()
        script = scratch / "tests/fixtures/generate/regenerate.sh"
        subprocess.run(["bash", str(script), str(scratch)], check=True)
        fresh = fixtures(scratch)
        problems = [
            f"not regenerated: {n}" for n in sorted(committed.keys() - fresh.keys())
        ]
        problems += [
            f"not committed: {n}" for n in sorted(fresh.keys() - committed.keys())
        ]
        for name in sorted(committed.keys() & fresh.keys()):
            old, new = content(committed[name]), content(fresh[name])
            if old != new:
                keys = sorted(
                    k for k in old.keys() | new.keys() if old.get(k) != new.get(k)
                )
                problems.append(f"differs: {name} ({', '.join(keys)})")
    if problems:
        print("\n".join(problems))
        sys.exit(f"{len(problems)} fixture problems")
    print(f"all {len(committed)} fixtures reproduced")


if __name__ == "__main__":
    main()
