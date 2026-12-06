#!/usr/bin/env python3
"""Check that built Python distributions carry the licence files.

    python3 scripts/check_python_dist.py DIST...

Each DIST is a wheel (.whl) or an sdist (.tar.gz). A wheel must hold
LICENSE and THIRD_PARTY_NOTICES under .dist-info/licenses/licenses/ and an
sdist under licenses/, as pyproject.toml's license-files ships them; both
must name them in License-File metadata, and each file must equal the
repository's: bindings/python/licenses/LICENSE must equal the root LICENSE,
and THIRD_PARTY_NOTICES is the one scripts/third_party_notices.py writes
(its --check says whether that is current). It uses the standard library
only.
"""

from __future__ import annotations

import sys
import tarfile
import zipfile
from email.parser import HeaderParser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LICENSES = ROOT / "bindings/python/licenses"
NAMES = ("LICENSE", "THIRD_PARTY_NOTICES")


def wheel_files(path: Path) -> tuple[dict[str, bytes], str]:
    """Return a wheel's licence files by name, and its METADATA."""
    with zipfile.ZipFile(path) as wheel:
        names = wheel.namelist()
        info = next(
            n.split("/")[0] for n in names if n.split("/")[0].endswith(".dist-info")
        )
        found = {
            name: wheel.read(f"{info}/licenses/licenses/{name}")
            for name in NAMES
            if f"{info}/licenses/licenses/{name}" in names
        }
        return found, wheel.read(f"{info}/METADATA").decode()


def sdist_files(path: Path) -> tuple[dict[str, bytes], str]:
    """Return an sdist's licence files by name, and its PKG-INFO."""
    with tarfile.open(path) as sdist:
        top = sdist.getnames()[0].split("/")[0]

        def read(member: str) -> bytes | None:
            try:
                handle = sdist.extractfile(f"{top}/{member}")
            except KeyError:
                return None
            return handle.read() if handle else None

        found = {
            name: data
            for name in NAMES
            if (data := read(f"licenses/{name}")) is not None
        }
        return found, (read("PKG-INFO") or b"").decode()


def check(path: Path) -> list[str]:
    """Return what is wrong with one distribution's licence files."""
    if path.suffix == ".whl":
        found, metadata = wheel_files(path)
    elif path.name.endswith(".tar.gz"):
        found, metadata = sdist_files(path)
    else:
        return [f"{path.name}: not a wheel or an sdist"]
    problems = []
    declared = HeaderParser().parsestr(metadata).get_all("License-File") or []
    for name in NAMES:
        if name not in found:
            problems.append(f"{path.name}: no {name}")
        elif found[name] != (LICENSES / name).read_bytes():
            problems.append(
                f"{path.name}: {name} differs from bindings/python/licenses/{name}"
            )
        if f"licenses/{name}" not in declared:
            problems.append(
                f"{path.name}: no License-File: licenses/{name} in its metadata"
            )
    return problems


def main(argv: list[str]) -> int:
    """Check each distribution named; print one line per problem."""
    paths = argv[1:]
    if not paths:
        print(__doc__, file=sys.stderr)
        return 2
    problems = []
    if (LICENSES / "LICENSE").read_bytes() != (ROOT / "LICENSE").read_bytes():
        problems.append("bindings/python/licenses/LICENSE differs from LICENSE")
    for arg in paths:
        problems += check(Path(arg))
    for problem in problems:
        print(problem, file=sys.stderr)
    if not problems:
        print(f"licence files present and current in {len(paths)} distribution(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
