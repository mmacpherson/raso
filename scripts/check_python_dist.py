#!/usr/bin/env python3
"""Check that built Python distributions carry the licence files and metadata.

    python3 scripts/check_python_dist.py DIST...

Each DIST is a wheel (.whl) or an sdist (.tar.gz). Each must hold exactly
LICENSE and THIRD_PARTY_NOTICES under its licence directory
(.dist-info/licenses/licenses/ in a wheel, licenses/ in an sdist), as
pyproject.toml's license-files ships them, each equal to the repository's
bindings/python/licenses/ copy; its metadata must name exactly those two in
License-File, give pyproject.toml's licence as License-Expression, and carry
no licence classifier. bindings/python/licenses/ must hold exactly those two
files, and its LICENSE must equal the root LICENSE. Whether
THIRD_PARTY_NOTICES and the licence expression are current is
scripts/third_party_notices.py's --check. It uses the standard library only.
"""

from __future__ import annotations

import sys
import tarfile
import tomllib
import zipfile
from email.parser import HeaderParser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LICENSES = ROOT / "bindings/python/licenses"
PYPROJECT = ROOT / "bindings/python/pyproject.toml"
NAMES = ("LICENSE", "THIRD_PARTY_NOTICES")
DECLARED = sorted(f"licenses/{name}" for name in NAMES)


def wheel_files(path: Path) -> tuple[dict[str, bytes], str]:
    """Return every file under a wheel's licence directory, and its METADATA."""
    with zipfile.ZipFile(path) as wheel:
        names = wheel.namelist()
        info = next(
            n.split("/")[0] for n in names if n.split("/")[0].endswith(".dist-info")
        )
        prefix = f"{info}/licenses/"
        found = {
            name.removeprefix(prefix): wheel.read(name)
            for name in names
            if name.startswith(prefix) and not name.endswith("/")
        }
        return found, wheel.read(f"{info}/METADATA").decode()


def sdist_files(path: Path) -> tuple[dict[str, bytes], str]:
    """Return every file under an sdist's licences/ directory, and its PKG-INFO.

    Keys are relative to the sdist root, like the wheel's to its licence root.
    """
    with tarfile.open(path) as sdist:
        top = sdist.getnames()[0].split("/")[0]
        found = {}
        metadata = ""
        for member in sdist.getmembers():
            if not member.isfile():
                continue
            name = member.name.removeprefix(f"{top}/")
            handle = sdist.extractfile(member)
            if handle is None:
                continue
            if name.startswith("licenses/"):
                found[name] = handle.read()
            elif name == "PKG-INFO":
                metadata = handle.read().decode()
        return found, metadata


def check(path: Path, expression: str) -> list[str]:
    """Return what is wrong with one distribution's licence files and metadata."""
    if path.suffix == ".whl":
        found, metadata = wheel_files(path)
    elif path.name.endswith(".tar.gz"):
        found, metadata = sdist_files(path)
    else:
        return [f"{path.name}: not a wheel or an sdist"]
    problems = []
    if sorted(found) != DECLARED:
        problems.append(
            f"{path.name}: licence files {sorted(found)}, expected {DECLARED}"
        )
    for name in NAMES:
        data = found.get(f"licenses/{name}")
        if data is not None and data != (LICENSES / name).read_bytes():
            problems.append(
                f"{path.name}: {name} differs from bindings/python/licenses/{name}"
            )
    headers = HeaderParser().parsestr(metadata)
    declared = sorted(headers.get_all("License-File") or [])
    if declared != DECLARED:
        problems.append(f"{path.name}: License-File {declared}, expected {DECLARED}")
    expressions = headers.get_all("License-Expression") or []
    if expressions != [expression]:
        problems.append(
            f"{path.name}: License-Expression {expressions}, expected [{expression!r}]"
        )
    classifiers = headers.get_all("Classifier") or []
    if any(c.startswith("License ::") for c in classifiers):
        problems.append(f"{path.name}: a licence classifier beside License-Expression")
    return problems


def main(argv: list[str]) -> int:
    """Check each distribution named; print one line per problem."""
    paths = argv[1:]
    if not paths:
        print(__doc__, file=sys.stderr)
        return 2
    with PYPROJECT.open("rb") as handle:
        expression = tomllib.load(handle)["project"]["license"]
    problems = []
    present = sorted(p.name for p in LICENSES.iterdir())
    if present != sorted(NAMES):
        problems.append(f"bindings/python/licenses/ holds {present}, expected {NAMES}")
    if (LICENSES / "LICENSE").read_bytes() != (ROOT / "LICENSE").read_bytes():
        problems.append("bindings/python/licenses/LICENSE differs from LICENSE")
    for arg in paths:
        problems += check(Path(arg), expression)
    for problem in problems:
        print(problem, file=sys.stderr)
    if not problems:
        print(
            f"licence files and License-Expression {expression!r} correct "
            f"in {len(paths)} distribution(s)"
        )
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
