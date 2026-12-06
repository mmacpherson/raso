#!/usr/bin/env python3
"""Write, or check, the THIRD_PARTY_NOTICES of the npm package or the Python package.

    python3 scripts/third_party_notices.py npm           # write the npm package's
    python3 scripts/third_party_notices.py python        # write the Python package's
    python3 scripts/third_party_notices.py all --check   # fail if either is stale

Each file lists the Rust crates compiled into that package's binary
(raso_bg.wasm for npm, the _raso extension module in each Python wheel), with
the licence files each crate ships. The set is cargo's own: ``cargo tree
--offline --locked --target <target>... -e normal,no-proc-macro`` for the
binding crate, which applies the feature resolver the build uses, so it is
exactly the crates compiled for the binary: normal dependencies only, without
proc-macro crates (they run at compile time) or build-script dependencies,
and without raso itself (MIT, in LICENSE). The Python wheels are built for
several targets, so their set is the union over the wheel targets, all passed
to one cargo tree. ``cargo metadata`` gives each crate's licence and source
directory; its resolve graph is not used for the set, because it also lists
optional dependencies that no enabled feature turns on (rand_core's
``std = ["getrandom?/std"]`` keeps an edge to getrandom though nothing
enables ``dep:getrandom``). The licence texts are read from each crate's
source in Cargo's local registry, so this runs offline once the crates are
fetched (any build fetches them). It uses the standard library only.

It also prints each package's SPDX licence expression, computed from the same
crates: MIT, the MIT alternative wherever a crate's licence offers one, AND
whatever remains. The licence fields follow each registry's meaning. PyPI's
License-Expression describes the files in the archive, so --check fails unless
pyproject.toml declares the computed expression. npm's licence field states
the package's own licence, so its expression is printed but not compared.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import textwrap
import tomllib
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LICENCE_PREFIXES = ("LICENSE", "LICENCE", "COPYING", "NOTICE")
# The project's own licence, and the alternative taken wherever a crate offers it.
OWN_LICENCE = "MIT"


@dataclass(frozen=True)
class Package:
    """A distributed package whose binary compiles third-party crates."""

    title: str
    binary: str
    manifest: Path
    output: Path
    targets: tuple[str, ...]
    own: frozenset[str]
    manifest_kind: str
    package_manifest: Path
    # Whether --check compares the manifest's licence with the computed one.
    compare_licence: bool


PACKAGES = {
    "npm": Package(
        title="@mmacpherson/raso",
        binary="raso_bg.wasm",
        manifest=ROOT / "bindings/wasm/Cargo.toml",
        output=ROOT / "bindings/wasm/js/THIRD_PARTY_NOTICES",
        targets=("wasm32-unknown-unknown",),
        own=frozenset({"raso", "raso-wasm"}),
        manifest_kind="package.json",
        package_manifest=ROOT / "bindings/wasm/js/package.json",
        # Not compared: npm's licence field states the package's own licence
        # (MIT). unicode-ident, (MIT OR Apache-2.0) AND Unicode-3.0, is in the
        # dependency graph and in THIRD_PARTY_NOTICES, but its tables were not
        # found in the built raso_bg.wasm. The expression is still printed.
        compare_licence=False,
    ),
    # The targets of ci.yml's wheel matrix, plus Windows on arm64, which
    # maturin can also build. Their crate sets agree today; the union keeps
    # the file right for every wheel if one ever differs.
    "python": Package(
        title="the raso Python package",
        binary="The extension module raso/_raso in each wheel",
        manifest=ROOT / "bindings/python/Cargo.toml",
        output=ROOT / "bindings/python/licenses/THIRD_PARTY_NOTICES",
        targets=(
            "x86_64-unknown-linux-gnu",
            "aarch64-unknown-linux-gnu",
            "x86_64-apple-darwin",
            "aarch64-apple-darwin",
            "x86_64-pc-windows-msvc",
            "aarch64-pc-windows-msvc",
        ),
        own=frozenset({"raso", "raso-python"}),
        manifest_kind="pyproject.toml",
        package_manifest=ROOT / "bindings/python/pyproject.toml",
        compare_licence=True,
    ),
}


def cargo(package: Package, *args: str) -> str:
    """Run cargo offline and locked on a binding crate; return its stdout."""
    return subprocess.run(
        [
            "cargo",
            *args,
            "--offline",
            "--locked",
            "--manifest-path",
            str(package.manifest),
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def linked(package: Package) -> list[dict]:
    """Return the third-party crates compiled into the binary, by name."""
    targets = [arg for target in package.targets for arg in ("--target", target)]
    tree = cargo(
        package,
        "tree",
        *targets,
        "--edges",
        "normal,no-proc-macro",
        "--prefix",
        "none",
        "--format",
        "{p}",
    )
    compiled = set()
    for line in tree.splitlines():
        if line.strip():
            name, version = line.split()[:2]
            compiled.add((name, version.removeprefix("v")))
    meta = json.loads(cargo(package, "metadata", "--format-version", "1"))
    crates = {(p["name"], p["version"]): p for p in meta["packages"]}
    unknown = compiled - crates.keys()
    if unknown:
        sys.exit(f"cargo tree lists crates cargo metadata lacks: {sorted(unknown)}")
    found = [crates[key] for key in compiled if key[0] not in package.own]
    return sorted(found, key=lambda p: (p["name"], p["version"]))


def licence_files(crate: dict) -> list[Path]:
    """Return a crate's licence files.

    They are its ``license-file``, if it names one, and the licence and notice
    files at the root of its source.
    """
    root = Path(crate["manifest_path"]).parent.resolve()
    found = {
        path
        for path in root.iterdir()
        if path.is_file() and path.name.upper().startswith(LICENCE_PREFIXES)
    }
    if crate.get("license_file"):
        named = (root / crate["license_file"]).resolve()
        if not named.is_file():
            sys.exit(
                f"{crate['name']}: license-file {crate['license_file']} is missing"
            )
        found.add(named)
    return sorted(found)


def spdx_terms(expression: str) -> list[str]:
    """Split an SPDX expression into identifiers, operators and parentheses.

    Cargo's legacy ``MIT/Apache-2.0`` means ``MIT OR Apache-2.0``.
    """
    terms = re.findall(r"\(|\)|/|[^\s()/]+", expression)
    return ["OR" if term == "/" else term for term in terms]


def needed(expression: str, label: str) -> frozenset[str]:
    """Return the licences a crate's code is used under.

    That is the project's own licence wherever an OR offers it, and every
    operand's licences for an AND. An OR that offers a choice without the
    project's licence, or an exception (WITH), fails: choose by hand.
    """
    terms = spdx_terms(expression)
    position = 0

    def parse_or() -> frozenset[str]:
        nonlocal position
        options = [parse_and()]
        while position < len(terms) and terms[position] == "OR":
            position += 1
            options.append(parse_and())
        if len(options) == 1:
            return options[0]
        for option in options:
            if option == {OWN_LICENCE}:
                return option
        sys.exit(f"{label}: licence {expression!r} offers no {OWN_LICENCE} choice")

    def parse_and() -> frozenset[str]:
        nonlocal position
        result = parse_atom()
        while position < len(terms) and terms[position] == "AND":
            position += 1
            result |= parse_atom()
        return result

    def parse_atom() -> frozenset[str]:
        nonlocal position
        if position >= len(terms) or terms[position] in ("AND", "OR", ")"):
            sys.exit(f"{label}: cannot parse licence {expression!r}")
        term = terms[position]
        position += 1
        if term == "(":
            inner = parse_or()
            if position >= len(terms) or terms[position] != ")":
                sys.exit(f"{label}: cannot parse licence {expression!r}")
            position += 1
            return inner
        if position < len(terms) and terms[position] == "WITH":
            sys.exit(
                f"{label}: licence {expression!r} has an exception; choose by hand"
            )
        return frozenset({term})

    result = parse_or()
    if position != len(terms):
        sys.exit(f"{label}: cannot parse licence {expression!r}")
    return result


def package_expression(crates: list[dict]) -> str:
    """Return a package's SPDX expression.

    It is the project's licence AND every other licence a compiled crate's
    code is used under.
    """
    licences = {OWN_LICENCE}
    for crate in crates:
        label = f"{crate['name']} {crate['version']}"
        if not crate.get("license"):
            sys.exit(
                f"{label}: no licence expression in its Cargo.toml; choose by hand"
            )
        licences |= needed(crate["license"], label)
    rest = sorted(licences - {OWN_LICENCE})
    return " AND ".join([OWN_LICENCE, *rest])


def declared(package: Package) -> str:
    """Return the licence expression the package's own manifest declares."""
    if package.manifest_kind == "pyproject.toml":
        with package.package_manifest.open("rb") as handle:
            value = tomllib.load(handle)["project"].get("license")
    else:
        value = json.loads(package.package_manifest.read_text(encoding="utf-8")).get(
            "license"
        )
    if not isinstance(value, str):
        return repr(value)
    return value


def render(package: Package, crates: list[dict]) -> str:
    """Render the notices: the crate list, then each distinct licence text."""
    heading = f"Third-party notices for {package.title}"
    width = max(len(f"{c['name']} {c['version']}") for c in crates)
    if len(package.targets) == 1:
        scope = f"for {package.targets[0]}"
    else:
        scope = f"for any of the wheel targets ({', '.join(package.targets)})"
    intro = (
        f"{package.binary} is compiled from raso (MIT; see LICENSE) and the Rust "
        f"crates below: exactly those cargo compiles into it {scope}. Each crate's "
        "licence files follow, as the crate ships them; a text shared by several "
        "crates is given once."
    )
    lines = [
        heading,
        "=" * len(heading),
        "",
        textwrap.fill(intro, width=74),
        "",
        "Generated by scripts/third_party_notices.py from Cargo.lock; do not edit.",
        "",
        "Crates",
        "------",
        "",
    ]
    texts: dict[str, list[str]] = {}
    missing = []
    for crate in crates:
        label = f"{crate['name']} {crate['version']}"
        lines.append(f"  {label.ljust(width)}  {crate['license']}")
        files = licence_files(crate)
        if not files:
            missing.append(label)
        for path in files:
            text = path.read_text(encoding="utf-8").replace("\r\n", "\n").rstrip()
            texts.setdefault(text, []).append(f"{label} ({path.name})")
    if missing:
        sys.exit(f"no licence file in: {', '.join(missing)}; add its text by hand")
    lines += ["", "Licence texts", "-------------"]
    for text, users in texts.items():
        lines += ["", "=" * 78, "Used by:"]
        lines += [f"  {user}" for user in users]
        lines += ["=" * 78, "", text]
    return "\n".join(lines) + "\n"


def run(name: str, *, check: bool) -> int:
    """Write one package's notices, or with check compare them with the file."""
    package = PACKAGES[name]
    crates = linked(package)
    text = render(package, crates)
    shown = package.output.relative_to(ROOT)
    expression = package_expression(crates)
    status = 0
    if package.compare_licence and declared(package) != expression:
        print(
            f"{package.package_manifest.relative_to(ROOT)} declares licence "
            f"{declared(package)!r}; its compiled crates need {expression!r}",
            file=sys.stderr,
        )
        status = 1
    if check:
        current = (
            package.output.read_text(encoding="utf-8")
            if package.output.exists()
            else ""
        )
        if current != text:
            print(
                f"{shown} is stale for its binding's dependencies; "
                f"run python3 scripts/third_party_notices.py {name}",
                file=sys.stderr,
            )
            return 1
        print(f"{shown} is current ({text.count(chr(10))} lines); licence {expression}")
        return status
    package.output.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {shown}; licence {expression}")
    return status


def main(argv: list[str]) -> int:
    """Parse ``{npm,python,all} [--check]`` and run each package named."""
    args = argv[1:]
    check = args[-1:] == ["--check"]
    names = args[:-1] if check else args
    if len(names) != 1 or names[0] not in (*PACKAGES, "all"):
        print(__doc__, file=sys.stderr)
        return 2
    selected = list(PACKAGES) if names[0] == "all" else names
    return max(run(name, check=check) for name in selected)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
