# Contributing to raso

## Prerequisites

| For | You need |
| --- | --- |
| the Rust library | stable Rust. 1.85 is the minimum for building the library, and CI checks it at that version; the test suite needs a newer toolchain because of dev-dependencies (proptest 1.12 requires 1.88) |
| Python lint and tests | [uv](https://github.com/astral-sh/uv) |
| the WebAssembly package and the demo | the `wasm32-unknown-unknown` target, [wasm-pack](https://github.com/drager/wasm-pack) 0.15.1 and [Bun](https://bun.sh) |
| the browser test | Node and Chromium: Playwright's (`cd web && bunx playwright install chromium`) or `CHROMIUM_PATH` |
| dependency checks | `cargo-deny` (`make lint` skips them without it) |
| regenerating fixtures | uv, R 4.6.2 (`make fixtures-deps`) and Julia 1.13.4 |

`uvx pre-commit install` adds the commit hooks.

`bindings/python/uv.lock` is committed. It pins the `dev` dependency group in `bindings/python/pyproject.toml`, and
the type check (`make lint-python`, which CI runs) installs from it: it fails if the lock is stale, and the ty version
that runs is the locked one. The tests do not use it; they take the newest releases of their dependencies. After
changing the `dev` group run `uv lock` in `bindings/python`, and `uv lock --upgrade` to move the pins forward. The ty
and ruff pre-commit hooks in `.pre-commit-config.yaml` pin their own versions; `make check-pins` (part of `make
lint-python`) fails if ty's differs from the locked one or ruff's from its commands'. It compares the pins it finds
and catches plain unpinned commands; it does not parse every way of writing one. The Python sdist leaves the lockfile
out (`make check-dist` checks).

## Tests

The tests run from a clone of the repository. The published crate contains the library only, without `tests/` (the
reference tests, their fixtures and the programs that write them): some unit tests and a doctest in `src/` read files
under `tests/`, so `cargo test` does not work in the unpacked crate. `make check-crate` checks what the package holds.

### Quick tier: while working

| Command | Runs |
| --- | --- |
| `make test` | the Rust tests with the default features and with `--no-default-features` |
| `make lint` | formatting, clippy and rustdoc with warnings denied, Python lint and types, the Python binding's clippy, and the MSRV and dependency checks when their tools are installed. It names any check it skips |
| `make test-wasm` | the library builds for `wasm32-unknown-unknown` |

### Full tier: before asking for review

Add the targets for what you touched, and run all of them for packaging, CI or release changes.

| Command | Runs |
| --- | --- |
| `make test-python` | builds the abi3 wheel and runs the Python tests against it on Python 3.11 and 3.15, with the optional libraries required |
| `make check-dist` | builds the sdist and a wheel from it, checks their metadata, licence files and third-party notices, and runs the tests against that wheel |
| `make check-crate` | packages the crate and checks the kinds of file in it and its packed size |
| `make test-web` | builds and tests the WebAssembly package, then checks, tests and builds the demo |
| `make test-browser` | `test-web`, then drives the built demo in Chromium |
| `make test-npm-pack` | packs the npm package offline and checks its files, dependencies, third-party notices and size budget, then installs it into a clean project, checks the installed glue's finalizers, and runs and type-checks the package README's examples against it (`test-web` runs it too) |
| `make check-versions` | checks that the five package manifests carry one version (part of `make lint`) |
| `make test-release-scripts` | tests the release workflow's npm, PyPI and GitHub-release checks against fake responses (part of `make lint`) |
| `make test-deep` | the Rust tests and a regeneration check of every fixture |
| `make semver` | API changes since the latest crates.io release |
| `make release-check` | release.yml's dry run on `main`, or on `REF=<branch>`, on GitHub: the whole CI matrix plus the npm tarball's build and test, with no publishing; it waits for the result |

CI chooses its coverage from the files a pull request changes. A documentation-only change runs no build jobs, so check
its links and examples yourself.

## Reference fixtures

The files under `tests/fixtures/` are numbers produced by reference software, and the tests compare raso with them.

- Do not edit a fixture by hand. Change its generator in `tests/fixtures/generate/` and run `make fixtures`.
  (`check_fixtures.py` lists the one input transcribed by hand.)
- Reference packages are pinned in the generators and in `regenerate.sh`. Changing a pin is a change of reference:
  make it on its own, and say which numbers moved and why.
- `make fixtures-check` regenerates everything in a scratch copy and fails on any difference other than the date and
  the interpreter version.
- Never change a fixture or loosen a tolerance only to make a failing test pass. If raso's behaviour is meant to differ
  from the reference, state that behaviour in a test and cite the reference.
- Test code may be ported only from MIT, BSD or Apache licensed projects; name the source file in the test and keep
  `THIRD_PARTY_NOTICES` current. GPL packages may only be run to produce numbers, never copied or translated.

## Pull requests

Add user-visible changes to the `Unreleased` section of [CHANGELOG.md](CHANGELOG.md), and anything that changes how
0.3 code or results behave to [docs/migration-0.4.md](docs/migration-0.4.md).

## Dependencies and CI actions

`deny.toml` sets the allowed licences and sources for the core crate and both bindings. GitHub Actions are pinned to
full commit SHAs with the version in a comment; Dependabot proposes updates. `dtolnay/rust-toolchain` is pinned to a
commit of its `master` branch (its own advice, since other commits are garbage collected) and takes the toolchain as
an input.

## Releasing

This checklist is the one place the release steps are written down, for all three packages.

1. **Versions.** Set the same version in `Cargo.toml`, `bindings/python/pyproject.toml`,
   `bindings/python/Cargo.toml`, `bindings/wasm/Cargo.toml` and `bindings/wasm/js/package.json`, and refresh the
   lockfiles (`cargo check` in the root and in each binding, and `uv lock` in `bindings/python`; only raso's own entries
   should change). `make check-versions` confirms they agree. A
   prerelease is `X.Y.Z-rc.N` (or `-beta.N`, `-alpha.N`) everywhere except `pyproject.toml`, which takes the PEP 440
   form `X.Y.ZrcN` (`bN`, `aN`); a prerelease goes to npm's `next` dist-tag, a release to `latest`. If a
   binding's dependencies changed, regenerate the packages' third-party notices with
   `python3 scripts/third_party_notices.py all` (`make check-dist` and `make test-npm-pack` fail while they are stale).
2. **Documents.** Move `Unreleased` in `CHANGELOG.md` under the new version with its date; update the comparison links.
   Remove the notes in `README.md` and the migration guide that call the version unreleased, and update the version
   in the install instructions (replacing the git dependencies in `README.md`'s Rust blocks) and in `SECURITY.md`.
   The date is the day the tag is pushed: change it if the tag moves to another day. As a last check, search for
   leftovers: `grep -rnIiE "0\.3\.0|unreleased|not (yet )?published|once it is published|planned for" .` (leave out
   `target`, `node_modules` and the lockfiles). Each remaining hit should be history, such as the changelog's entries
   and the migration guide's comparison with 0.3.0; list them in the pull request. `CHANGELOG.md` and the PyPI README
   (`bindings/python/README.md`) link to repository files with absolute `blob/vX.Y.Z` URLs, because no registry renders
   them; move the version in those links with each release (`grep -rn 'blob/v' CHANGELOG.md bindings/python/README.md`).
3. **Merge** to `main`.
4. **Check the packages' contents**: `make check-crate`, `make check-dist`, and `make test-npm-pack`, which packs
   the npm package without a registry and fails if its files, dependencies or sizes are not as expected
   (`bindings/wasm/js/scripts/size-budget.json`: raise a budget only on purpose, recording the new sizes).
5. **Release dry run:** `make release-check`. It runs release.yml by hand on `main` (the full CI matrix, and the npm
   tarball built and tested exactly as the release will), with its publishing jobs skipped, and prints the commit it
   verified. The tag's run refuses a commit without a successful dry run.
6. **Tag that commit** and push the tag: `git tag vX.Y.Z <commit> && git push origin vX.Y.Z`. The release workflow
   checks the tag, runs CI again, and builds and tests the npm tarball. Then it publishes in turn, each step only
   after the one before succeeded: the tested tarball to npm, then the Python distributions to PyPI (both by trusted
   publishing, in the `npm` and `pypi` environments), then the GitHub release with both. The tag check
   (`scripts/check_versions.py`) requires every manifest in step 1 to carry the tag's version, and
   (`scripts/release_evidence.py`) a successful dry run on the commit.
   - **If the run fails before npm's upload attempt** (publish-npm's "Publish the tested tarball" step never ran, in
     any attempt), nothing is published anywhere. A transient failure needs only "Re-run failed jobs". A fix to the
     workflow or code needs the tag deleted, the fix merged, a new dry run, and the tag pushed again.
   - **After an upload attempt,** whatever it reported, keep the tag and the artifacts until the outcome is known: a
     failed `npm publish` can follow an accepted upload. "Re-run failed jobs" reconciles by digest. Once npm has the
     version, never tag it again. Complete the release with "Re-run failed jobs" on the same run: each publisher
     uploads only what is not yet published with the same bytes, and stops on anything published with other bytes.
   - **Artifacts are kept for 7 days.** After that a rerun cannot reuse them, and a rebuild is not promised to give
     the same bytes, so the remedy is a new version.

   [docs/releasing-npm.md](docs/releasing-npm.md) lists every failure point, what is published at each, and its
   recovery.
7. **crates.io:** from the tagged commit, `cargo publish`. No workflow does this.
8. **npm:** step 6 publishes it. The first publish needs Mike's one-time setup before the tag (staging the name,
   then configuring the trusted publisher within two days of the release): [docs/releasing-npm.md](docs/releasing-npm.md).
9. **Verify** the new version on PyPI, npm (with its provenance), crates.io and the GitHub release.
