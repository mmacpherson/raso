default: test

.PHONY: lint lint-python lint-msrv lint-doc lint-deny lint-python-binding semver test test-wasm test-python check-dist check-crate release-check \
	fixtures fixtures-deps fixtures-check test-deep test-eigen-parity web-wasm test-web test-browser \
	check-versions test-npm-pack test-release-scripts

lint: lint-python lint-msrv lint-doc lint-deny lint-python-binding
	cargo fmt --all -- --check
	cargo clippy --all-targets -- -D warnings

# Rustdoc warnings (broken intra-doc links, missing docs) fail CI.
lint-doc:
	RUSTDOCFLAGS="-D warnings" cargo doc --no-deps

# Advisories, licences, bans and sources for the core crate (deny.toml).
lint-deny:
	@if command -v cargo-deny >/dev/null; then \
		echo "cargo deny check (core, Python and WASM bindings)"; \
		cargo deny check && \
		cargo deny --manifest-path bindings/python/Cargo.toml --config deny.toml check && \
		cargo deny --manifest-path bindings/wasm/Cargo.toml --config deny.toml check; \
	else \
		echo "SKIPPED lint-deny: cargo-deny is not installed (cargo install --locked cargo-deny)"; \
	fi

# The Python binding is outside the workspace, so the clippy above misses it.
lint-python-binding:
	cargo clippy --manifest-path bindings/python/Cargo.toml --all-targets -- -D warnings

# API compatibility with the latest crates.io release, with the tool's real
# exit code. CI's semver job runs scripts/semver_report.sh instead, which
# writes the report to the job summary and passes whatever it finds.
semver:
	cargo semver-checks --package raso

# The check CI's MSRV job runs, with the rust-version of Cargo.toml.
MSRV = $(shell sed -n 's/^rust-version = "\(.*\)"$$/\1/p' Cargo.toml)
lint-msrv:
	@if [ -z "$(MSRV)" ]; then echo "no rust-version in Cargo.toml" >&2; exit 1; fi
	@toolchain=$$(rustup toolchain list 2>/dev/null | grep -E "^$(MSRV)(\.0)?-" | head -n 1 | cut -d' ' -f1); \
	if [ -n "$$toolchain" ]; then \
		echo "cargo +$$toolchain check --workspace --locked"; \
		cargo "+$$toolchain" check --workspace --locked; \
	else \
		echo "SKIPPED lint-msrv: Rust $(MSRV) is not installed (rustup toolchain install $(MSRV))"; \
	fi

# ruff (ruff.toml) lints and checks the format of every Python file; ty checks
# the package's annotations, which ruff's ANN rules require. ty needs the
# third-party packages, so it is pointed at the throwaway environment's
# site-packages. The environment comes from bindings/python/uv.lock (the `dev`
# group, exported without raso itself, so no maturin build). The export goes to
# a file, not a pipe, so that its failure fails the recipe (make's shell has no
# pipefail), and `uv export --locked` fails when pyproject.toml has changed and
# the lock has not; `uv lock --check` runs first for its plainer message.
TY_REQUIREMENTS = target/lint-python-requirements.txt
lint-python: check-versions check-pins test-release-scripts
	cd bindings/python && uv lock --check
	uvx ruff@0.17.6 check .
	uvx ruff@0.17.6 format --check .
	mkdir -p target
	cd bindings/python && uv export --locked --python 3.11 --only-group dev --no-emit-project --no-header --quiet --output-file ../../$(TY_REQUIREMENTS)
	cd bindings/python && uv run --python 3.11 --isolated --no-project --with-requirements ../../$(TY_REQUIREMENTS) sh -c 'ty check --extra-search-path "$$(python -c "import numpy, pathlib; print(pathlib.Path(numpy.__file__).parents[1])")"'

test:
	cargo test
	cargo test --no-default-features
	$(MAKE) test-eigen-parity

# The eigensolver is serial, so both feature configurations must produce the same bits
# on one platform. `cargo test` cannot compare across builds, so each prints a digest.
test-eigen-parity:
	@set -e; \
	a=$$(cargo test --lib eigen_digest_for_feature_parity -- --ignored --nocapture); \
	b=$$(cargo test --no-default-features --lib eigen_digest_for_feature_parity -- --ignored --nocapture); \
	a=$$(printf '%s\n' "$$a" | grep '^EIGEN-DIGEST' || true); \
	b=$$(printf '%s\n' "$$b" | grep '^EIGEN-DIGEST' || true); \
	echo "default: $$a"; echo "serial:  $$b"; \
	if [ -n "$$a" ] && [ "$$a" = "$$b" ]; then echo "eigensolver parity: identical"; else echo "eigensolver parity: DIFFERENT" >&2; exit 1; fi

# Golden fixtures for the reference tests. These need uv, R 4.6.2 and Julia
# 1.13.4, so they are not part of `make test`.
FIXTURES = tests/fixtures/generate
R_LIBS_USER ?= $(HOME)/raso-fixture-rlib
export R_LIBS_USER

fixtures-deps:
	Rscript $(FIXTURES)/install_deps.R

fixtures:
	$(FIXTURES)/regenerate.sh

fixtures-check:
	python3 $(FIXTURES)/check_fixtures.py

test-deep: test fixtures-check

test-wasm:
	cargo check --no-default-features --target wasm32-unknown-unknown

# What `cargo publish` would ship: fails on an unexpected kind of file or a
# packed size over the budget in the script.
check-crate:
	python3 scripts/check_crate.py

# The web demo. CI and the Pages deploy pin this wasm-pack.
WASM_PACK_VERSION = 0.15.1
# The npm package (bindings/wasm/js): wasm-pack output plus the TypeScript
# layer, built into bindings/wasm/js/dist. The demo depends on it.
web-wasm:
	@have=$$(wasm-pack --version | cut -d' ' -f2); \
	if [ "$$have" != "$(WASM_PACK_VERSION)" ]; then \
		echo "note: CI builds with wasm-pack $(WASM_PACK_VERSION); this is $$have"; \
	fi
	cd bindings/wasm/js && bun install --frozen-lockfile && bun run build

test-web: web-wasm
	cd bindings/wasm/js && bun run check && bun run test && node scripts/tarball-test.mjs
	cd web && bun install --frozen-lockfile && bun run check && bun test tests && bun run build

# Drives the built demo in a browser. Needs node and Chromium: either
# Playwright's (cd web && bunx playwright install chromium) or CHROMIUM_PATH.
SCREENSHOT_DIR ?= $(CURDIR)/web/test-results
test-browser: test-web
	cd web && SCREENSHOT_DIR="$(SCREENSHOT_DIR)" bun run test:browser

# The Python tests run on the lowest and the newest supported Python: the
# interpreters, NumPy and the optional libraries differ between them.
PYTHON_TEST_VERSIONS ?= 3.11 3.15
# The range bindings/python/pyproject.toml's build-system requires.
MATURIN = uvx --from 'maturin>=1.12,<2' maturin

test-python:
	rm -rf bindings/python/wheels
	cd bindings/python && $(MATURIN) build --release --locked --out wheels
	python3 -B scripts/check_python_dist.py bindings/python/wheels/*.whl
	cd bindings/python && for py in $(PYTHON_TEST_VERSIONS); do \
		echo "=== Python $$py"; \
		RASO_REQUIRE_OPTIONAL=1 uv run --python $$py --isolated --no-project --with wheels/*.whl --with pytest --with scikit-learn --with pandas --with polars --with pyarrow --with tqdm pytest tests/ || exit 1; \
	done

# The sdist, and a wheel built from it as pip would: both must carry LICENSE
# and the Python package's THIRD_PARTY_NOTICES, which must be current.
check-dist:
	rm -rf bindings/python/dist
	cd bindings/python && $(MATURIN) sdist --out dist
	uvx twine check --strict bindings/python/dist/*.tar.gz
	@if tar tzf bindings/python/dist/*.tar.gz | grep -q '/uv\.lock$$'; then echo 'uv.lock is in the sdist'; exit 1; fi
	uv build --wheel --out-dir bindings/python/dist bindings/python/dist/*.tar.gz
	uvx twine check --strict bindings/python/dist/*.whl
	python3 -B scripts/third_party_notices.py python --check
	python3 -B scripts/check_python_dist.py bindings/python/dist/*.tar.gz bindings/python/dist/*.whl
	RASO_REQUIRE_OPTIONAL=1 uv run --isolated --no-project --with bindings/python/dist/*.whl --with pytest --with scikit-learn --with pandas --with polars --with pyarrow --with tqdm pytest bindings/python/tests/

# ty and ruff are pinned in two places each (the lock or the Makefile, and the
# pre-commit hook); this fails when the two differ.
check-pins:
	python3 -B scripts/check_tool_pins.py
	python3 -B scripts/test_check_tool_pins.py

# The crate, the Python package and the npm package carry one version; the
# release workflow also checks it against the tag (scripts/check_versions.py).
check-versions:
	python3 -B scripts/check_versions.py
	python3 -B scripts/test_check_versions.py

# The release workflow's registry and GitHub-release checks, against fake
# responses: no test opens a network connection.
test-release-scripts:
	python3 -B scripts/test_npm_release.py
	python3 -B scripts/test_pypi_files.py
	python3 -B scripts/test_github_release.py
	python3 -B scripts/test_release_evidence.py

# The npm package as it would be published: pack it offline, check its files,
# dependencies and size budget, install it into a clean project and run the
# README examples and a TypeScript consumer against it.
test-npm-pack: web-wasm
	cd bindings/wasm/js && node scripts/tarball-test.mjs

# Pre-release check: run release.yml's dry run (the full CI matrix, including
# macOS and all wheels, and the npm tarball's build and test; no publishing)
# on main (or REF=<branch>) and wait for it to pass before tagging. The
# workflow must be on the default branch to be dispatched.
REF = main
release-check:
	scripts/release_check.sh $(REF)
