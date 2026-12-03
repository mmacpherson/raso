default: test

.PHONY: lint test test-wasm test-python check-dist release-check

lint:
	cargo fmt --all -- --check
	cargo clippy --all-targets -- -D warnings

test:
	cargo test
	cargo test --no-default-features --features projection,cluster

test-wasm:
	cargo check --no-default-features --target wasm32-unknown-unknown
	cargo check --no-default-features --features projection,cluster --target wasm32-unknown-unknown

test-python:
	cd bindings/python && uvx maturin build --release --locked --out wheels
	cd bindings/python && uv run --isolated --no-project --with wheels/*.whl --with pytest --with scikit-learn pytest tests/

check-dist:
	rm -rf bindings/python/dist
	cd bindings/python && uvx maturin sdist --out dist
	uvx twine check --strict bindings/python/dist/*.tar.gz
	uv run --isolated --no-project --with bindings/python/dist/*.tar.gz --with pytest --with scikit-learn pytest bindings/python/tests/

# Pre-release check: run the full CI matrix (including macOS and all wheels)
# on main (or REF=<branch>) and wait for it to pass before tagging.
REF = main
release-check:
	scripts/release_check.sh $(REF)
