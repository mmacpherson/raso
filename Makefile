default: test

.PHONY: lint test test-wasm test-python check-dist release-check

lint:
	cargo fmt --all -- --check
	cargo clippy --workspace --all-targets -- -D warnings

test:
	cargo test --workspace
	cargo test --workspace --no-default-features

test-wasm:
	cargo check --workspace --no-default-features --target wasm32-unknown-unknown
	cargo check -p raso --no-default-features --features umap,hdbscan,tsne,pca,mds,svd,kernel-pca,spectral,isomap,pacmap,cluster --target wasm32-unknown-unknown

test-python:
	cd bindings/python && uvx maturin build --release --locked --out wheels
	cd bindings/python && uv run --isolated --no-project --with wheels/*.whl --with pytest pytest tests/

check-dist:
	rm -rf bindings/python/dist
	cd bindings/python && uvx maturin sdist --out dist
	uvx twine check --strict bindings/python/dist/*.tar.gz
	uv run --isolated --no-project --with bindings/python/dist/*.tar.gz --with pytest pytest bindings/python/tests/

# Pre-release check: run the full CI matrix (including macOS and all wheels)
# on main (or REF=<branch>) and wait for it to pass before tagging.
REF = main
release-check:
	scripts/release_check.sh $(REF)
