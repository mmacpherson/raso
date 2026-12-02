# DR suite implementation evidence

Branch `feat/dr-suite`, isolated worktree `raso-dr-suite`, base `646e755`. The shared main checkout and concurrent workflows/Makefile were not edited. No push or deployment is part of this task.

## Test-first checkpoint

Commit `21a215f` contains test suites and empty new-crate scaffolds before algorithm implementation. Three subagents independently harvested primary-source fixtures and property invariants. Rust red-phase runs failed on missing TruncatedSvd/KernelPca, manifold, and PaCMAP APIs; Python failed importing the new estimators from the built baseline package. Test provenance:

- [SVD and kernel PCA](tests-svd-kernel.md)
- [Spectral embedding and Isomap](tests-manifold.md)
- [PaCMAP](tests-pacmap.md)

The original tests remain; later numerical regressions were observed failing before fixes. Rust tests use analytic/stored reference numbers without Python at runtime. Python differential tests additionally compare scikit-learn (1.9.1 locally) using Gram/cross-Gram matrices so arbitrary eigenvector signs do not cause false failures.

## Independent review and fixes

Each implementation owner reviewed another owner's work. Cross-review found and fixed near-constant RBF and cosine centering, mutated Isomap builder settings affecting a fitted transform, subnormal Isomap spectra distorting transforms, PaCMAP scaled-distance squaring underflow, and PaCMAP weighted-loss overflow. Further self-review added constant-offset SVD variance, constant-kernel centering, polynomial-offset cancellation, first-row outliers and unrepresentable PaCMAP dynamic-range regressions. These were fixed before the final gates.

Kernel PCA removes common kernel constants before centering (expm1 for RBF and squared unit-vector differences for cosine), preserving small genuine eigenmodes. Isomap stores its fitted projection in normalized units. PaCMAP ranks with the equivalent square-root scaled distance and reports unrepresentable ranges explicitly instead of manufacturing ties.

Final gate totals: **202 Rust tests in each feature mode**, **26 Python tests**, and **13 Bun tests** (including actual WASM exports). Formatting, clippy with warnings denied, MSRV, WASM and web builds pass.

## Verification commands

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo test --workspace --no-default-features
cargo check --workspace --no-default-features --target wasm32-unknown-unknown
cargo check -p raso --no-default-features --features svd,kernel-pca,spectral,isomap,pacmap --target wasm32-unknown-unknown
cargo +1.85 check --workspace --locked
wasm-pack build bindings/wasm --target web --out-dir ../../web/src/wasm --no-pack
cargo fmt --manifest-path bindings/wasm/Cargo.toml -- --check
cargo clippy --manifest-path bindings/wasm/Cargo.toml --target wasm32-unknown-unknown -- -D warnings
VIRTUAL_ENV="$PWD/.venv" .venv/bin/maturin develop --manifest-path bindings/python/Cargo.toml
cargo fmt --manifest-path bindings/python/Cargo.toml -- --check
cargo clippy --manifest-path bindings/python/Cargo.toml --all-targets -- -D warnings
.venv/bin/pytest bindings/python/tests -q
cd web
bun run check
bun test tests
bun run build
```

The WASM output directory was removed before the final wasm-pack build. Local MSRV alias `+1.85` is Rust 1.85.1. Python checks use CPython 3.13, NumPy and scikit-learn; the produced wheel is cp311-abi3. The existing extension's PyO3/NumPy versions are unchanged. This does not claim a tested full Python/platform matrix.

Current maturin 1.16 rejects README paths escaping the Python package metadata root. Added a local bindings/python/README.md and pointed metadata at it; both the older 1.9.6 and current 1.16 builder were exercised, with final validation on 1.16. No workaround pin was added to project dependencies.

Browser verification uses local headless Chromium because the connected browser runtime reported no available browser. All five new selectors render finite A/B results on Swiss Roll; RBF/poly/cosine selectors work; disconnected graph errors appear and recover when neighbors increase. Desktop 1440px and mobile 390px screenshots were inspected; the mobile document has no horizontal overflow and no page errors were reported. Screenshots are scratch artifacts at `/tmp/raso-dr-desktop.png` and `/tmp/raso-dr-mobile.png`.

## Scope and limits

These are dense exact eigensolvers and neighbor graphs, not sparse or approximate large-data solvers. New code is serial; no native BLAS/LAPACK dependency or unconditional Rayon was added. Spectral and Isomap reject disconnected graphs. SVD/kernel PCA/Isomap expose out-of-sample transforms; spectral embedding/PaCMAP do not. Python estimators implement fit/fit_transform, clone-compatible parameters and feature-count state without a required scikit-learn dependency. PaCMAP uses the original objective/schedule but exact neighbors, f64 and a distinct seeded RNG; no claim of bitwise Python PaCMAP parity.

Workflow/Makefile integration is intentionally left to the concurrent main-checkout work. Existing workspace gates automatically discover new core crates; explicit facade features and web/Python gates were verified locally.
