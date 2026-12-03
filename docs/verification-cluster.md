# Clustering implementation and verification

Branch: `feat/raso-cluster`, based on `cae6cbb` in isolated worktree `raso-cluster`.
No source changes were made in the shared checkout, and this branch was not pushed.

## Test-first record

Commit `0629d05` contains the crate shell, numerical/property tests, Python
estimator/differential tests, and WASM routing tests before implementation.
Rust failed with unresolved imports for all four algorithms and DistanceMetric;
Python collection failed because the new classes were not exported.
Three independent subagents authored KMeans, density/hierarchy, and GMM tests,
then implemented their algorithms only after that commit. Provenance is in
[tests-kmeans.md](tests-kmeans.md),
[tests-density-hierarchy.md](tests-density-hierarchy.md), and
[tests-gmm.md](tests-gmm.md).

## Implementation

- `raso-cluster`: KMeans (k-means++ restarts, stable scaling and empty-center
  relocation), exact DBSCAN, full agglomerative dendrograms for four linkages,
  and Gaussian mixture EM with full/diag/spherical/tied covariances.
- `raso::cluster` feature is default-enabled and forwards the reserved parallel
  feature. The implementation is serial, pure Rust, with no Rayon dependency.
- Python provides estimator parameters, fit/predict methods where defined,
  fitted attributes and sklearn tags; local differential fixtures use sklearn
  1.9.1. Python accepts finite dense real arrays; complex values and invalid
  integer parameters are rejected before conversion.
- WASM exposes all four fits, including fitted diagnostics and covariance
  layouts. The comparison demo shares original-feature labels across both
  projections, with method controls, timing and GMM convergence feedback.
- CI/Makefile explicit facade WASM feature lists include `cluster`.

## Cross-review findings resolved

Algorithm authors cross-reviewed the other implementations. Two GMM issues
were found and fixed: epsilon perturbation of positive component counts shifted
means of distant duplicate clusters, and overflowing a negligible component's
quadratic residual rejected an otherwise finite mixture. Regressions cover
all covariance types at scales 1e12, 1e150 and 1e154. An independent 20x3 fixture
matched all 190 merge heights across ten valid metric/linkage combinations to
sklearn within 1e-12. Integration review caught complex-input conversion,
invalid integer parameters, sklearn tags, and fractional JS-to-WASM integer
conversion; each now has regression coverage.

## Passed checks

- `cargo fmt --all -- --check` and separate Python/WASM manifest formatting.
- `cargo clippy --workspace --all-targets -- -D warnings`, plus separate
  Python and wasm32 binding clippy checks with warnings denied.
- `cargo test --workspace`: 236 tests; same 236 pass with
  `--no-default-features`. Includes 34 new cluster tests and proptest suites.
- `cargo check --workspace --no-default-features --target wasm32-unknown-unknown`
  and explicit all-method facade feature check, including `cluster`.
- `cargo +1.85 check --workspace --locked`; agent independently checked new
  crate with Rust 1.85.0 as well.
- Clean generated-output `wasm-pack build bindings/wasm --target web
  --out-dir ../../web/src/wasm --no-pack`.
- Maturin develop plus full Python suite: 76 passed, including 50 new
  clustering tests and sklearn differential checks.
- Maturin source distribution, `twine check --strict`, isolated installation
  from that tarball with pytest/sklearn, then all 76 tests passed.
- `cargo publish -p raso-cluster --dry-run --allow-dirty` packaged and verified;
  no upload was performed. Metadata preserves MSRV 1.85; keywords are <20 chars.
- `bun run check`: no errors or warnings; `bun test tests`: 21 passed;
  `bun run build` succeeded.
- Local headless Chromium: all five clustering selectors rendered both plots;
  invalid Ward/cosine and fractional cluster count displayed errors and
  recovered after correction; no page errors; 390px mobile layout had no
  horizontal overflow. Desktop/mobile screenshots were visually inspected.
  Browser connector discovery returned no available browser, so local Chromium
  was used for the requested check.

## Limits

Dense exact clustering can use quadratic memory (DBSCAN/hierarchy), and full
GMM covariance factorization grows with feature count. Numerical outputs that
cannot be represented as f64 return errors. DBSCAN/hierarchy have no prediction
rule for unseen points. Python sklearn compatibility covers the documented
estimator protocol and parameters; fitted KMeans/GMM native state is not yet
pickleable. No remote CI or release was triggered.
