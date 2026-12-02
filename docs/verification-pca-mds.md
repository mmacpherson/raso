# PCA, PPCA and MDS implementation evidence

Worktree: `raso-pca-mds`, branch `feat/pca-ppca-mds`, based on `95a816b`.

## Test-first checkpoint

Commit `1d94b83` contains original PCA, PPCA, MDS and web/WASM contract tests with empty Rust library scaffolds. Three independent subagents harvested the primary sources listed in the test provenance documents before implementation began. PCA/MDS tests failed with unresolved public APIs and web tests failed with a missing projection module, as expected. No algorithm implementation was present in that commit.

Tests compare signs/rotations through projectors, covariance, reconstructed distances or score Gram matrices where appropriate. PPCA likelihood and noise fixtures use maximum-likelihood covariance with divisor n; PCA uses sample variance with divisor n-1. No test requires Python or R at runtime.

## Implementation and independent review

- Exact PCA: scaled covariance and bounded cyclic Jacobi, sample variances and orthonormal axes.
- PPCA: Tipping–Bishop EM, posterior latent means, isotropic noise, small-latent Cholesky solves, likelihood history; no feature covariance allocation.
- Classical MDS: double-centered squared distances, bounded Jacobi, full signed eigenvalue diagnostic and positive-mode embedding.
- Independent MDS checks compared nine random NumPy eigendecomposition cases (including indefinite inputs and scales 1e-50 through 1e50).
- Cross-review found large constant and nonconstant feature-offset centering defects in PCA/PPCA. New failing regressions preceded origin-relative mean fixes. EM update, posterior, noise and likelihood equations were independently reviewed.

## Verification

The final checks cover 123 Rust tests in each feature mode (19 PCA, 14 PPCA, 16 MDS, and 74 existing tests) and seven Bun projection/WASM tests.

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo test --workspace --no-default-features
cargo check --workspace --no-default-features --target wasm32-unknown-unknown
cargo check -p raso --no-default-features --features umap,hdbscan,pca,mds --target wasm32-unknown-unknown
cargo +1.85 check --workspace --locked
wasm-pack build bindings/wasm --target web --out-dir ../../web/src/wasm --no-pack
cargo fmt --manifest-path bindings/wasm/Cargo.toml -- --check
cargo clippy --manifest-path bindings/wasm/Cargo.toml --target wasm32-unknown-unknown -- -D warnings
cd web
bun run check
bun test tests
bun run build
```

The local `+1.85` toolchain is Rust 1.85.1. The final wasm-pack invocation starts with its generated output directory removed. All crate keywords are under 20 characters. No pre-commit configuration is present; the repository's Cargo gates and web checks are the validation gates.

Headless Chromium exercised all four method selectors, dataset switching, the PPCA one-dimensional display on Two Moons, switching back to the existing UMAP explorer, and linked hover (both canvases change for the same hovered point). Desktop 1440px and mobile 390px screenshots were inspected; mobile document width equaled viewport width and no page errors were reported. The connected-browser runtime had no available browser, so these local checks used the installed Chromium with Playwright. Timings are device-specific observations, not performance guarantees.

## Limits and integration notes

The exact algorithms deliberately use dense matrices; PCA stores feature covariance, MDS stores sample-distance/Gram matrices. PPCA returns the last accepted EM iterate at its cap and documents its positive noise floor. PPCA has fewer latent dimensions than input features, so 2D input is shown with one latent dimension and zero vertical coordinate. All three new algorithms are currently serial; the optional parallel features do not pull in Rayon.

Facade, workspace manifest, CI feature checks, WASM binding files and Pages workflow are integration points that may overlap concurrent Python/edge-case work. No changes were made in the other worktree. No publishing, pushing or deployment was performed.
