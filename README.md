# raso

Pure-Rust manifold projection and density clustering (**PCA**, **probabilistic PCA**, **classical MDS**, **UMAP**, and **HDBSCAN**, with WASM bindings and a browser demo; **t-SNE** and Python `abi3` bindings are planned).

*Raso* (Spanish: flat, level, open, unobstructed) is about flattening high-dimensional embeddings into a 2D/3D plane where structure and clusters become legible.

## Workspace crates

| Crate | Purpose |
| --- | --- |
| [`raso`](crates/raso) | Facade with `pca`, `mds`, `umap`, `hdbscan`, and `parallel` features |
| [`raso-pca`](crates/raso-pca) | Exact centered PCA and low-rank probabilistic PCA EM |
| [`raso-mds`](crates/raso-mds) | Classical MDS from features or precomputed distances |
| [`raso-umap`](crates/raso-umap) | Pure-Rust UMAP dimensionality reduction |
| [`raso-hdbscan`](crates/raso-hdbscan) | Pure-Rust HDBSCAN density-based clustering (EOM and Leaf selection, membership probabilities, persistence) |

### Implementation scope (80/20 UMAP)

`raso-umap` currently implements a clean, intentionally simple **80/20 UMAP**:
- Exact brute-force $O(n^2)$ k-NN search (fast and exact for small-to-medium datasets up to ~10k points; avoids NN-Descent complexity for now)
- Smooth k-NN fuzzy simplicial set construction
- Curve-fitted $(a, b)$ parameters and negative-sampling SGD layout optimization
- Out-of-sample `transform` via weighted k-NN initialization + SGD refinement

`raso-hdbscan` implements core distances, mutual-reachability MST, condensed tree construction, EOM/Leaf cluster extraction, soft membership probabilities, and cluster persistence.

## Usage

Add the umbrella crate (or a single member crate like `raso-umap` / `raso-hdbscan`) from GitHub:

```toml
[dependencies]
raso = { git = "https://github.com/mmacpherson/raso" }
ndarray = "0.16"
```

```rust
use ndarray::array;
use raso::hdbscan::{DistanceMetric as HdbscanMetric, Hdbscan};
use raso::umap::{DistanceMetric as UmapMetric, Umap};

let data = array![
    [0.0, 0.0], [0.2, 0.1], [0.1, 0.3],
    [10.0, 10.0], [10.2, 10.1], [10.1, 10.3],
];

let coords = Umap::new()
    .n_neighbors(2)
    .n_components(2)
    .min_dist(0.1)
    .metric(UmapMetric::Euclidean)
    .random_state(42)
    .fit_transform(data.view())?;

let clusters = Hdbscan::new()
    .min_cluster_size(2)
    .metric(HdbscanMetric::Euclidean)
    .fit(coords.view())?;
```

### Single-threaded & `wasm32-unknown-unknown`

`rayon` parallelism is enabled by default via the `parallel` feature. Disable it for single-threaded or WebAssembly builds without `SharedArrayBuffer` / COOP+COEP headers:

```toml
[dependencies]
raso = { git = "https://github.com/mmacpherson/raso", default-features = false, features = ["pca", "mds", "umap", "hdbscan"] }
```

## PCA, probabilistic PCA and classical MDS

```rust
use ndarray::array;
use raso::{pca::{Pca, Ppca}, mds::Mds};

let x = array![[1., 0., 0.], [-1., 0., 0.],
               [0., 2., 0.], [0., -2., 0.],
               [0., 0., 0.5], [0., 0., -0.5]];
let mut pca = Pca::new().n_components(2);
let scores = pca.fit_transform(x.view())?;
let reconstructed = pca.inverse_transform(scores.view())?;
let posterior = Ppca::new().n_components(2).random_state(42)
    .max_iter(500).tol(1e-6).fit_transform(x.view())?;
let coords = Mds::new().n_components(2).fit_transform(x.view())?;
```

- **PCA** centers features without standardizing them. Component rows are orthonormal; explained variances use the sample divisor `n - 1`. A scale-normalized cyclic Jacobi solver diagonalizes the feature covariance matrix. Memory is `O(n*d + d²)` and time is `O(n*d² + d³)` for bounded sweeps. Wide data may favor PPCA instead.
- **PPCA** fits the isotropic-noise latent Gaussian model from Tipping & Bishop (1999) by EM. It never forms a `d × d` covariance matrix: iteration cost is `O(n*d*k + (n+d)*k² + k³)`. Component rows are loadings, not orthonormal PCA axes; transforms are posterior latent means and inverse transforms are generative reconstructions. Require `0 < k < d` and `k < n`. A documented scale-relative positive noise floor handles rank deficiency. The last accepted iterate is returned at the iteration cap; inspect `log_likelihood_history()` and `noise_variance()` when assessing convergence.
- **Classical MDS** double-centers squared distances and diagonalizes the resulting Gram matrix with a pure-Rust Jacobi solver. `fit_transform` accepts feature rows; `fit_transform_distances` accepts a symmetric nonnegative distance matrix with a zero diagonal. `eigenvalues()` includes negative modes for diagnosis; the embedding uses only positive modes and zero-fills remaining requested dimensions. Memory is `O(n²)` and bounded-sweep time is `O(n³)`. This is classical scaling, not iterative SMACOF stress minimization.

For Euclidean feature distances, classical MDS and PCA agree up to rotations/reflections. Prefer these for global linear structure; use UMAP to examine nonlinear neighborhoods without treating its inter-cluster gaps as original distances. PPCA provides a linear probabilistic model rather than a nonlinear embedding. The new exact solvers/EM currently run serially; their `parallel` feature is reserved and adds no Rayon dependency.

### Browser comparison

The [Pages demo](https://mmacpherson.github.io/raso/) includes **Who wore it better? A vs. B**. Both panels receive the same source data, share source-space HDBSCAN colors and linked point highlighting, and display independent projection timings. Axis aspect ratios are preserved within each view; each view fits its own scale. PPCA on a 2D input uses one latent dimension (the vertical display coordinate is zero).

```bash
wasm-pack build bindings/wasm --target web --out-dir ../../web/src/wasm --no-pack
cd web
bun install --frozen-lockfile
bun test tests
bun run check
bun run build
```

The WASM API adds `pca_fit_transform`, `ppca_fit_transform` and `mds_fit_transform`; all consume flat row-major inputs and return flat row-major embeddings. PPCA takes an iteration cap, tolerance and BigInt seed. Invalid inputs return JavaScript errors.

The numerical tests were committed before implementation. Reference provenance and fixtures are in [PCA tests](docs/tests-pca.md), [PPCA tests](docs/tests-ppca.md) and [MDS tests](docs/tests-mds.md); the tests use reference numbers and geometry-aware comparisons rather than depending on Python/R at runtime.

## Development

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo test --workspace --no-default-features
cargo check --workspace --no-default-features --target wasm32-unknown-unknown
```

## Roadmap

- `raso-tsne` crate
- `bindings/python` (PyO3 `abi3-py311` wheels for Python 3.11–3.15+)
- Approximate k-NN (NN-Descent) for larger datasets in `raso-umap`

## License

MIT — see [LICENSE](LICENSE).
