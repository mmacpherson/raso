# raso

<p align="center">
  <img src="assets/raso-banner.jpg" alt="raso — high dimensions, low profile." width="100%">
</p>

[![CI](https://github.com/mmacpherson/raso/actions/workflows/ci.yml/badge.svg)](https://github.com/mmacpherson/raso/actions/workflows/ci.yml)
[![Pages](https://github.com/mmacpherson/raso/actions/workflows/pages.yml/badge.svg)](https://mmacpherson.github.io/raso/)

[![PyPI](https://img.shields.io/pypi/v/raso.svg)](https://pypi.org/project/raso/)
[![crates.io](https://img.shields.io/crates/v/raso.svg)](https://crates.io/crates/raso)
[![Python versions](https://img.shields.io/pypi/pyversions/raso.svg)](https://pypi.org/project/raso/)
[![Downloads](https://img.shields.io/pypi/dm/raso.svg)](https://pypi.org/project/raso/)

[![License](https://img.shields.io/github/license/mmacpherson/raso.svg)](https://github.com/mmacpherson/raso/blob/main/LICENSE)
[![Operating System](https://img.shields.io/badge/OS-Linux_%7C_macOS_%7C_Windows-blue)](https://pypi.org/project/raso/)
[![Built with uv](https://img.shields.io/badge/Built%20with-uv-purple.svg)](https://github.com/astral-sh/uv)

**High dimensions, low profile.**

Pure-Rust dimensionality reduction and clustering, available as a Rust crate, a Python package, and a WebAssembly module, with an [interactive demo](https://mmacpherson.github.io/raso/) for comparing methods side by side.

- **Projection:** PCA, truncated SVD, probabilistic PCA, kernel PCA, classical MDS, Isomap, spectral embedding, t-SNE, UMAP, PaCMAP
- **Clustering:** k-means, Gaussian mixtures, agglomerative, DBSCAN, HDBSCAN

No Numba, LLVM, or native BLAS/LAPACK dependencies.

*Raso* (Spanish: flat, level, open, unobstructed) is about flattening high-dimensional embeddings into a 2D/3D plane where structure and clusters become legible.

## Quick Start

> This README describes `main`, which will be released as **0.4**. The latest release on crates.io and PyPI is
> **0.3.0**; its README is on [crates.io](https://crates.io/crates/raso/0.3.0). Where 0.4 differs from 0.3.0, the
> difference is noted below.

### Python

```bash
pip install raso
```

One `abi3` wheel per platform covers Python 3.11 and later.

```python
import numpy as np
from raso import HDBSCAN, KernelPCA, PaCMAP, UMAP

X = np.random.default_rng(42).normal(size=(200, 32))

coords = UMAP(n_components=2, n_neighbors=15, metric="cosine", random_state=42).fit_transform(X)
labels = HDBSCAN(min_cluster_size=5).fit_predict(coords)

kpca = KernelPCA(n_components=2, kernel="rbf", gamma=0.1).fit_transform(X)
pacmap = PaCMAP(n_neighbors=10, random_state=42).fit_transform(X)
```

All 15 estimators (`PCA`, `PPCA`, `TruncatedSVD`, `KernelPCA`, `MDS`, `SpectralEmbedding`, `Isomap`, `PaCMAP`, `UMAP`, `TSNE`, `HDBSCAN`, `KMeans`, `DBSCAN`, `AgglomerativeClustering`, `GaussianMixture`) accept dense NumPy-compatible array-like inputs and follow a scikit-learn-compatible API (`fit`, `fit_transform`, `transform`, `fit_predict`, `get_params`, `set_params`, cloning/pipeline protocol) without requiring `scikit-learn` at runtime.

### Rust

```toml
[dependencies]
raso = "0.3"   # latest release; use "0.4" once it is published
ndarray = "0.16"
```

```rust
use ndarray::array;
use raso::cluster::hdbscan::DistanceMetric as HdbscanMetric;
use raso::cluster::{Hdbscan, KMeans};
use raso::projection::umap::DistanceMetric as UmapMetric;
use raso::projection::{Pca, Umap};

let data = array![
    [0.0, 0.0, 0.1], [0.2, 0.1, 0.0], [0.1, 0.3, 0.2],
    [10.0, 10.0, 9.9], [10.2, 10.1, 10.0], [10.1, 10.3, 9.8],
];

let linear = Pca::new().n_components(2).fit_transform(data.view())?;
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
let km = KMeans::new().n_clusters(2).random_state(42).fit_predict(data.view())?;
```

#### Single-threaded & `wasm32-unknown-unknown`

`rayon` parallelism is enabled by default via the `parallel` feature. Disable it for single-threaded or WebAssembly builds. From 0.4, `parallel` is the crate's only feature:

```toml
[dependencies]
raso = { version = "0.4", default-features = false }
```

In 0.3.0, `default-features = false` also disables every algorithm, so name the ones you use:

```toml
[dependencies]
raso = { version = "0.3", default-features = false, features = ["projection", "cluster"] }
```

## Modules & features

All algorithms live in one `raso` crate, organized into two namespaces, and are always compiled. The only feature, `parallel` (on by default), enables Rayon:

| Module | Algorithms |
| --- | --- |
| `raso::projection` | PCA, PPCA, Truncated SVD, Kernel PCA, Classical MDS, Spectral Embedding, Isomap, PaCMAP, t-SNE, UMAP |
| `raso::cluster` | HDBSCAN, k-Means (k-Means++), DBSCAN, Agglomerative (Ward/Complete/Average/Single), Gaussian Mixture Models |

In 0.3.0 each algorithm has its own feature (`pca`, `umap`, `kmeans` and so on, grouped as `projection` and `cluster`, all on by default). 0.4 removes them: drop them from `features = [...]` when upgrading.

## Browser playground

The [Pages demo](https://mmacpherson.github.io/raso/) offers **Single method** and
**Compare two methods** with all ten projection methods and five clusterers,
plus unclustered coloring. Both modes use the same built-in or locally uploaded
CSV/Parquet table. Compare panels share source-space colors and linked hover,
with independent projection settings and timing. Axis proportions are preserved;
PPCA on a two-feature input has one output dimension.

Uploads support feature selection, a label/ID column, optional z-score
standardization, and seeded subsampling. Missing/non-finite feature rows are
counted and removed. File limits are 64 MiB, 100,000 rows, 256 columns, and five
million cells (Parquet also has a 256 MiB decoded-size limit). Dense methods get
size advisories rather than a 2,000-row cap. Parsing and fitting run in a
cancellable worker; data is never sent to a server. See [web/README.md](web/README.md)
for exact preparation semantics and reproducible browser checks.

```bash
wasm-pack build bindings/wasm --target web --out-dir ../../web/src/wasm --no-pack
cd web
bun install --frozen-lockfile
bun test tests
bun run check
bun run build
```

## Methods & implementation notes

### PCA, probabilistic PCA, and classical MDS

```rust
use ndarray::array;
use raso::projection::{Mds, Pca, Ppca};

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
- **PPCA** fits the isotropic-noise latent Gaussian model from Tipping & Bishop (1999). The default solver is the closed-form maximum-likelihood solution (divisor `n`) from a Jacobi eigendecomposition of the `min(n, d)`-square covariance or Gram matrix. `.solver(PpcaSolver::Em)` selects EM, which never forms a `d × d` or `n × n` matrix (iteration cost `O(n*d*k + (n+d)*k² + k³)`) and stops when the estimated remaining relative parameter change is within `tol`; `stop_reason()` distinguishes convergence, numerical stalling and the iteration cap. Component rows are loadings, not orthonormal PCA axes; `transform` returns posterior latent means, `inverse_transform` the optimal reconstruction `W (W'W)^+ M z + mean` (Tipping & Bishop section 3.4), so a round trip is PCA's projection onto the principal subspace, and `observation_mean` the generative mapping `W z + mean`. Require `0 < k < d` and `k < n`. A documented scale-relative positive noise floor handles rank deficiency.
- **Classical MDS** double-centers squared distances and diagonalizes the resulting Gram matrix with a pure-Rust Jacobi solver. `fit_transform` accepts feature rows; `fit_transform_distances` accepts a symmetric nonnegative distance matrix with a zero diagonal. `eigenvalues()` includes negative modes for diagnosis; the embedding uses only positive modes and zero-fills remaining requested dimensions. Memory is `O(n²)` and bounded-sweep time is `O(n³)`. This is classical scaling, not iterative SMACOF stress minimization.

### Truncated SVD, Kernel PCA, Spectral Embedding, Isomap, and PaCMAP

```rust
use raso::projection::{Isomap, Kernel, KernelPca, Pacmap, SpectralEmbedding, TruncatedSvd};
// x is an ndarray feature matrix; choose k < n_samples for graph methods.
let linear = TruncatedSvd::new().n_components(2).fit_transform(x.view())?;
let nonlinear = KernelPca::new().n_components(2)
    .kernel(Kernel::Rbf { gamma: 0.1 }).fit_transform(x.view())?;
let spectral = SpectralEmbedding::new().n_neighbors(10).fit_transform(x.view())?;
let geodesic = Isomap::new().n_neighbors(10).fit_transform(x.view())?;
let pairwise = Pacmap::new().n_neighbors(10).random_state(42).fit_transform(x.view())?;
```

- **Truncated SVD (LSA)** leaves the mean intact and diagonalizes a dense feature Gram matrix. Component rows are orthonormal; singular values are descending, while explained variances describe the *centered population variance* of the uncentered scores (as in scikit-learn). Supports `transform` and `inverse_transform`. Cost is `O(n d² + d³)`, memory `O(n d + d²)`. Accepts dense matrices (not a randomized or sparse SVD solver).
- **Kernel PCA** centers an RBF, polynomial, or cosine Gram matrix. Positive modes yield nonlinear coordinates; requested zero modes are zero-filled. Out-of-sample `transform` uses the training kernel means. Python defaults `gamma=None` to `1/n_features`; Rust defaults to `gamma=1`. Cost `O(n² d + n³)`, memory `O(n² + n d)`.
- **Spectral embedding** uses the symmetrized directed kNN connectivity graph, `W = (A + Aᵀ)/2`, excluding self edges. It solves the normalized Laplacian and returns `D⁻¹ᐟ²u` for the smallest nontrivial modes, omitting the connected graph's trivial mode. `KnnGraph`, `affinity()`, and `normalized_laplacian()` are available for reuse. No out-of-sample transform is defined.
- **Isomap** uses a union kNN distance graph, exact all-pairs shortest paths, and classical MDS. Out-of-sample `transform` extends geodesics through nearest training neighbors and projects into the fitted MDS axes. Spectral embedding and Isomap both reject disconnected graphs: increase neighbors or analyze components separately. Both use dense `O(n²)` storage and bounded `O(n³)` work.
- **PaCMAP** uses exact locally scaled nearest neighbors, second-of-six mid-near sampling, and non-neighbor further pairs with the original three-phase rational losses and Adam (`[100, 100, 250]` default iterations; Python/WASM total `n_iter` scales in the `100:100:250` ratio). Seeded Gaussian initialization and `f64` arithmetic are deterministic.

### t-SNE, UMAP, and HDBSCAN

- **t-SNE** (`raso::projection::tsne`) implements exact t-distributed stochastic neighbor embedding with perplexity-matched Gaussian affinities (row-normalized before squaring for scale invariance across extreme unit scales), early exaggeration, adaptive gains, and momentum.
- **UMAP** (`raso::projection::umap`) uses exact brute-force $O(n^2)$ k-NN search (fast and exact for small-to-medium datasets up to ~10k points), smooth k-NN fuzzy simplicial sets, curve-fitted $(a, b)$ parameters, umap-learn's legacy (0.5.x / 0.6.0 default) spectral initialisation of the fuzzy graph (sparse Lanczos on the normalized Laplacian, multi-component layout for disconnected graphs; `UmapInit::Random` selectable), negative-sampling SGD layout optimization, and out-of-sample `transform` via weighted k-NN initialization + SGD refinement.
- **HDBSCAN** (`raso::cluster::hdbscan`) implements core distances, mutual-reachability MST, condensed tree construction, EOM/Leaf cluster extraction, soft membership probabilities, and cluster persistence.

Reference provenance and numerical fixtures live in [docs/](docs/) (`tests-pca.md`, `tests-ppca.md`, `tests-mds.md`, `tests-svd-kernel.md`, `tests-manifold.md`, `tests-pacmap.md`).

## Development

```bash
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo test
cargo test --no-default-features
cargo check --no-default-features --target wasm32-unknown-unknown
```

Rust 1.85 is the minimum for building the library, and CI checks the library at
that version. The test suite needs a newer toolchain because of dev-dependencies
(proptest 1.12 requires 1.88).

## Roadmap

- Approximate k-NN (NN-Descent) for larger datasets in UMAP

## License

MIT — see [LICENSE](LICENSE).

## Clustering in original feature space

```python
from raso import KMeans, DBSCAN, AgglomerativeClustering, GaussianMixture
labels = KMeans(n_clusters=4, random_state=42).fit_predict(X)
mixture = GaussianMixture(n_components=4, covariance_type="diag", random_state=42).fit(X)
probabilities = mixture.predict_proba(X)
```

Rust exposes these methods under `raso::cluster`. These methods are serial and require no Rayon or
 native numerical libraries. K-means uses multiple k-means++ restarts and exposes
 Euclidean distances via `transform`. DBSCAN's radius includes boundary points
 and the point itself; cosine distance between two zero vectors is zero, and
 between zero and nonzero vectors is one. Agglomerative clustering returns the
 full merge tree, even when only a subset of clusters is requested; Ward requires
 Euclidean distance. DBSCAN and agglomerative clustering have no out-of-sample
 prediction method. Gaussian mixtures expose fitted covariance arrays, sample
 log likelihoods, AIC/BIC, and a convergence flag. The reported lower bound is
 the returned model's mean log likelihood. Singular covariances require positive
 `reg_covar`; values outside representable floating-point range return errors.

These implementations accept dense data. DBSCAN needs quadratic neighborhood
 storage; agglomerative clustering takes O(n²) time and, except for single
 linkage (linear), quadratic storage. GMM full/tied covariances include dense
 factorization costs. The demo's
 clustering selector fits original features once, sharing colors across both
 projections; changing the projection does not redefine cluster membership.
