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

All 15 estimators (`PCA`, `PPCA`, `TruncatedSVD`, `KernelPCA`, `MDS`, `SpectralEmbedding`, `Isomap`, `PaCMAP`, `UMAP`, `TSNE`, `HDBSCAN`, `KMeans`, `DBSCAN`, `AgglomerativeClustering`, `GaussianMixture`) accept dense NumPy-compatible array-like inputs and follow scikit-learn's estimator protocol without requiring `scikit-learn` at runtime: `fit`, `get_params` and `set_params`, cloning with `sklearn.base.clone`, `__sklearn_tags__`, and fitted attributes (ending in `_`, plus `n_features_in_`) that exist only after fitting. Projections also have `fit_transform`, and `PCA`, `PPCA`, `TruncatedSVD`, `KernelPCA`, `Isomap` and `UMAP` have `transform` for new samples; clusterers have `fit_predict`, and `KMeans` and `GaussianMixture` have `predict`.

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
let hdbscan_labels = clusters.labels();
let km = KMeans::new().n_clusters(2).random_state(42).fit_predict(data.view())?;
```

On `main` (0.4), each estimator is a settings value: `fit(&self)` returns a fitted model (`Pca` → `PcaModel`, `Hdbscan` → `HdbscanModel`, and so on) that holds the results and any out-of-sample methods. See [Parameters and fitted models](#parameters-and-fitted-models).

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

### Parameters and fitted models

From 0.4 every estimator is split in two. The parameters type (`Pca`, `Umap`, `KMeans`, ...) holds only settings, with builder setters, and is `Clone`, `Debug` and `Default`. `fit(&self, x)` returns `Result<Model, Error>`: the model type (`PcaModel`, `UmapModel`, `KMeansModel`, ...) holds the fitted results behind plain getters and has the out-of-sample methods (`transform`, `inverse_transform`, `predict`, ...), and nothing else. A model has no setters, so its results and its `transform` cannot change after fitting, and one parameters value can fit many datasets. The conveniences `fit_transform` (projections), `fit_predict` (all five clusterers), `fit_transform_distances` (MDS) and `fit_transform_affinity` (spectral embedding) remain and return owned arrays. Every clusterer's labels are an `Array1<i32>`.

| 0.3 | 0.4 |
| --- | --- |
| `let mut p = Pca::new().n_components(2); p.fit(x.view())?; p.components().unwrap()` | `let m = Pca::new().n_components(2).fit(x.view())?; m.components()` |
| `p.transform(y)` (could return `NotFitted`) | `m.transform(y)` on the model |
| `Pca::new().fit_transform(x)` | unchanged |
| `tsne.fit_transform(x)?` then `tsne.kl_divergence().unwrap()` | `let m = Tsne::new().fit(x)?; m.embedding(); m.kl_divergence()` |
| `mds.fit_transform_distances(d)?` then `mds.eigenvalues()` | `let m = Mds::new().fit_distances(d)?; m.embedding(); m.eigenvalues()` |
| `spectral.fit_transform_affinity(a)?` then `spectral.affinity()` | `let m = SpectralEmbedding::new().fit_affinity(a)?; m.affinity()` |
| `let mut k = KMeans::new(); k.fit(x)?; k.labels().unwrap()` | `let m = KMeans::new().fit(x)?; m.labels()` |
| `KMeans::new().fit_predict(x)` | unchanged (DBSCAN and agglomerative too) |
| `gmm.fit(x)?; gmm.predict(x)?` for training labels | also `GaussianMixture::new().fit_predict(x)?`, which is `fit` then `predict` on the same rows (as scikit-learn's `fit_predict`) |
| `gmm.fit(x)?; gmm.predict(y)?; gmm.converged()` | `let m = GaussianMixture::new().fit(x)?; m.predict(y)?; m.converged()` |
| `let r = Hdbscan::new().fit(x)?; r.labels` | `let m = Hdbscan::new().fit(x)?; m.labels()`, or `Hdbscan::new().fit_predict(x)?` (`HdbscanResult` is now `HdbscanModel`; `labels`, `probabilities` and `cluster_persistence` are `Array1`, not `Vec`) |
| `ppca.log_likelihood_history()` returned `&[f64]` (0.4 development) | `m.log_likelihood_history()` returns `&Array1<f64>` |
| `pacmap.pairs().unwrap().neighbors` (a public `Vec<[usize; 2]>` field; also `mid_near`, `further`) | `m.pairs().neighbors()`: a getter returning an `(m, 2)` `Array2<usize>` of `[i, j]` rows, as in the Python binding |
| `match e { PcaError::NotFitted => .. }` | removed from every error enum |
| `umap.n_neighbors(..)` after `fit` changed what `transform` used | `UmapModel::transform` uses the settings of its fit |
| `raso::projection::umap::{graph, layout, nn, distance}`, `raso::projection::tsne::{affinity, distance}`, `raso::cluster::hdbscan::distance`, `pacmap::{phase_weights, pair_objective_gradient, PairKind}`, `tsne::joint_probabilities` | no longer public; the `DistanceMetric` enums stay public |

Models with an embedding or labels also have a consuming `into_embedding()` or `into_labels()`, so the result can be taken without a copy.

### Progress and early stop

Every fit route has a `_with` twin that takes an observer, called on the calling thread between units of work:

```rust
use std::ops::ControlFlow;
use raso::{Phase, Progress, Total};

let model = Umap::new().n_epochs(500).fit_with(x.view(), |p: &Progress| {
    if p.phase == Phase::Optimization {
        if let Total::Exact(total) = p.total {
            eprintln!("epoch {} of {total}", p.step);
        }
    }
    ControlFlow::Continue(()) // or ControlFlow::Break(()) to stop
})?;
```

- **Events:** each entry into a phase opens a numbered segment with a `step == 0` event; each completed unit then raises `step` by one, and `total` (`Exact`, `AtMost` for convergence loops, or `Unknown`) is fixed for the segment. Which phases an estimator reports, and how fine its units are, may change in a minor release. There is no "finished" event: the return of `fit_with` is completion, and an `AtMost` segment may end below its ceiling (UMAP's block eigensolver can converge with only its entry event). A fit may send no events at all, for example HDBSCAN with fewer rows than `min_cluster_size`, or MDS given all-zero distances.
- **Stopping:** before a usable model exists, `Break` returns the estimator's `Interrupted` error. Once t-SNE, UMAP, PaCMAP, k-means, Gaussian mixtures or EM-solved PPCA have completed a main-loop unit, `Break` returns the model at the last completed unit, with `stopped_early()` true; k-means and Gaussian mixtures return the best run so far. That candidate is finalized as usual (its final likelihood, KL divergence or reconstruction), and finalization may still return the estimator's ordinary numerical error; a stop never starts another restart or falls back to an earlier one. The other nine estimators always return `Interrupted`. A stop never turns into a fallback, such as UMAP's random start.
- **No cost when unused:** `fit` takes the same path as before, and `fit_with` with an observer that always continues gives bit-identical results.

In Python, `fit`, `fit_transform` and `fit_predict` take `callback=`, called with a `raso.Progress` (`segment`, `phase`, `step`, `total`, `total_kind`, `restart`, `objective`):

```python
from tqdm import tqdm

with tqdm() as bar:

    def on_progress(p: raso.Progress) -> None:
        if p.phase == "optimization":
            if p.step == 0:  # a new segment, such as k-means' next restart
                bar.reset(total=p.total)
            bar.n = p.step
            bar.refresh()

    model = raso.UMAP(n_epochs=500).fit(X, callback=on_progress)
```

Each segment opens with a `step == 0` event, so `bar.reset(total=p.total)` there starts the bar again when a fit has more than one segment, such as each restart of `KMeans` or `GaussianMixture`. To stop after a time budget:

```python
import time
from typing import Literal

deadline = time.monotonic() + 5.0

def stop_after(p: raso.Progress) -> Literal["stop"] | None:
    return "stop" if time.monotonic() >= deadline else None

model = raso.UMAP(n_epochs=500).fit(X, callback=stop_after)
```

- **Return values are strict:** `None` continues, exactly `"stop"` stops, and anything else raises `TypeError` (so `lambda p: bar.update(1)`, which returns `True`, is an error rather than a silent stop). An `async def` callback is rejected before the fit starts.
- **A stop before a usable model raises `raso.Interrupted`** (a `RuntimeError`); a stop after one returns it with `stopped_early_` true on `TSNE`, `UMAP`, `PaCMAP`, `KMeans`, `GaussianMixture` and `PPCA`. An exception raised in the callback propagates as itself.
- **A fit commits only when it succeeds:** after any error, including a stop before a model, a callback or signal exception, or a failure computing `fit_transform`'s or `fit_predict`'s result, the estimator is exactly as it was. The new state is published in one step at the end, so a signal never leaves a mix of old and new attributes. Parameters are read once at the start, so `set_params` during a fit affects the next one. Refitting an estimator from inside its own fit raises `RuntimeError`.
- **Ctrl-C** stops a fit on the main thread at its next checkpoint: signals are polled at most every 100 ms, which is a throttle, not a latency bound, since nothing is polled between checkpoints. A fit in another thread is not cancelled by Ctrl-C; return `"stop"` from a callback when a `threading.Event` is set instead. On Windows a console Ctrl-C reaches the fit the same way (Python's `SIGINT` handler, polled at checkpoints); the tests deliver it with `signal.raise_signal`, since a console Ctrl-C event cannot be sent to one process alone in CI.

In JavaScript and TypeScript, every `fit`, `fitTransform` and `fitPredict` takes a third argument, `{ onProgress }`, called synchronously with the same seven fields (`totalKind`, and `restart` as `{ index, of }`, with `null` for absence). It returns `"stop"` or nothing; anything else, a promise included, throws `RasoError` code `InvalidOption`. A stop before a usable model throws code `Interrupted`; a stop after one returns it with `stoppedEarly` true (t-SNE, UMAP, PaCMAP, k-means, Gaussian mixtures, PPCA), and `nIter` (t-SNE, PaCMAP, k-means, Gaussian mixtures, PPCA) or UMAP's `nEpochsRun` counts what ran. Errors the binding raises are `RasoError`s; whatever `onProgress` throws passes through unchanged. Inside `onProgress`, any raso call that enters the WebAssembly module (a fit, `init`, `version`, a model's getters or methods) throws `Reentrant`; `isReady()`, `isPoisoned()` and a model's `disposed` stay usable, and `free()` marks the model disposed at once, deferring only its WebAssembly destructor until the fit returns. A synchronous fit blocks the event loop, so it takes no `AbortSignal`; to cancel from a page, run the fit in a worker and post the events, setting a bar from the cumulative `step`.

Python changes in 0.4:

- **`GaussianMixture` seeds with 0 by default** (`random_state=None` meant seed 42 in 0.3.0), matching the Rust default. Pass `random_state=42` to reproduce a 0.3.0 fit. `KMeans` still uses 42.
- `PCA`, `PPCA`, `MDS`, `TSNE`, `UMAP` and `HDBSCAN` now follow the same estimator protocol as the other nine classes: `get_params`, `set_params`, `sklearn.base.clone` and `__sklearn_tags__`. `HDBSCAN` is a clusterer for scikit-learn, and precomputed `MDS` and `SpectralEmbedding` are tagged pairwise. On those six classes this changes four behaviours, as in scikit-learn:
  1. Fitted attributes such as `components_` or `init_used_` do not exist before `fit`; in 0.3.0 they were `None`.
  2. Parameters are validated when fitting, not in the constructor. For example, `UMAP(metric="bad")` raises at `fit`, and `PCA(n_components=-1)` raises its `OverflowError` at `fit`.
  3. Setting a parameter attribute after construction (`pca.n_components = 3`, or `set_params`) takes effect at the next `fit`. In 0.3.0, `PCA`, `PPCA` and `UMAP` built their native model in the constructor and ignored such changes.
  4. A method that needs a fitted model (`transform`, `inverse_transform`, `observation_mean`), called before `fit`, raises `NotFittedError("Estimator is not fitted")` instead of `ValueError("model has not been fitted")`. With scikit-learn installed this is `sklearn.exceptions.NotFittedError`, which subclasses both `ValueError` and `AttributeError`, so `except ValueError` still catches it. Without scikit-learn it is a plain `ValueError`. Code that matched the old message text needs updating.
- `HDBSCAN` rejects complex input with `ValueError("Complex data is not supported")`, as the other clusterers do. In 0.3.0 it converted such input with NumPy's `ComplexWarning`, dropping the imaginary part.
- New parameters:
  - `UMAP(init="spectral" | "random")`;
  - `PPCA(solver="closed_form" | "em")`;
  - `PaCMAP(num_iters=(a, b, c))` for explicit phase lengths;
  - `SpectralEmbedding(affinity="nearest_neighbors" | "precomputed")`.
- New fitted attributes:
  - `PPCA`: `solver_used_`, `stop_reason_`, `converged_`, `n_iter_`, `log_likelihood_history_`;
  - `SpectralEmbedding`: `eigenvalues_`, `affinity_matrix_`, `normalized_laplacian_`;
  - `Isomap`: `dist_matrix_`;
  - `PaCMAP`: `pair_neighbors_`, `pair_mid_near_`, `pair_further_`, `n_iter_`;
  - `TSNE`: `n_iter_`;
  - `UMAP`: `n_epochs_run_` (epochs run: `n_epochs`, fewer if a callback stopped the fit, 0 when the graph has no edges);
  - `stopped_early_` on `TSNE`, `UMAP`, `PaCMAP`, `KMeans`, `GaussianMixture` and `PPCA` (whose `stop_reason_` is then `"stopped"` if EM would have continued).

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

The demo uses the WebAssembly package in [bindings/wasm/js](bindings/wasm/js), `@mmacpherson/raso`. It is not
published to npm yet; that is planned for 0.4.0. Build and test it, then the demo:

```bash
make test-web   # builds bindings/wasm/js (wasm-pack + TypeScript), tests it, then tests and builds web/
```

### JavaScript and TypeScript (WebAssembly)

The package mirrors the Rust API: each estimator has `fit(x, options)`, which returns a model to free, plus a one-shot
`fitTransform` or `fitPredict`. Data is a row-major `{ data, rows, cols }` matrix (a `Float32Array` or nested arrays are
converted), options are camelCase objects whose omitted fields keep the Rust defaults, and every error is a `RasoError`
with a stable `code`.

```ts
import { init, Umap, Hdbscan } from "@mmacpherson/raso";

await init(); // in Node or Bun, pass the .wasm bytes: init(bytes)
const x = { data: new Float64Array(rows * cols), rows, cols };
const umap = Umap.fit(x, { nNeighbors: 15, randomState: 42 });
const labels = Hdbscan.fitPredict(umap.embedding, { minClusterSize: 5 });
const projected = umap.transform(newRows);
umap.free(); // models hold WebAssembly memory; free() is idempotent
```

Where the runtime supports explicit resource management, `using umap = Umap.fit(x)` frees the model at the end of the
block; typing `using` needs TypeScript 5.2 or later with the `esnext.disposable` lib. A model that is never freed is
released when it is garbage collected, but collection may come late or not at all, so free models you are done with.
`Model` is the type of any fitted model.

Fits are synchronous and single-threaded, so run large ones in a Web Worker, as the demo does. After a Rust panic (a
WebAssembly trap), the module is unusable and every call throws `RasoError` code `Poisoned`; start a fresh worker. A seed reproduces a layout on the same platform, not between the browser and native code; see
[Reproducibility](#reproducibility).

## Methods & implementation notes

### PCA, probabilistic PCA, and classical MDS

```rust
use ndarray::array;
use raso::projection::{Mds, Pca, Ppca};

let x = array![[1., 0., 0.], [-1., 0., 0.],
               [0., 2., 0.], [0., -2., 0.],
               [0., 0., 0.5], [0., 0., -0.5]];
let pca = Pca::new().n_components(2).fit(x.view())?;
let scores = pca.transform(x.view())?;
let reconstructed = pca.inverse_transform(scores.view())?;
let posterior = Ppca::new().n_components(2).random_state(42)
    .max_iter(500).tol(1e-6).fit_transform(x.view())?;
let coords = Mds::new().n_components(2).fit_transform(x.view())?;
```

- **PCA** centers features without standardizing them. Component rows are orthonormal; explained variances use the sample divisor `n - 1`. A scale-normalized cyclic Jacobi solver diagonalizes the feature covariance matrix. Memory is `O(n*d + d²)` and time is `O(n*d² + d³)` for bounded sweeps. Wide data may favor PPCA instead.
- **PPCA** fits the isotropic-noise latent Gaussian model from Tipping & Bishop (1999). The default solver is the closed-form maximum-likelihood solution (divisor `n`) from a Jacobi eigendecomposition of the `min(n, d)`-square covariance or Gram matrix. `.solver(PpcaSolver::Em)` selects EM, which never forms a `d × d` or `n × n` matrix (iteration cost `O(n*d*k + (n+d)*k² + k³)`) and stops when the estimated remaining relative parameter change is within `tol`; `stop_reason()` distinguishes convergence, numerical stalling and the iteration cap. Component rows are loadings, not orthonormal PCA axes; `transform` returns posterior latent means, `inverse_transform` the optimal reconstruction `W (W'W)^+ M z + mean` (Tipping & Bishop section 3.4), so a round trip is PCA's projection onto the principal subspace, and `observation_mean` the generative mapping `W z + mean`. Require `0 < k < d` and `k < n`. A documented scale-relative positive noise floor handles rank deficiency.
- **Classical MDS** double-centers squared distances and diagonalizes the resulting Gram matrix with a pure-Rust Jacobi solver. `fit` accepts feature rows; `fit_distances` accepts a symmetric nonnegative distance matrix with a zero diagonal; both return an `MdsModel` (`fit_transform` and `fit_transform_distances` return just the embedding). The model's `eigenvalues()` includes negative modes for diagnosis; the embedding uses only positive modes and zero-fills remaining requested dimensions. Memory is `O(n²)` and bounded-sweep time is `O(n³)`. This is classical scaling, not iterative SMACOF stress minimization.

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
- **PaCMAP** uses exact locally scaled nearest neighbors, second-of-six mid-near sampling, and non-neighbor further pairs with the original three-phase rational losses and Adam (`[100, 100, 250]` default iterations; Python/WASM total `n_iter` scales in the `100:100:250` ratio, and Python's `num_iters` sets the three phases directly). Seeded Gaussian initialization and `f64` arithmetic are deterministic.

### t-SNE, UMAP, and HDBSCAN

- **t-SNE** (`raso::projection::tsne`) implements exact t-distributed stochastic neighbor embedding with perplexity-matched Gaussian affinities (row-normalized before squaring for scale invariance across extreme unit scales), early exaggeration, adaptive gains, and momentum.
- **UMAP** (`raso::projection::umap`) uses exact brute-force $O(n^2)$ k-NN search (fast and exact for small-to-medium datasets up to ~10k points), smooth k-NN fuzzy simplicial sets, curve-fitted $(a, b)$ parameters, umap-learn's legacy (0.5.x / 0.6.0 default) spectral initialisation of the fuzzy graph (sparse Lanczos on the normalized Laplacian, multi-component layout for disconnected graphs; `UmapInit::Random` selectable), negative-sampling SGD layout optimization, and out-of-sample `transform` via weighted k-NN initialization + SGD refinement.
- **HDBSCAN** (`raso::cluster::hdbscan`) implements core distances, mutual-reachability MST, condensed tree construction, EOM/Leaf cluster extraction, soft membership probabilities, and cluster persistence.

Reference provenance and numerical fixtures live in [docs/](docs/) (`tests-pca.md`, `tests-ppca.md`, `tests-mds.md`, `tests-svd-kernel.md`, `tests-manifold.md`, `tests-pacmap.md`).

### Reproducibility

The same data, parameters, seed, platform and build give the same result, and the parallel and serial native builds
agree. Results are not guaranteed to be bit-identical across platforms: maths libraries differ in the last bit of
`exp` and `pow`, and for UMAP, t-SNE and spectral embedding that grows into visibly different layouts of equal
quality (measured between native Linux and WebAssembly). umap-learn has the same property.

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
