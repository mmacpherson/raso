# Methods and implementation notes

What each method in raso computes, with its options and limits. The [README](../README.md#methods) has the summary table
of cost and memory.

- [Modules](#modules)
- [The Python estimator protocol](#the-python-estimator-protocol)
- [Progress and early stop](#progress-and-early-stop)
- [PCA, probabilistic PCA and classical MDS](#pca-probabilistic-pca-and-classical-mds)
- [Truncated SVD, Kernel PCA, spectral embedding, Isomap and PaCMAP](#truncated-svd-kernel-pca-spectral-embedding-isomap-and-pacmap)
- [t-SNE, UMAP and HDBSCAN](#t-sne-umap-and-hdbscan)
- [Clustering in original feature space](#clustering-in-original-feature-space)
- [Roadmap](#roadmap)

## Modules

All algorithms live in one `raso` crate, organized into two namespaces, and are always compiled. The only feature, `parallel` (on by default), enables Rayon:

| Module | Algorithms |
| --- | --- |
| `raso::projection` | PCA, PPCA, Truncated SVD, Kernel PCA, Classical MDS, Spectral Embedding, Isomap, PaCMAP, t-SNE, UMAP |
| `raso::cluster` | HDBSCAN, k-Means (k-Means++), DBSCAN, Agglomerative (Ward/Complete/Average/Single), Gaussian Mixture Models |

## The Python estimator protocol

All 15 estimators (`PCA`, `PPCA`, `TruncatedSVD`, `KernelPCA`, `MDS`, `SpectralEmbedding`, `Isomap`, `PaCMAP`, `UMAP`, `TSNE`, `HDBSCAN`, `KMeans`, `DBSCAN`, `AgglomerativeClustering`, `GaussianMixture`) accept dense array-like inputs of real numbers ([what is accepted and refused](../bindings/python/README.md)) and follow scikit-learn's estimator protocol without requiring `scikit-learn` at runtime: `fit`, `get_params` and `set_params`, cloning with `sklearn.base.clone`, `__sklearn_tags__`, and fitted attributes (ending in `_`, plus `n_features_in_`) that exist only after fitting. Projections also have `fit_transform`, and `PCA`, `PPCA`, `TruncatedSVD`, `KernelPCA`, `Isomap` and `UMAP` have `transform` for new samples; clusterers have `fit_predict`, and `KMeans` and `GaussianMixture` have `predict`.

## Progress and early stop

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
- **A fit publishes its fitted attributes as its last step**, after computing `fit_transform`'s or `fit_predict`'s result. For an ordinary estimator a failure before then, such as a stop before a model, an exception from the callback or an error computing that result, leaves the previous fit. Publication is a commit point: a signal raised after it can leave the new fit installed while the exception propagates. Attributes stored in the instance dict are all old or all new wherever Python code can run in the fitting thread; the [Python README](../bindings/python/README.md) covers a subclass's slots, properties and `__setattr__`, where rollback is best effort, and reads from other threads. Parameters are read once at the start, so `set_params` during a fit affects the next one. Refitting an estimator from inside its own fit raises `RuntimeError`.
- **Ctrl-C** stops a fit on the main thread at a checkpoint. Without a callback, signal checks at checkpoints are throttled to one per 100 ms; with a callback, signals are checked before and after every callback. Neither bounds how soon a fit stops, since nothing is checked between checkpoints. A fit in another thread is not cancelled by Ctrl-C; return `"stop"` from a callback when a `threading.Event` is set instead. On Windows a console Ctrl-C reaches the fit the same way (Python's `SIGINT` handler, polled at checkpoints); the tests deliver it with `signal.raise_signal`, since a console Ctrl-C event cannot be sent to one process alone in CI.

In JavaScript and TypeScript, every `fit`, `fitTransform` and `fitPredict` takes a third argument, `{ onProgress }`, called synchronously with the same seven fields (`totalKind`, and `restart` as `{ index, of }`, with `null` for absence). It returns `"stop"` or nothing; anything else, a promise included, throws `RasoError` code `InvalidOption`. A stop before a usable model throws code `Interrupted`; a stop after one returns it with `stoppedEarly` true (t-SNE, UMAP, PaCMAP, k-means, Gaussian mixtures, PPCA), and `nIter` (t-SNE, PaCMAP, k-means, Gaussian mixtures, PPCA) or UMAP's `nEpochsRun` counts what ran. Errors the binding raises are `RasoError`s; whatever `onProgress` throws passes through unchanged. Inside `onProgress`, any raso call that enters the WebAssembly module (a fit, `init`, `version`, a model's getters or methods) throws `Reentrant`; `isReady()`, `isPoisoned()` and a model's `disposed` stay usable, and `free()` marks the model disposed at once, deferring only its WebAssembly destructor until the fit returns. A synchronous fit blocks the event loop, so it takes no `AbortSignal`; to cancel from a page, run the fit in a worker and post the events, setting a bar from the cumulative `step`.

## PCA, probabilistic PCA and classical MDS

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

- **PCA** centers features without standardizing them. Component rows are orthonormal; explained variances use the sample divisor `n - 1`. A scale-normalized cyclic Jacobi solver diagonalizes the feature covariance matrix. Memory is `O(n*d + d²)` and time is `O(n*d² + d³)` for bounded sweeps. Wide data may favor PPCA instead. **Accuracy:** the solver forms the covariance matrix and diagonalizes it, which squares the condition number of the data. This can introduce eigenvalue errors on the scale of machine precision (2.2e-16) times the largest eigenvalue, with constants that depend on the data and its dimensions. Variances near or below that scale (about 1e-16 of the largest) may lose all relative accuracy, be clamped to zero or be dominated by roundoff, and the axes of such components can be wrong. Variances, and the span of a group of components, are accurate where that group is well separated from the rest of the spectrum. An individual axis is well determined only when its variance is well separated from its neighbours'; nearly tied components, anywhere in the spectrum, have ill-determined axes while their span and variances stay accurate, as with any solver. Transformed coordinates are not at full precision either. Unstandardized features of very different scales and nearly collinear columns are the usual cause. Standardize or rescale the features when their scales differ; use an SVD of the centered data when trailing components matter (scikit-learn's `svd_solver="full"`, `numpy.linalg.svd` or LAPACK). scikit-learn's default (`svd_solver="auto"`) uses the same kind of covariance solver for dense input with at most 1000 features and at least ten times as many rows; its "full" solver is usually more accurate on small singular values, though not always (raso's centering is more accurate under a large common offset). PPCA's closed form uses the same covariance or Gram route. A more accurate solver is planned as a choice.
- **PPCA** fits the isotropic-noise latent Gaussian model from Tipping & Bishop (1999). The default solver is the closed-form maximum-likelihood solution (divisor `n`) from a Jacobi eigendecomposition of the `min(n, d)`-square covariance or Gram matrix. `.solver(PpcaSolver::Em)` selects EM, which never forms a `d × d` or `n × n` matrix (iteration cost `O(n*d*k + (n+d)*k² + k³)`) and stops when the estimated remaining relative parameter change is within `tol`; `stop_reason()` distinguishes convergence, numerical stalling and the iteration cap. Component rows are loadings, not orthonormal PCA axes; `transform` returns posterior latent means, `inverse_transform` the optimal reconstruction `W (W'W)^+ M z + mean` (Tipping & Bishop section 3.4), so a round trip is PCA's projection onto the principal subspace, and `observation_mean` the generative mapping `W z + mean`. Require `0 < k < d` and `k < n`. A documented scale-relative positive noise floor handles rank deficiency.
- **Classical MDS** double-centers squared distances and diagonalizes the resulting Gram matrix with a pure-Rust Jacobi solver. `fit` accepts feature rows; `fit_distances` accepts a symmetric nonnegative distance matrix with a zero diagonal; both return an `MdsModel` (`fit_transform` and `fit_transform_distances` return just the embedding). The model's `eigenvalues()` includes negative modes for diagnosis; the embedding uses only positive modes and zero-fills remaining requested dimensions. Memory is `O(n²)` and bounded-sweep time is `O(n³)`. This is classical scaling, not iterative SMACOF stress minimization.

## Truncated SVD, Kernel PCA, spectral embedding, Isomap and PaCMAP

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

- **Truncated SVD (LSA)** leaves the mean intact and diagonalizes a dense feature Gram matrix. **Accuracy:** the solver forms the Gram matrix `XᵀX` of the uncentered data and diagonalizes it, which squares the condition number: its eigenvalues are the squared singular values. This can introduce errors on the scale of machine precision (2.2e-16) times the largest eigenvalue, with constants that depend on the data and its dimensions, so singular values below about 1e-8 of the largest may lose all relative accuracy, be clamped to zero or be dominated by roundoff, and their axes can be wrong. Variances, and the span of a group of components, are accurate where that group is well separated from the rest of the spectrum. An individual axis is well determined only when its variance is well separated from its neighbours'; nearly tied components, anywhere in the spectrum, have ill-determined axes while their span and variances stay accurate, as with any solver. Transformed coordinates are not at full precision either. `explained_variance_` is not a Gram eigenvalue: it is the centered variance of the scores on the fitted axes, recomputed after the fit. It need not be in descending order and it is affected through inaccurate axes; with a large nonzero mean the largest singular value is much larger than any centered variance. Center the data or use PCA when a large mean is the cause, standardize or rescale the features when their scales differ, and use an SVD of the data matrix when trailing components matter (`numpy.linalg.svd` or LAPACK). PPCA's closed form uses the same covariance or Gram route. A more accurate solver is planned as a choice. Component rows are orthonormal; singular values are descending, while explained variances describe the *centered population variance* of the uncentered scores (as in scikit-learn). Supports `transform` and `inverse_transform`. Cost is `O(n d² + d³)`, memory `O(n d + d²)`. Accepts dense matrices (not a randomized or sparse SVD solver).
- **Kernel PCA** centers an RBF, polynomial, or cosine Gram matrix. Positive modes yield nonlinear coordinates; requested zero modes are zero-filled. Out-of-sample `transform` uses the training kernel means. Python defaults `gamma=None` to `1/n_features`; Rust defaults to `gamma=1`. Cost `O(n² d + n³)`, memory `O(n² + n d)`.
- **Spectral embedding** uses the symmetrized directed kNN connectivity graph, `W = (A + Aᵀ)/2`, excluding self edges. It solves the normalized Laplacian and returns `D⁻¹ᐟ²u` for the smallest nontrivial modes, omitting the connected graph's trivial mode. `KnnGraph`, `affinity()`, and `normalized_laplacian()` are available for reuse. No out-of-sample transform is defined.
- **Isomap** uses a union kNN distance graph, exact all-pairs shortest paths, and classical MDS. Out-of-sample `transform` extends geodesics through nearest training neighbors and projects into the fitted MDS axes. Spectral embedding and Isomap both reject disconnected graphs: increase neighbors or analyze components separately. Both use dense `O(n²)` storage and bounded `O(n³)` work.
- **PaCMAP** uses exact locally scaled nearest neighbors, second-of-six mid-near sampling, and non-neighbor further pairs with the original three-phase rational losses and Adam (`[100, 100, 250]` default iterations; Python/WASM total `n_iter` scales in the `100:100:250` ratio, and Python's `num_iters` sets the three phases directly). Seeded Gaussian initialization and `f64` arithmetic are deterministic. The pair search fills a dense `n × n` distance matrix, sorts every row of it in full, and draws each row's mid-near and further pairs from all the others: `O(n² (d + log n + k))` time and `O(n²)` memory. Above 100 features (unless `apply_pca` is off) the rows are first reduced to 100 dimensions, through a truncated SVD (`O(n d² + d³)`) or, with more features than rows, through the `n × n` Gram matrix (`O(n² d + n³)`).

## t-SNE, UMAP and HDBSCAN

- **t-SNE** (`raso::projection::tsne`) implements exact t-distributed stochastic neighbor embedding with perplexity-matched Gaussian affinities (row-normalized before squaring for scale invariance across extreme unit scales), early exaggeration, adaptive gains, and momentum.
- **UMAP** (`raso::projection::umap`) uses exact brute-force k-NN search (suited to small and medium datasets, up to about 10k points): for each row it computes the distances to all others and sorts them all, `O(n² (d + log n))` time, keeping `O(n k)` neighbour indices and distances. Then come smooth k-NN fuzzy simplicial sets, curve-fitted $(a, b)$ parameters, umap-learn's legacy (0.5.x / 0.6.0 default) spectral initialisation of the fuzzy graph (eigenvectors of the normalized Laplacian, from a dense solver up to 100 points and a restarted block Krylov method on the sparse graph above that; multi-component layout for disconnected graphs; `UmapInit::Random` selectable), negative-sampling SGD layout optimization, and out-of-sample `transform` via weighted k-NN initialization + SGD refinement. `transform` searches the same way, sorting the distances from each of its `m` new rows to all `n` training rows: `O(m n (d + log n))` before the refinement.
- **HDBSCAN** (`raso::cluster::hdbscan`) implements core distances, mutual-reachability MST, condensed tree construction, EOM/Leaf cluster extraction, soft membership probabilities, and cluster persistence.

Reference provenance and numerical fixtures live in [this directory](.) (`tests-pca.md`, `tests-ppca.md`, `tests-mds.md`, `tests-svd-kernel.md`, `tests-manifold.md`, `tests-pacmap.md`).

Seeds and platforms: see [Reproducibility](../README.md#reproducibility).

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

## Roadmap

- Approximate k-NN (NN-Descent) for larger datasets in UMAP
- A more accurate PCA and TruncatedSVD solver, which decomposes the data matrix instead of the covariance matrix, as a choice (see the accuracy notes under PCA and Truncated SVD)
