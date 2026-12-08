# Methods and implementation notes

What each method in raso computes, with its options and limits. The [README](../README.md#methods) has the summary table
of cost and memory.

- [Modules](#modules)
- [The Python estimator protocol](#the-python-estimator-protocol)
- [Progress and early stop](#progress-and-early-stop)
- [PCA, probabilistic PCA and classical MDS](#pca-probabilistic-pca-and-classical-mds)
- [Truncated SVD, Kernel PCA, spectral embedding, Isomap and PaCMAP](#truncated-svd-kernel-pca-spectral-embedding-isomap-and-pacmap)
- [t-SNE, UMAP and HDBSCAN](#t-sne-umap-and-hdbscan)
- [Neighbour counts and the reference libraries](#neighbour-counts-and-the-reference-libraries)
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

- **PCA** centers features without standardizing them. Component rows are orthonormal; explained variances use the sample divisor `n - 1`. A scale-normalized cyclic Jacobi solver diagonalizes the feature covariance matrix. Memory is `O(n*d + d²)` and time is `O(n*d² + d³)` for bounded sweeps. Wide data may favor PPCA instead. **Accuracy:** the solver forms the covariance matrix and diagonalizes it, which squares the condition number of the data. This can introduce eigenvalue errors on the scale of machine precision (2.2e-16) times the largest eigenvalue, with constants that depend on the data and its dimensions. Components whose variance is near or below that scale (about 1e-16 of the largest) may lose all relative accuracy, be reported as zero or be dominated by roundoff, and their axes can be wrong. The potential relative error grows as a component's variance shrinks relative to the largest. Features of very different scales and nearly collinear columns are the usual cause. Standardize or rescale the features when their scales differ, and use an SVD of the centered data when trailing components matter (scikit-learn's `svd_solver="full"`, `numpy.linalg.svd` or LAPACK). scikit-learn's default (`svd_solver="auto"`) uses the same kind of covariance solver for dense input with at most 1000 features and at least ten times as many rows; its "full" solver is usually more accurate on small singular values, though not always (raso's centering is more accurate under a large common offset). PPCA's closed form takes the same covariance or Gram approach. A more accurate solver is planned as a choice.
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

- **Truncated SVD (LSA)** leaves the mean intact and diagonalizes a dense feature Gram matrix. **Accuracy:** the solver forms the Gram matrix `XᵀX` of the uncentered data and diagonalizes it. Its eigenvalues are the squared singular values, so this squares the condition number of the data, and can introduce eigenvalue errors on the scale of machine precision (2.2e-16) times the largest eigenvalue, with constants that depend on the data and its dimensions. Singular values near or below about 1e-8 of the largest may lose all relative accuracy, be reported as zero or be dominated by roundoff, and their axes can be wrong. A large mean can dominate the uncentered Gram spectrum without contributing to centered score variance. `explained_variance_` is the centered variance of the scores on the fitted axes, recomputed after the fit. It is not a Gram eigenvalue, need not be in descending order, and can be affected by errors in the fitted axes. Center the data or use PCA when a large mean is the cause, standardize or rescale the features when their scales differ, and use an SVD of the data matrix when trailing components matter (`numpy.linalg.svd` or LAPACK). PPCA's closed form takes the same covariance or Gram approach. A more accurate solver is planned as a choice. Component rows are orthonormal; singular values are descending, while explained variances describe the *centered population variance* of the uncentered scores (as in scikit-learn). Supports `transform` and `inverse_transform`. Cost is `O(n d² + d³)`, memory `O(n d + d²)`. Accepts dense matrices (not a randomized or sparse SVD solver).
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

## Neighbour counts and the reference libraries

Every raso neighbour count except DBSCAN's `min_samples` counts **other points**: the point itself is not one of its
own neighbours. Some reference libraries count it, so the same number can mean one neighbour fewer there. To port a
setting, convert the count as below. The table converts counts only: it does not promise the same neighbours where
distances tie or where a reference searches approximately, or the same result from what follows.

| Method and setting | Reference | Reference value for the same number of other points |
|---|---|---|
| UMAP `n_neighbors` | umap-learn | raso's plus one (umap-learn's 15 is raso's 14); see below |
| `SpectralEmbedding` `n_neighbors` | scikit-learn `SpectralEmbedding` | raso's plus one |
| `Isomap` `n_neighbors` | scikit-learn `Isomap` | the same |
| PaCMAP `n_neighbors` | pacmap | the same: pacmap also leaves the point out of its neighbour pairs |
| t-SNE `perplexity` | scikit-learn `TSNE`, openTSNE | the same: not a neighbour count. raso's exact affinities use all other points, as scikit-learn's exact method does |
| HDBSCAN `min_samples` | hdbscan; scikit-learn `HDBSCAN` | the same as hdbscan; raso's plus one in scikit-learn |
| DBSCAN `min_samples` | scikit-learn `DBSCAN` | the same: both count the point itself |

**UMAP.** umap-learn counts each point as its own first neighbour, so its `n_neighbors` is raso's plus one for the
same number of other points. This converts the count; it does not make the graphs identical.

- **Measured agreement.** On six fixture cases with no exact ties or duplicate points (a 240-point swiss roll from
  the playground's generator at raso's 14, 4 and 2, blobs at 14, an S-curve at 9, and six 1D points where the
  bandwidth floor binds, at 4), raso's graph at k and umap-learn 0.6.0's at k + 1 have the same edges. The membership
  weights differ, because raso's bandwidth search aims for log2(k) and umap-learn's for log2(k + 1) over the same
  points. The largest difference is 0.022 on the roll at 14, 0.28 at 4 and 0.83 at 2, where raso's target
  log2(2) = 1 leaves the second neighbour's membership to the bandwidth floor. With umap-learn's target substituted,
  the weights agree within 1e-5 (largest 6.124e-6), the tolerance of both bandwidth searches together with
  umap-learn's float32 arithmetic.
- **Bandwidth rules.** As in umap-learn's `smooth_knn_dist`, rho is the distance to the nearest neighbour at a
  *positive* distance (0 if every neighbour is a duplicate), and the bandwidth is at least 1e-3 times the row's mean
  neighbour distance (the mean over all rows when rho is 0). The mean is umap-learn's too: its neighbour rows start
  with the point itself at distance 0, so a row's k distances are summed and divided by k + 1 (and the mean over all
  rows counts one zero per row). Where the floor binds this matters: on the fixture's floor-active points, dividing by
  k instead differs from umap-learn by 0.080 with its target substituted; dividing by k + 1, by 2.7e-8. The floor
  makes the graph approximately independent of the data's units: on the 240-point roll at raso's 14 and 2, scaled by
  1e-6 to 1e-14, the edges are the same and the weights within 2e-5 (the search starts at a bandwidth of 1, so at
  another scale it stops elsewhere within its tolerance). This is measured on that input, not shown in general; the
  search takes at most 64 steps from 1 in both libraries, so neither reaches bandwidths near 1e±100. Before 0.4.1 raso
  took the nearest distance, 0 for a point with a duplicate, as rho, and floored the bandwidth at an absolute 1e-10,
  below which nearly every membership went to 1 (inputs scaled below about 1e-11).
- **Overflow.** A neighbour distance between finite rows that is not finite in `f64` (Euclidean or cosine with
  coordinates beyond about 1e154; Manhattan with differences summing beyond about 1.8e308) is an error,
  `UmapError::NumericalOverflow` (Python `ValueError`, JavaScript code `NumericalOverflow`). umap-learn instead leaves
  non-finite distances out of rho and the mean. Finite distances always give a finite mean: when their sum
  overflows, each is divided before summing.
- **Known exceptions.** With near-duplicate clusters or exact duplicates, raso's own target can leave memberships at
  or below 1e-10, which raso drops and umap-learn keeps (six 1D points at raso's 3: 10 directed edges in umap-learn's
  graph only, and 4 with one exact duplicate; with umap-learn's target substituted, both agree within 1e-5). Ties in
  neighbour distance can also select different neighbours.
- **Tests.** Checked by the unit tests in `src/projection/umap/graph.rs` against `tests/fixtures/umap/fuzzy_graph.json`,
  including both exceptions, a k = 2 case, a floor-active case, a scale test and an overflow case.
- **Layouts.** One neighbour more or fewer matters mainly on small or sparse data near a connectivity threshold,
  where it can add or remove the edges that join separate parts of the data. On the 240-point roll at 250 and 500
  epochs, the measured global-order scores over 200 seeds showed no significant difference between raso at 14 and
  umap-learn at 15 (umap-learn 0.5.12, and 0.6.0 with `compatibility_layout=True`). At the same value, 15, raso kept
  the roll's order in fewer runs than umap-learn. No layout comparison was made at small neighbour counts such as 4.
- **`transform`.** The count does not shift: in both libraries each new row uses its `n_neighbors` nearest training
  rows, so a raso model fitted with 14 uses 14 where umap-learn's fitted with 15 uses 15. raso's `transform` follows
  umap-learn's approach (place each new row from its neighbours' embedded positions, then refine it against the fixed
  training embedding), but not its weights or its refinement. Compared with umap-learn 0.6.0 at its defaults
  (`local_connectivity=1`, `n_epochs=None`) and with `compatibility_layout=True` and Euclidean output, the
  configuration measured below:

  | | raso | umap-learn 0.6.0 |
  |---|---|---|
  | rho | the nearest training row's distance, so that row gets weight 1 | `max(0, local_connectivity - 1)`: none at the default 1 |
  | bandwidth target | log2(k) over all k neighbours | log2(k) over the k - 1 after the nearest |
  | bandwidth floor | an absolute 1e-10 | relative to the mean distance |
  | starting position | the weighted mean of the neighbours' embedded positions | the same, except that a row with a weight of exactly 1 starts at that training row's position, and a row with no neighbours left at NaN |
  | refinement | 100 epochs; each epoch uses every neighbour with weight of at least 1e-10, its gradient scaled by the weight, and `negative_sample_rate` negative samples per row (5 by default, the fit's setting); learning rate 1 falling linearly towards 0 | its layout optimiser: edges below the largest weight divided by the epoch count are pruned, the rest sampled in proportion to weight, negatives drawn per edge sample at the fit's `negative_sample_rate`; learning rate a quarter of the fit's; 100 epochs for at most 10,000 new rows and 30 above when `n_epochs` is unset, else a third of `n_epochs` (of its largest value when it is a list). Its modern optimiser (`compatibility_layout=False`) and non-Euclidean outputs take other branches, not compared here |

  The nearest row's normalised share of a row's weight is 1 over the sum of its weights. That is 1/log2(k) when the
  bandwidth search reaches its target, 0.256 at k = 15, but not otherwise: with ties, when the floor binds, or where
  several training rows coincide (fifteen coincident nearest rows all get weight 1, a share of 1/15 each). Measured
  over held-out rows on the four data sets below, the median share was 0.256 in raso against 0.090 to 0.144 in
  umap-learn, and the weights acted like 7 to 8 neighbours against 12 to 15 (effective neighbours, the inverse of
  the sum of squared shares). Measured with umap-learn 0.6.0 (`compatibility_layout=True`) at k = 15 over 20 seeds,
  on blobs (150 × 10), an S-curve (200), the playground's swiss roll at 1,000 points and the digits (1,797 × 64),
  each split 80/20:
  - **New rows:** the share of a held-out row's 10 nearest training rows (in input space) that are among the 10
    nearest to its transformed position. The median paired difference over the 20 seeds (raso minus umap-learn) was
    +0.020 on the digits, -0.0175 on the S-curve, -0.0065 on the roll and +0.013 on blobs (not significant on blobs:
    Wilcoxon p = 0.39). Single seeds differ by more: up to 0.077 on blobs, 0.058 on the S-curve, 0.022 on the roll
    and 0.033 on the digits.
  - **Rows the model was fitted on**, transformed again: raso places them closer to their fitted positions. The
    median over the 20 seeds of each run's median displacement, in median nearest-neighbour distances of the
    embedding, was 0.76 to 1.65 for raso against 1.31 to 3.60 for umap-learn. umap-learn returns its stored
    embedding when given exactly its training data, so the rows were displaced by 1e-9. A port of each library's
    weights into one refinement attributes most of the gap to the refinement; that port draws its negatives with
    NumPy, not ChaCha8, so it is not an exact isolation.

  These measures are local (10 neighbours), on small dense data at k = 15; they say nothing of where a new row lands
  relative to distant clusters, or of other settings.

## Clustering in original feature space

```python
from raso import KMeans, DBSCAN, AgglomerativeClustering, GaussianMixture
labels = KMeans(n_clusters=4, random_state=42).fit_predict(X)
mixture = GaussianMixture(n_components=4, covariance_type="diag", random_state=42).fit(X)
probabilities = mixture.predict_proba(X)
```

Rust exposes these methods under `raso::cluster`. These methods are serial and require no Rayon or
 native numerical libraries. K-means uses multiple greedy k-means++ restarts
 (scikit-learn's seeding: each centre after the first is the best of
 `2 + floor(ln k)` squared-distance draws, by the potential it leaves) and exposes
 Euclidean distances via `transform`. Each Gaussian-mixture restart starts from a
 one-start k-means, unless all three initial parameters (`weights_init`, `means_init`
 and `precisions_init`) are supplied. With full covariances and few points per component, a wrong
 partition can have a higher likelihood than the true groups (on the playground's
 five 10-D blobs, 48 points each: a lower bound of -13.684 against -13.864), so
 choosing the best of several restarts can pick it, as maximum likelihood does;
 better seeding makes the true groups likelier on each restart but does not change
 that choice. DBSCAN's radius includes boundary points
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
