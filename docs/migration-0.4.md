# Migrating from raso 0.3 to 0.4

This guide covers the changes from 0.3 to 0.4. Changes that affect results are listed even where no code
needs to change. The full list of changes is in the [changelog](../CHANGELOG.md).

- [Rust](#rust): [Cargo features](#cargo-features), [parameters and fitted models](#rust-parameters-and-fitted-models),
  [array results](#array-results), [errors](#errors), [distance metrics](#distance-metrics),
  [removed items](#removed-items)
- [Changed results](#changed-results) (Rust, Python and JavaScript)
- [Python](#python)
- [JavaScript and TypeScript](#javascript-and-typescript)

## Rust

### Cargo features

In 0.3.0 each algorithm has its own feature (`pca`, `umap`, `kmeans` and so on, grouped as `projection` and `cluster`, all on by default). 0.4 removes them: drop them from `features = [...]` when upgrading.

`parallel` (Rayon, on by default) is the only feature left. In 0.3.0, `default-features = false` also disables every
algorithm, so name the ones you use:

```toml
[dependencies]
raso = { version = "0.3", default-features = false, features = ["projection", "cluster"] }
```

In 0.4 the single-threaded form is:

```toml
[dependencies]
raso = { version = "0.4", default-features = false }
```

### Rust parameters and fitted models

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
| `ppca.log_likelihood_history()`, which returned `Option<&[f64]>` | `m.log_likelihood_history()` returns `&Array1<f64>` |
| `pacmap.pairs().unwrap().neighbors` (a public `Vec<[usize; 2]>` field; also `mid_near`, `further`) | `m.pairs().neighbors()`: a getter returning an `(m, 2)` `Array2<usize>` of `[i, j]` rows, as in the Python binding |
| `match e { PcaError::NotFitted => .. }` | removed from every error enum |
| `umap.n_neighbors(..)` after `fit` changed what `transform` used | `UmapModel::transform` uses the settings of its fit |
| `raso::projection::umap::{graph, layout, nn, distance}`, `raso::projection::tsne::{affinity, distance}`, `raso::cluster::hdbscan::distance`, `pacmap::{phase_weights, pair_objective_gradient, PairKind}`, `tsne::joint_probabilities` | no longer public; the `DistanceMetric` enums stay public |

Models with an embedding or labels also have a consuming `into_embedding()` or `into_labels()`, so the result can be taken without a copy.

### Array results

Every array result of a fitted model is an `ndarray` array:

- all five clusterers' `fit_predict` returns `Array1<i32>`;
- the k-means, DBSCAN, agglomerative and HDBSCAN models store the training labels: `labels()` is `&Array1<i32>`, and
  `into_labels()` returns `Array1<i32>`. `GaussianMixtureModel` stores none: use `fit_predict`, or `predict` on the
  rows;
- HDBSCAN's `probabilities()` and `cluster_persistence()` are `&Array1<f64>`;
- `PpcaModel::log_likelihood_history()` is `&Array1<f64>`;
- `PairSet` has getters `neighbors()`, `mid_near()` and `further()`, each an `(m, 2)` `Array2<usize>`;
- `Hdbscan::fit_predict` and `GaussianMixture::fit_predict` join those of the other three clusterers.

### Errors

All error enums are now `#[non_exhaustive]`, `Clone` and `PartialEq`: an exhaustive `match` needs a wildcard arm.

| 0.3 | 0.4 |
| --- | --- |
| `NotFit`, `NotFitted` | removed: only a fitted model has the methods that returned them |
| `DimensionMismatch { expected, got }` (PCA, PPCA, truncated SVD, kernel PCA, UMAP) | `FeatureMismatch { expected, got }` |
| `ClusterError::FeatureMismatch`, `ManifoldError::FeatureMismatch` (no fields) | `FeatureMismatch { expected, got }` |
| `PpcaError::InvalidComponents`, `ManifoldError::InvalidComponents` (no fields) | carry the rejected value |
| `MdsError::NumericalRange`, `ManifoldError::NumericalRange` | `NumericalOverflow` |
| `PpcaError::NumericalFailure` | `NumericalOverflow`, `NotPositiveDefinite` or `NoConvergence` |
| `HdbscanError::DegenerateDistances` (returned for non-finite input) | `HdbscanError::NonFiniteInput` |

New variants report inputs that 0.4 rejects or failures it now names, among them `UmapError::MinDistAboveSpread`,
`UmapError::InvalidLearningRate`, `HdbscanError::MinSamplesTooLarge`, `TsneError::InvalidInitialEmbedding`,
`TsneError::NonFiniteInitialEmbedding`, `PacmapError::NoConvergence` and `ClusterError::NumericalOverflow`.
All eleven estimator error enums also gain `Interrupted`, which a `_with` fit returns when it is stopped before it has
a usable model (see [Progress and early stop](methods.md#progress-and-early-stop)).

### Distance metrics

The four `DistanceMetric` enums are one `raso::DistanceMetric`, still re-exported under `cluster`, `cluster::hdbscan`,
`projection::umap` and `projection::tsne`. It is `#[non_exhaustive]`. `distance` now takes `self` and returns
`Result<f64, DistanceError>`.

### Removed items

These were public in 0.3.0 and are internal now:

- the modules `projection::umap::{distance, graph, layout, nn}` (with `FuzzyGraph`, `NnIndex`, `fuzzy_simplicial_set`,
  `knn_search`, `find_ab_params` and `optimize_layout`), `projection::tsne::{affinity, distance}` and
  `cluster::hdbscan::distance`;
- `projection::tsne::joint_probabilities`;
- `projection::pacmap::{PairKind, pair_objective_gradient, phase_weights}`.

The `DistanceMetric` paths one level up remain. `HdbscanResult` is now `HdbscanModel`.

## Changed results

The same call can give different numbers, or an error, in 0.4.

| Method | 0.3.0 | 0.4 |
| --- | --- | --- |
| PPCA | fitted by EM | closed-form maximum likelihood by default; EM with `PpcaSolver::Em` (Python `solver="em"`). `max_iter`, `tol` and the seed affect EM only |
| PPCA `inverse_transform` | the generative mapping `W z + mean` | the optimal reconstruction (Tipping & Bishop section 3.4). The old mapping is `observation_mean` |
| t-SNE early exaggeration | `min(n_iter / 4, 250)` iterations | `early_exaggeration_iter` iterations (default 250), at most `n_iter`. With `n_iter` below 1000, set it to keep the old proportion |
| t-SNE affinities | the bandwidth search stopped at `1e-5` | it converges to `1e-8` |
| UMAP start | uniform random | umap-learn's spectral initialisation by default; `UmapInit::Random` (Python `init="random"`) selects a random start |
| UMAP parameters | | `min_dist` above `spread` and a negative or non-finite `learning_rate` are rejected |
| PaCMAP | random start, no reduction | PCA start, and reduction to 100 dimensions above 100 features, as pacmap 0.9.1 does; `apply_pca(false)` and `init(PacmapInit::Random)` turn them off. Pair counts for small `n` follow the reference |
| HDBSCAN with `allow_single_cluster` | when the root was the only cluster, every point got its label | only points that persist are labelled; the rest are noise, as in hdbscan 0.8.44 |
| Gaussian mixtures | the likelihood after each M step was compared with the one before it, and the fit stopped at that M step | scikit-learn 1.9.1's order: the E step's likelihood is compared, and the M step that follows is kept, so a converged fit returns the parameters one M step later. Parameters, `n_iter` and `converged` can differ with the same seed (one component, `tol=1e100`, `max_iter=5`: `n_iter` 2, where 0.3.0 gave 1). Applies to Rust, Python and JavaScript |
| HDBSCAN exact stability tie | the children were selected | the parent is selected, as in HDBSCAN* and hdbscan 0.8.44. Labels can differ on data with such a tie. Applies to Rust, Python and JavaScript |
| HDBSCAN `min_samples` | an explicit value of `n` or more was reduced to `n - 1` | rejected |
| Cosine distance (UMAP, t-SNE, HDBSCAN) | a zero vector was at distance 0 from any other | distance 1 from any nonzero vector; two zero vectors stay at 0 |
| PCA, truncated SVD, kernel PCA | | one shared eigensolver: differences at round-off level, and the basis may rotate within a degenerate eigenspace |
| Agglomerative | | rewritten (minimum spanning tree for single linkage, nearest-neighbour chain otherwise) to match SciPy on ties; faster and uses less memory |
| Spectral embedding from an affinity | exact symmetry required | asymmetry at rounding level is accepted and symmetrised |

New settings: k-means and Gaussian mixtures accept initial parameters; `Tsne` accepts an initial embedding; UMAP has
`init`, PPCA has `solver`.

## Python

- **`GaussianMixture` seeds with 0 by default** (`random_state=None` meant seed 42 in 0.3.0), matching the Rust default. Pass `random_state=42` to reproduce a 0.3.0 fit. `KMeans` still uses 42.
- `PCA`, `PPCA`, `MDS`, `TSNE`, `UMAP` and `HDBSCAN` now follow the same estimator protocol as the other nine classes: `get_params`, `set_params`, `sklearn.base.clone` and `__sklearn_tags__`. `HDBSCAN` is a clusterer for scikit-learn, and precomputed `MDS` and `SpectralEmbedding` are tagged pairwise. On those six classes this changes four behaviours, as in scikit-learn:
  1. Fitted attributes such as `components_` or `init_used_` do not exist before `fit`; in 0.3.0 they were `None`.
  2. Parameters are validated when fitting, not in the constructor. For example, `UMAP(metric="bad")` raises at `fit`, and `PCA(n_components=-1)` raises its `OverflowError` at `fit`.
  3. Setting a parameter attribute after construction (`pca.n_components = 3`, or `set_params`) takes effect at the next `fit`. In 0.3.0, `PCA`, `PPCA` and `UMAP` built their native model in the constructor and ignored such changes.
  4. A method that needs a fitted model (`transform`, `inverse_transform`, `observation_mean`), called before `fit`, raises `NotFittedError("Estimator is not fitted")` instead of `ValueError("model has not been fitted")`. With scikit-learn installed this is `sklearn.exceptions.NotFittedError`, which subclasses both `ValueError` and `AttributeError`, so `except ValueError` still catches it. Without scikit-learn it is a plain `ValueError`. Code that matched the old message text needs updating.
- Input that is not real numbers is now refused: see [Input that is refused](#input-that-is-refused).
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
  - `UMAP`: `n_epochs_run_` (the epochs actually completed, out of the automatic budget when `n_epochs=None`; possibly fewer after a stop, 0 when the graph has no edges);
  - `stopped_early_` on `TSNE`, `UMAP`, `PaCMAP`, `KMeans`, `GaussianMixture` and `PPCA` (whose `stop_reason_` is then `"stopped"` if EM would have continued).

Further changes for Python:

- The [changed results](#changed-results) above apply.
- `TSNE` gains `early_exaggeration_iter` and `init`; `PaCMAP` gains `apply_pca` and `init`; `KMeans` gains `init`;
  `GaussianMixture` gains `weights_init`, `means_init` and `precisions_init`.
- The package ships type annotations and a stub for the compiled module.

### Input that is refused

All fifteen estimators now raise `ValueError` for input that is not real numbers. Several such inputs fitted in 0.3.0,
on data that had been changed on the way in:

| Input | 0.3.0 | 0.4 |
| --- | --- | --- |
| complex data | the ten projections and `HDBSCAN` kept only the real part, with NumPy's `ComplexWarning` | `ValueError("Complex data is not supported")` from all fifteen |
| NumPy masked arrays | the mask was lost | refused, with or without masked values |
| `datetime64` and `timedelta64` arrays | cast to numbers | refused |
| Python date objects | `TypeError` | `ValueError` |
| strings and bytes, numeric strings included | numeric ones were cast to numbers | refused |
| objects that only define `__float__` | converted | refused |

Also refused are structured dtypes, SciPy sparse matrices, non-numeric dataframe columns, every mapping, object arrays whose elements are arrays, and ragged nested sequences. A list of numeric NumPy arrays that form a rectangle is accepted.

- If you relied on a conversion, make it yourself before calling raso, for example `X.real`, `X.filled(value)` or
  `X.astype(float)`, once you have decided that it is what you mean.
- Still accepted: boolean, integer and float arrays, and object arrays and nested sequences of real numbers, including
  `Fraction` and `decimal.Decimal`. `None` and `pd.NA` become NaN and are then rejected as non-finite. Integers above
  2**53 round to the nearest float64.
- raso inspects what it can see before and after NumPy's conversion. An object that converts its own contents before
  handing them over is taken at its word.
- Nested sequences are scanned to at most 64 levels; deeper or self-referential input is a `ValueError`.

The [Python README](../bindings/python/README.md) has the full rules and, under "Known limitations", a CPython 3.11
crash involving `pickle.PickleBuffer` that happens with or without raso.

### Progress, early stop and failed fits

- `fit`, `fit_transform` and `fit_predict` take `callback=`. It receives a `raso.Progress` and returns `None` to
  continue or exactly `"stop"` to stop; anything else, `True` included, raises `TypeError`, and an `async` callback is
  rejected before the fit starts.
- A stop before a usable model raises `raso.Interrupted` (a `RuntimeError`); after one, the fit returns it with
  `stopped_early_` true, if finalizing it succeeds.
- A fit publishes its fitted attributes as its last step, after computing `fit_transform`'s or `fit_predict`'s result.
  For an ordinary estimator a failure before then leaves the previous fit. Publication is a commit point: a signal raised
  after it can leave the new fit installed while the exception propagates. Attributes stored in the instance dict are
  all old or all new wherever Python code can run in the fitting thread. Parameters are read once at the start of a fit.
- Ctrl-C stops a fit on the main thread at a checkpoint. Without a callback, signal checks at checkpoints are throttled
  to one per 100 ms; with a callback, signals are checked before and after every callback. Neither bounds how soon a fit
  stops. A fit in another thread is not cancelled by Ctrl-C; return `"stop"` from a callback instead.
- Refitting an estimator from inside its own fit raises `RuntimeError`.

See [Progress and early stop](methods.md#progress-and-early-stop), and the
[Python README](../bindings/python/README.md) for a subclass's slots, properties and `__setattr__`, and for reads from
other threads.

## JavaScript and TypeScript

raso 0.3.0 had no JavaScript package: its WebAssembly crate exported flat functions for the demo. 0.4 adds the package
`@mmacpherson/raso`. Code written against the 0.3.0 exports has to move to it:

- call and await `init()` once;
- each estimator has `fit(x, options)`, which returns a model with getters and out-of-sample methods, and a one-shot
  `fitTransform` or `fitPredict`;
- data is `{ data, rows, cols }`, a `Float32Array` form of it, or nested arrays; options are camelCase, unknown keys
  are rejected, and omitted ones keep the Rust defaults;
- errors the binding raises are `RasoError`s with a stable `code`;
- models hold WebAssembly memory: call `free()`.

See [the README](../README.md#javascript-and-typescript-webassembly) for an example.

### Progress and early stop in JavaScript

- Every `fit`, `fitTransform` and `fitPredict`, the distance and affinity forms included, takes `{ onProgress }` as a
  third argument. It is called synchronously with a frozen `Progress` that always has seven keys: `segment`, `phase`,
  `step`, `total`, `totalKind`, `restart` (`{ index, of }`) and `objective`, with `null` for absence.
- Return nothing to continue or exactly `"stop"` to stop. Anything else, a thenable included, fails with
  `InvalidOption`.
- A stop returns the partial model with `stoppedEarly` true from t-SNE, UMAP, PaCMAP, k-means, Gaussian mixtures and
  PPCA, if finalizing it succeeds. Before a usable model, and from the other estimators, it throws a `RasoError` with
  code `Interrupted`.
- t-SNE and PaCMAP models report `nIter`, UMAP models `nEpochsRun`, and PPCA's `stopReason` can be `"stopped"`.
- Without `onProgress` the plain fit runs, with no checkpoints.
- What `onProgress` throws is rethrown unchanged and does not poison the module. A real WebAssembly trap poisons it and
  wins over that, one during cleanup included.
- A call from inside `onProgress` that enters the WebAssembly module throws `Reentrant`. `isReady()`, `isPoisoned()`
  and a model's `disposed` stay usable, and `free()` marks the model disposed at once.

See [Progress and early stop](methods.md#progress-and-early-stop).
