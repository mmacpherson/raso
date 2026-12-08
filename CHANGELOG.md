# Changelog

All notable changes to raso (the crate, the Python package and the JavaScript package) are listed here. The format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html): before 1.0, a new minor version may break the API.

## [Unreleased]

## [0.4.1] - 2026-12-07

Results change for UMAP (duplicate points, `n_neighbors = 2`, very small distances) and for k-means and Gaussian mixtures (seeding); no API is removed or renamed. See [Migrating from 0.4.0 to 0.4.1](https://github.com/mmacpherson/raso/blob/v0.4.1/docs/migration-0.4.1.md).

### Added

- Browser playground: points can be colored by the built-in dataset's own truth, as named groups or, for the swiss roll, a gradient along the roll, with a legend. Changing the coloring between this, none and a finished clustering does not refit the projection (#49).

- Browser playground: a light and a dark theme. The page follows the system preference, a toggle in the header (system, light, dark; keyboard-operable, labelled) remembers an explicit choice, and the theme is set before the first paint so there is no flash. Every color, including the plot's background, points, category palette, gradient, noise grey and dimmed previous result, comes from CSS variables; text and marks are contrast-checked in both themes by a test (#58).

### Changed

- k-means++ seeding is greedy, as scikit-learn's: each centre after the first is the best of `2 + floor(ln k)` candidates drawn by squared distance, the one leaving the lowest potential. One start is far less likely to split a group: on the playground's five 10-D blobs, single starts missed the groups in 6 of 400 seeds, against 76 with 0.4.0's plain k-means++ (scikit-learn: 2). The seed's random stream is used differently, so for a given `random_state`, `KMeans` with k-means++ seeding (`n_clusters` of 2 or more) and `GaussianMixture` with its default k-means start give different results from 0.4.0; fixed starting centres, one cluster, or all three of a mixture's initial parameters do not. (#63) See [docs/migration-0.4.1.md](https://github.com/mmacpherson/raso/blob/v0.4.1/docs/migration-0.4.1.md).

- Documentation only; no output changes. How UMAP's `transform` places new rows, and how its weights and refinement differ from umap-learn's, with measured consequences, in [docs/methods.md](https://github.com/mmacpherson/raso/blob/v0.4.1/docs/methods.md#neighbour-counts-and-the-reference-libraries) and the Rust, Python and JavaScript documentation (#64).

- In WebAssembly, a progress callback no longer doubles the fit time of MDS, Isomap, spectral embedding and kernel PCA. The progress-observed build of the dense Jacobi eigensolver compiled to slower code than the silent build; both now share one rotation kernel. With a no-op `onProgress` these fits took 1.6 to 2.1 times as long as without one, in bun and node at 500 and 1,000 points; now 0.99 to 1.11 times. Every result and every progress event is unchanged, bit for bit. Natively the change costs a little on very small solves: -3% to +4% per solve from 3×3 to 50×50 matrices, silent or observed (+11 ns per silent 3×3 solve, +22 µs per silent 50×50 solve), mixing call and code-layout cost with run-to-run variation (#66).

- Documentation only; no output changes. UMAP's `n_neighbors` counts other points, while umap-learn counts the point as its own first neighbour, so umap-learn's value is raso's plus one for the same number of other points (its 15 is raso's 14). That converts the count; the graphs are not identical (the membership weights differ, more at small values, and duplicate points and ties can change more). The Rust, Python and JavaScript documentation now says so, and [docs/methods.md](https://github.com/mmacpherson/raso/blob/v0.4.1/docs/methods.md#neighbour-counts-and-the-reference-libraries) gives the correspondence for every method with a neighbour count (spectral embedding, Isomap, PaCMAP, t-SNE's perplexity, HDBSCAN and DBSCAN). A new reference test checks UMAP's graph against umap-learn 0.6.0's `fuzzy_simplicial_set` at the shifted value, pins the known exceptions, and checks that equal values give different edges (#59).

- Browser playground: it opens in single-method mode, and each built-in dataset opens with the method and coloring that show its structure, and a line saying what to look for: 10D Blobs with UMAP colored by the dataset's own groups; the swiss roll with PaCMAP; the two 2D datasets with PCA colored by HDBSCAN. "Compare two methods" adds a second plot (PCA, or UMAP for the 2D datasets). Opening a file starts again from PCA with one color (#50, #51).

- Browser playground: the controls sit in a column beside the plot, which stays in place and fills the rest of the page; each method's settings are collapsed under a one-line summary of their values. A change runs by itself once typing has paused when the data has at most a per-method number of rows (those fitted in about two seconds on the measured machine); past it the previous result stays, dimmed, with a Run button that gives the timing estimate. A value that cannot run, such as an empty field, is named and waits. Seeded methods have a button that draws again with a new seed (#52).

- Browser playground: on a phone the controls are a sheet over the plot. Closed, it shows the method, the data and the settings in one line, with Run or Cancel beside it when needed; open, it holds all the controls (#53).

- Browser playground: the swiss roll has 1,000 points instead of 240, enough for PaCMAP and UMAP to unroll it in about a second; Isomap, spectral embedding, kernel PCA and t-SNE take 8 to 37 s on it, so they show a Run button with the estimate (#54).

- Browser playground: a file you open gets guidance. The page lists the columns it uses and those it leaves out with the reason, how many rows are left out and why, columns that hold one value, and a warning that names a column whose spread dwarfs the others, with a button to standardize. Standardizing (z-score) is on by default for your own files. Choosing DBSCAN suggests a radius computed from the data, and a one-line reminder says that a gap or island in a plot is a hint, not proof of a group (#55).

- Browser playground: the run controls keep one size while a fit starts, reports progress, is cancelled or finishes: the Run button and Cancel take the same place, the status is one line, and the progress lines and bars come and go inside a slot of fixed size with numbers that do not change width, so nothing in the column or the plot moves (#56).

- Browser playground: the timing probes behind the estimates now run fits that report progress, as a real run does (in a test with Bun a plain Isomap fit on 1,000 points took 25 s and the same fit with progress reporting 51 s, so estimates from plain fits were too low); the dense methods' cost exponents were rechecked in Chromium. Running the probe first also makes the real fit faster in Chromium (Isomap on 1,000 points 101.9 s to 47.5 s, kernel PCA 141.9 s to 68.4 s, with identical results), because the browser optimizes the progress-reporting path before the fit: a browser warm-up effect, not a change to the library (#57). A run that passes its estimate says it is taking longer than estimated, with a bar that keeps moving.

### Fixed

- Browser playground: past a method's row count the page always asks before fitting, whatever the timing estimate says; before, a fit estimated at two seconds or less ran by itself, and an underestimate could start a long fit unasked. A timing probe cut short by another job (such as a file read) starts again when that job ends, instead of leaving the page waiting with no Run button (#62).

- Browser playground: if the timing probe has not answered after 15 seconds, the page stops waiting and shows the Run button without a time; an answer that comes later fills the time in (#65).

- UMAP returns `NumericalOverflow` (Python `ValueError`, JavaScript code `NumericalOverflow`) instead of a model with non-finite coordinates when the optimiser's steps overflow, for example with a finite but huge `learning_rate`, including after an observer stops the fit early. There is no new limit on `learning_rate`, and fits with finite coordinates are bitwise unchanged. (#67) See [docs/migration-0.4.1.md](https://github.com/mmacpherson/raso/blob/v0.4.1/docs/migration-0.4.1.md).

- UMAP's fuzzy graph follows umap-learn's bandwidth rules (`smooth_knn_dist`). rho is now the distance to the nearest neighbour at a *positive* distance; before, a point with an exact duplicate took rho = 0, which lowered its other memberships. The bandwidth floor is now 1e-3 times the row's mean neighbour distance, counting the point's own zero distance as umap-learn does (k distances over k + 1), instead of an absolute 1e-10, so the graph is approximately independent of the data's units (measured down to 1e-14): inputs scaled below about 1e-11 used to give nearly every membership 1. Neighbour distances that overflow `f64` between finite rows are now an error, `NumericalOverflow`, instead of a fit on infinite or NaN distances. Results change for rows with exact duplicates (iris, for example), for rows where either floor binds (`n_neighbors = 2` on 10 of 12 inputs measured, very small distances, tightly spaced neighbours), and so for `transform` into those fits; `transform`'s own algorithm is unchanged. In a 122-output comparison of release builds, UMAP at `n_neighbors` 5 to 30 was bitwise unchanged on every fixture input without duplicates at ordinary scale, and every other estimator was. (#61) See [docs/migration-0.4.1.md](https://github.com/mmacpherson/raso/blob/v0.4.1/docs/migration-0.4.1.md).

- Browser playground: the built-in datasets carry their truth (groups, or a position along the roll) with names, and Two Moons' truth now matches its rows; before, it alternated while the rows were two blocks. Nothing displayed it yet (#48).

## [0.4.0] - 2026-12-06

See [Migrating from 0.3 to 0.4](https://github.com/mmacpherson/raso/blob/v0.4.0/docs/migration-0.4.md).

### Added

- Rust: progress reporting and early stop. Every estimator has `fit_with(x, observer)`, with `fit_predict_with` or
  `fit_transform_with` where the plain form exists, and `raso` exports `Progress`, `Phase`, `Total` and `Restart`. Once
  a main-loop unit has completed, a stop returns the model reached so far, flagged by `stopped_early()`, from t-SNE,
  UMAP, PaCMAP, k-means, Gaussian mixtures and EM-solved PPCA, if finalizing it succeeds (finalization can still return
  the estimator's ordinary numerical error); before that, and from the other estimators, a stop returns the new
  `Interrupted` error. A stopped EM fit reports `PpcaStop::Stopped` if EM would have continued. `fit` takes the same
  path as before, and an observer that always continues gives bit-identical results. UMAP's `transform` cannot be
  stopped (#33). See [Progress and early stop](https://github.com/mmacpherson/raso/blob/v0.4.0/docs/methods.md#progress-and-early-stop).
- Python: progress reporting and early stop. Every `fit`, `fit_transform` and `fit_predict` takes `callback=`, called
  with a `raso.Progress`; it returns `None` to continue or exactly `"stop"` to stop, anything else raises `TypeError`,
  and an `async` callback is rejected before the fit starts. A stop before a usable model raises `raso.Interrupted` (a
  `RuntimeError`); after one, `TSNE`, `UMAP`, `PaCMAP`, `KMeans`, `GaussianMixture` and `PPCA` return it with
  `stopped_early_` true, if finalizing it succeeds. `TSNE` and `PaCMAP` gain `n_iter_`, and `UMAP` gains
  `n_epochs_run_`. UMAP's `transform` cannot be stopped (#35). See [Progress and early
  stop](https://github.com/mmacpherson/raso/blob/v0.4.0/docs/methods.md#progress-and-early-stop).
- JavaScript and TypeScript: progress reporting and early stop. Every `fit`, `fitTransform` and `fitPredict`, the
  distance and affinity forms included, takes `{ onProgress }` as a third argument. The callback receives a frozen
  `Progress` with all seven keys (`null` for absence) and returns nothing to continue or exactly `"stop"` to stop;
  anything else, a thenable included, fails with `InvalidOption`. A stop returns the partial model with `stoppedEarly`
  true from t-SNE, UMAP, PaCMAP, k-means, Gaussian mixtures and PPCA, if finalizing it succeeds; before a usable model,
  and from the other estimators, it throws a `RasoError` with code `Interrupted`. Without `onProgress` the plain fit
  runs, with no checkpoints. An exception thrown by the callback is rethrown unchanged and does not poison the module; a
  real WebAssembly trap poisons it and wins, one during cleanup included. A call from inside the callback that enters
  the module throws `Reentrant`. t-SNE and PaCMAP models gain `nIter`, UMAP models `nEpochsRun`, and PPCA's `stopReason`
  can be `"stopped"` (#37). See [Progress and early stop](https://github.com/mmacpherson/raso/blob/v0.4.0/docs/methods.md#progress-and-early-stop).
- Browser playground: progress of the real run, by phase. A time shown for it is an estimate scoped to the current phase
  or run, never a bound (#37).
- The JavaScript and TypeScript package `@mmacpherson/raso`, compiled to WebAssembly, covering every parameter, fitted
  result and out-of-sample method (#30). It is published to npm by the release workflow, from the tarball that CI
  built and tested, with provenance, and the release's other publishers are idempotent (#44). Its API suites also run
  under Node against the packed package, and the browser demo is built from that tarball (#45).
- Python: the wheels and the sdist carry, as PEP 639 licence files (in a wheel, under `.dist-info/licenses/licenses/`),
  `LICENSE` and `THIRD_PARTY_NOTICES`; the second holds the licence texts of the Rust crates compiled into the
  extension module. The metadata's licence is the SPDX expression `MIT AND BSD-2-Clause`, raso's MIT and the Rust
  `numpy` crate's BSD-2-Clause; the other crates are used under their MIT option. Building from the sdist needs maturin
  1.12 or later (#41).
- `GaussianMixture::fit_predict` and `Hdbscan::fit_predict` (#27).
- Initial parameters for k-means and Gaussian mixtures, `Tsne::initial_embedding`, `Tsne::early_exaggeration_iter`,
  `UmapInit`, `PpcaSolver` and `PpcaStop`, `PpcaModel::observation_mean`, and PaCMAP's `apply_pca` and `init` (#19).
- Python: the scikit-learn estimator protocol on all fifteen classes; new parameters `UMAP(init=)`, `PPCA(solver=)`,
  `PaCMAP(num_iters=)` and `SpectralEmbedding(affinity=)`; new fitted attributes on PPCA, spectral embedding, Isomap
  and PaCMAP (#28). Type annotations and a stub for the compiled module (#20).
- Browser playground: local CSV and Parquet upload, single and comparison views (#12), and estimated fitting time (#21).
- Reference tests against scikit-learn, SciPy, fastcluster, hdbscan, openTSNE, pacmap, umap-learn, R and Julia (#15,
  #19).

### Changed

- **Breaking:** Python: input that is not real numbers raises `ValueError` instead of being converted (#34):
  - refused: complex data, NumPy masked arrays (with or without masked values), datetimes, timedeltas and date objects,
    strings and bytes (numeric strings and byte buffers too), structured dtypes, SciPy sparse matrices, non-numeric
    dataframe columns, every mapping, and objects that only define `__float__`;
  - accepted: boolean, integer and float arrays; object arrays and nested sequences of real numbers, including
    `Fraction` and `decimal.Decimal`, which round to float64; `None` and `pd.NA` become NaN and are then rejected as
    non-finite;
  - trust boundary: raso inspects what it can see before and after NumPy's conversion, but an object that converts its
    own contents before handing them over is taken at its word;
  - nested sequences are scanned to at most 64 levels; deeper or self-referential input is a `ValueError`;
  - known limitation: on CPython 3.11, a `pickle.PickleBuffer` over a `memoryview` that is freed as part of a reference
    cycle crashes the interpreter; this happens without raso.

  The [Python README](https://github.com/mmacpherson/raso/blob/v0.4.0/bindings/python/README.md) states what is accepted and records the limitation.
- Python: a fit publishes its fitted attributes as its last step, after computing `fit_transform`'s or `fit_predict`'s
  result. For an ordinary estimator a failure before then leaves the previous fit; publication is a commit point, so a
  signal raised after it can leave the new fit installed while the exception propagates. Attributes stored in the
  instance dict are all old or all new wherever Python code can run in the fitting thread. Refitting an estimator from
  inside its own fit raises `RuntimeError` (#35). The [Python README](https://github.com/mmacpherson/raso/blob/v0.4.0/bindings/python/README.md) covers subclass hooks
  and other threads.
- Python: Ctrl-C stops a fit on the main thread at a checkpoint. Without a callback, signal checks at checkpoints are
  throttled to one per 100 ms; with a callback, signals are checked before and after every callback. Neither bounds how
  soon a fit stops (#35).
- **Breaking:** every estimator is split into parameters and a fitted model; `fit(&self)` returns the model (#26).
- **Breaking:** array results of fitted models are `ndarray` arrays, including HDBSCAN's results, PPCA's likelihood
  history and PaCMAP's pairs; `HdbscanResult` is `HdbscanModel` (#26, #27).
- **Breaking:** error variants are aligned across estimators, and all error enums are `#[non_exhaustive]` (#14, #19).
- **Breaking:** one `raso::DistanceMetric` replaces four, and its `distance` returns a `Result` (#14).
- **Breaking:** PPCA is fitted in closed form by default, and `inverse_transform` is the optimal reconstruction (#19).
- Results change for: t-SNE (early exaggeration length, bandwidth tolerance), UMAP (spectral initialisation), PaCMAP
  (PCA start and reduction), agglomerative ties, cosine distance with zero vectors, and, at round-off level, PCA,
  truncated SVD and kernel PCA (#14, #19).
- Results change for Gaussian mixtures in Rust, Python and JavaScript: the EM loop follows scikit-learn 1.9.1's order.
  Each iteration takes the E step of the current parameters, then the M step, then tests the change in that likelihood
  against `tol`, so a converged fit returns the parameters one M step past the first change below `tol`. With the same
  seed, the parameters, `n_iter` and `converged` can differ from 0.3.0: one component with `tol=1e100` and
  `max_iter=5` reports `n_iter` 2, where 0.3.0 reported 1 (#19).
- Results change for HDBSCAN in Rust, Python and JavaScript: an exact tie between a cluster's stability and the summed
  stability of its children selects the parent (as HDBSCAN* and hdbscan 0.8.44 do), where 0.3.0 selected the children.
  Labels can differ on such data (#19).
- UMAP rejects `min_dist` above `spread` and negative learning rates; HDBSCAN rejects an explicit `min_samples` of the
  sample count or more (#19).
- Agglomerative clustering is faster and uses less memory (#19).
- Python: `GaussianMixture(random_state=None)` seeds with 0, formerly 42; parameters are validated when fitting; fitted
  attributes do not exist before `fit` (#28).
- The published crate contains the library only: the reference tests and their fixtures (`tests/`), the programs that
  write them, and the repository's tool settings are left out. `cargo test` works in a clone of the repository, not in
  the unpacked crate.
- PCA and TruncatedSVD (Rust, Python, JavaScript) are documented as covariance (Gram) solvers whose accuracy is
  limited on ill-conditioned data: small covariance eigenvalues or squared singular values may lose all
  relative accuracy or be reported as zero. The notes give the cause, what TruncatedSVD's `explained_variance_`
  is, and what to do instead. The docstrings no longer call the solvers "exact". Results are unchanged. See
  [the PCA section of docs/methods.md](https://github.com/mmacpherson/raso/blob/v0.4.0/docs/methods.md#pca-probabilistic-pca-and-classical-mds) (#42).

### Removed

- **Breaking:** every Cargo feature except `parallel` (#24).
- **Breaking:** the `NotFitted` error variants (#26), and internal modules and functions that were public (#22, #26).

### Fixed

- HDBSCAN with `allow_single_cluster` labelled every point when the root was the only cluster (#14).
- HDBSCAN reported non-finite input as `DegenerateDistances` (#19).
- Python: `HDBSCAN` silently dropped the imaginary part of complex input (#28).
- Python: the ten projections kept only the real part of complex input, masked arrays lost their mask on all fifteen
  estimators, and `datetime64` and `timedelta64` values, numeric strings and byte strings were cast to numbers (#34).

### Security

- The Python binding moves to pyo3 0.30, which fixes RUSTSEC-2026-0176 and RUSTSEC-2026-0177 (#28).

## [0.3.0] - 2026-12-02

### Added

- Clustering: k-means, DBSCAN, agglomerative clustering and Gaussian mixtures, in Rust, Python and the browser demo
  (#10).

### Changed

- **Breaking:** the separate crates are merged into one `raso` crate with the modules `raso::projection` and
  `raso::cluster`, and a Cargo feature per algorithm (#11).

## [0.2.0] - 2026-12-02

### Added

- First tagged release: PCA, probabilistic PCA, truncated SVD, kernel PCA, classical MDS, spectral embedding, Isomap,
  PaCMAP, t-SNE, UMAP and HDBSCAN as Rust crates (#1 to #9).
- Python bindings as an `abi3` wheel, and a browser demo on WebAssembly.

[Unreleased]: https://github.com/mmacpherson/raso/compare/v0.4.1...HEAD
[0.4.1]: https://github.com/mmacpherson/raso/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/mmacpherson/raso/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/mmacpherson/raso/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/mmacpherson/raso/releases/tag/v0.2.0
