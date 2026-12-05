# raso

Pure-Rust dimensionality reduction and density clustering for Python, shipped as
a single `cp311-abi3` wheel (Python 3.11+) without Numba, LLVM, or native
BLAS/LAPACK dependencies.

Available estimators: `PCA`, `PPCA`, `TruncatedSVD`, `KernelPCA`, `MDS`,
`SpectralEmbedding`, `Isomap`, `PaCMAP`, `UMAP`, `TSNE`, and `HDBSCAN`.

```python
import numpy as np
from raso import HDBSCAN, KernelPCA, PaCMAP, UMAP

X = np.random.default_rng(42).normal(size=(200, 32))
coords = UMAP(n_components=2, n_neighbors=15, metric="cosine", random_state=42).fit_transform(X)
labels = HDBSCAN(min_cluster_size=5).fit_predict(coords)
kpca = KernelPCA(n_components=2, kernel="rbf", gamma=0.1).fit_transform(X)
pacmap = PaCMAP(n_neighbors=10, random_state=42).fit_transform(X)
```

Inputs are dense array-like matrices. All fifteen estimators follow
scikit-learn's estimator protocol (`fit`, `get_params`, `set_params`,
`sklearn.base.clone`, `__sklearn_tags__`, fitted attributes that exist only
after fitting); projections add `fit_transform`, and `PCA`, `PPCA`,
`TruncatedSVD`, `KernelPCA`, `Isomap` and `UMAP` transform new samples.
Disconnected Isomap/spectral graphs raise an explicit error rather than
inventing links.

Every `fit`, `fit_transform` and `fit_predict` takes `callback=`, called with a
`raso.Progress` at each checkpoint. It returns `None` to continue or exactly
`"stop"` to stop; anything else raises `TypeError`. A stop before a usable model
raises `raso.Interrupted`; after one, the fit returns it with `stopped_early_`
true. A fit commits its attributes only if it succeeds, and Ctrl-C stops a fit
on the main thread at its next checkpoint.

Publication is a fit's last step. For an ordinary estimator, the fitted
attributes change in one step: at every point where Python code can run in the
fitting thread, including a signal handler and a finaliser (`__del__`) of a value
the fit replaces, they are all old or all new. An exception raised inside such a
finaliser is unraisable by Python's rules (reported through
`sys.unraisablehook`) and does not fail the fit.

A subclass's own hooks are honoured. A fitted name that the subclass declares as
a slot or property receives its value through the setter, and a subclass that
overrides `__setattr__` receives every fitted name through it. These run one at
a time, before the rest is published. If one raises, or a signal arrives, before
the rest is published, every name already attempted is restored through the same
setters and the fit raises: the estimator is all old. Restoration is best
effort: if a subclass's setter also fails while restoring (or a second signal
arrives during it), the other names are still restored where possible, and each
such failure is attached to the error as a note when the error accepts one; the
original error always propagates.

Another thread that reads fitted attributes one by one while a fit publishes can
see some old and some new: publication is one step, but a series of reads is
not. Taking `vars(est).copy()` was never mixed in our tests, on GIL builds and
free-threaded 3.14 alike; that is an observation, not a guarantee, and it does
not cover a subclass's slots.

Ctrl-C during `import raso` makes the import raise `KeyboardInterrupt`, and
importing again usually works. If the interrupt left a dependency (NumPy, or
part of raso) half imported, importing again fails with a "partially
initialized module" error, and the remedy is a new interpreter, as for any
package. (The import initialises the NumPy C API, so no fit does.)

See the [repository README](https://github.com/mmacpherson/raso#readme) for
method semantics, complexity, feature flags, and the interactive WebAssembly demo.

## Clustering

`KMeans`, `DBSCAN`, `AgglomerativeClustering`, and `GaussianMixture` implement
`fit`, `fit_predict`, `get_params`, `set_params`, and `n_features_in_`.
KMeans additionally supports `predict`, `transform`, `fit_transform`, and `score`;
GaussianMixture supports `predict`, `predict_proba`, `score_samples`, `score`,
`aic`, and `bic`. DBSCAN/hierarchical clustering have no unseen-sample prediction.
Fits accept finite dense real matrices. Sparse and complex matrices are unsupported.
`random_state=None` uses seed 42 for KMeans and 0 for GaussianMixture (0 since
0.4; it was 42 in 0.3.0). Explicit seeds are unsigned 64-bit integers.
The GMM `covariances_` shapes match sklearn's full/diag/spherical/tied layouts.
`converged_` is false when the iteration budget is exhausted; inspect it before
using a limited-iteration fit. The API supports the listed parameters, rather
than every sklearn solver/initialization option.

Pickling: every unfitted estimator pickles, and so do MDS, TSNE,
SpectralEmbedding, PaCMAP, HDBSCAN, DBSCAN and AgglomerativeClustering, fitted
or not. Fitted PCA, PPCA, TruncatedSVD, KernelPCA, Isomap, UMAP, KMeans and
GaussianMixture hold a native model and do not pickle, so joblib persistence and
returning these fitted estimators from worker processes do not work for them;
keep the parameters and refit, or save the result arrays. Persistence for fitted
models is planned.
