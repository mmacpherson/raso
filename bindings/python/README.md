# raso

Pure-Rust dimensionality reduction and density clustering for Python, shipped as
one `cp311-abi3` wheel per platform (Python 3.11+) without Numba, LLVM, or native
BLAS/LAPACK dependencies.

Available estimators: `PCA`, `PPCA`, `TruncatedSVD`, `KernelPCA`, `MDS`,
`SpectralEmbedding`, `Isomap`, `PaCMAP`, `UMAP`, `TSNE`, `HDBSCAN`, `KMeans`,
`DBSCAN`, `AgglomerativeClustering`, and `GaussianMixture`.

```python
import numpy as np
from raso import HDBSCAN, KernelPCA, PaCMAP, UMAP

X = np.random.default_rng(42).normal(size=(200, 32))
coords = UMAP(n_components=2, n_neighbors=15, metric="cosine", random_state=42).fit_transform(X)
labels = HDBSCAN(min_cluster_size=5).fit_predict(coords)
kpca = KernelPCA(n_components=2, kernel="rbf", gamma=0.1).fit_transform(X)
pacmap = PaCMAP(n_neighbors=10, random_state=42).fit_transform(X)
```

Inputs are dense array-like matrices of booleans, integers or floats, converted
to float64 (integers above 2**53 round to the nearest float64). Object arrays
are accepted only if every element is a real number (`numbers.Real` or a NumPy
bool, integer or float) or missing (`None`, `pd.NA`, then rejected as
non-finite). `decimal.Decimal` values are accepted and round to float64.
Every mapping is refused: a `dict`, `UserDict` or other `Mapping`, even one
that also offers `__array__` or a buffer, and any other object NumPy would
read by key. A list or other sequence with a `keys` method is still read by
its values. Buffers and `memoryview`s are accepted in numeric formats only;
bytes, `bytearray`s and views of them are refused, not read as byte codes.
Everything else raises `ValueError` rather than being converted with a loss:
complex numbers, masked arrays (anywhere, masked values or not), datetimes and
timedeltas, strings, object arrays whose elements are arrays, ragged nested
sequences, SciPy sparse matrices, and polars or
pyarrow tables with a date or string column (tables whose columns are all
numeric convert). pandas sparse columns are densified by pandas itself and
accepted, like any numeric column.

raso inspects everything it can see before and after NumPy's conversion,
including inside lists and other sequences and the owners of buffers. An
object that converts its own contents (through `__array__`, the array
interface or a buffer it exports) is taken at its word: raso checks what it
hands over, but cannot see what it did before. All fifteen estimators follow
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
true, if finalizing it succeeds. Ctrl-C stops a fit on the main thread at a
checkpoint. Without a callback, signal checks at checkpoints are throttled to
one per 100 ms; with a callback, signals are checked before and after every
callback. Neither bounds how soon a fit stops.

Publication is a fit's last step, after `fit_transform` and `fit_predict` have
computed their output, and it is the commit point. For an ordinary estimator, a
failure before it leaves the previous fit, while a signal raised after it can
leave the new fit installed as the exception propagates. The fitted attributes
change in one step: at every point where Python code can run in the fitting
thread, including a signal handler and a finaliser (`__del__`) of a value the
fit replaces, they are all old or all new. An exception raised inside such a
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
the cost of each method and the interactive WebAssembly demo,
[methods and implementation notes](https://github.com/mmacpherson/raso/blob/v0.4.1/docs/methods.md)
for what each method computes, the
[migration guide](https://github.com/mmacpherson/raso/blob/v0.4.1/docs/migration-0.4.md)
if you used 0.3, and the
[0.4.1 notes](https://github.com/mmacpherson/raso/blob/v0.4.1/docs/migration-0.4.1.md)
for the results that change from 0.4.0.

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

## Known limitations

- On CPython 3.11, a `pickle.PickleBuffer` that wraps a `memoryview` crashes the
  interpreter when the garbage collector frees it as part of a reference cycle,
  for example through a retained exception traceback. This happens without raso:
  `c = [pickle.PickleBuffer(memoryview(b"12"))]; c.append(c); del c;
  gc.collect()` crashed CPython 3.11.14 (and the same crash appeared in CI on
  3.11.18), and did not crash the 3.12.12, 3.13.11, 3.14.3 or 3.15.0 builds we
  tested. A related CPython report is
  [gh-122306](https://github.com/python/cpython/issues/122306). Whether raso
  accepts or refuses the buffer does not matter: raso accepts one over numeric
  memory and refuses one over bytes, and a refusal's `ValueError`, if the caller
  keeps it in a cycle, can itself be what holds the buffer when the crash comes.
