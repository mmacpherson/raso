"""The input boundary: data that float64 conversion would silently change is
rejected with ValueError at every entry point of every estimator, and the
estimator is left exactly as it was. Valid numeric input converts as before.
"""

from __future__ import annotations

import datetime
import importlib
import os
from types import ModuleType

import numpy as np
import pytest

import raso
from raso import (
    DBSCAN,
    HDBSCAN,
    MDS,
    PCA,
    PPCA,
    TSNE,
    UMAP,
    AgglomerativeClustering,
    GaussianMixture,
    Isomap,
    KernelPCA,
    KMeans,
    PaCMAP,
    SpectralEmbedding,
    TruncatedSVD,
)


def optional(module: str) -> ModuleType:
    """Import ``module``, or skip; with RASO_REQUIRE_OPTIONAL=1 (make and CI),
    a missing pandas, polars, pyarrow or SciPy fails instead, so these cases cannot
    silently stop running."""
    if os.environ.get("RASO_REQUIRE_OPTIONAL") == "1":
        return importlib.import_module(module)
    return pytest.importorskip(module)


RNG = np.random.default_rng(0)
X = np.vstack([RNG.normal(c, 0.5, (10, 3)) for c in (0.0, 1.5, 3.0)])

FACTORIES = {
    "TruncatedSVD": TruncatedSVD,
    "KernelPCA": KernelPCA,
    "SpectralEmbedding": lambda: SpectralEmbedding(n_neighbors=12),
    "Isomap": lambda: Isomap(n_neighbors=12),
    "PaCMAP": lambda: PaCMAP(n_neighbors=5, num_iters=(2, 2, 2)),
    "PCA": PCA,
    "PPCA": PPCA,
    "MDS": MDS,
    "TSNE": lambda: TSNE(perplexity=5.0, n_iter=10, random_state=0),
    "UMAP": lambda: UMAP(n_neighbors=5, n_epochs=5, random_state=0),
    "KMeans": lambda: KMeans(3, random_state=0),
    "DBSCAN": DBSCAN,
    "AgglomerativeClustering": AgglomerativeClustering,
    "GaussianMixture": lambda: GaussianMixture(3, random_state=0),
    "HDBSCAN": lambda: HDBSCAN(min_cluster_size=5),
}


def test_the_factories_cover_every_estimator() -> None:
    estimators = {
        name
        for name in raso.__all__
        if isinstance(getattr(raso, name), type) and hasattr(getattr(raso, name), "fit")
    }
    assert set(FACTORIES) == estimators


# --- Bad values, each built in the shape the entry point expects ------------


def _object_with(arr: np.ndarray, element: object) -> np.ndarray:
    out = arr.astype(object)
    out.flat[0] = element
    return out


def _sparse(arr: np.ndarray) -> object:
    sparse = optional("scipy.sparse")
    if arr.ndim != 2:
        pytest.skip("sparse matrices are 2-D")
    return sparse.csr_matrix(arr)


COMPLEX = "Complex data is not supported"
STRINGS = "String data is not supported"
DATES = "Datetime and timedelta data is not supported"
MASKED = "Masked arrays are not supported, whether or not any value is masked"
SPARSE = "Sparse matrices are not supported"
BYTES = "Bytes and byte buffers are not supported"

BAD = {
    "complex": (lambda a: a + 1j, COMPLEX),
    "complex-list": (lambda a: (a + 1j).tolist(), COMPLEX),
    "object-numpy-complex": (lambda a: _object_with(a, np.complex128(1 + 2j)), COMPLEX),
    "object-python-complex": (lambda a: _object_with(a, 1 + 2j), COMPLEX),
    "masked-unmasked": (np.ma.masked_array, MASKED),
    "masked": (lambda a: np.ma.masked_array(a, mask=np.ones(a.shape, bool)), MASKED),
    "datetime64": (lambda a: np.zeros(a.shape, "datetime64[s]"), DATES),
    "timedelta64": (lambda a: np.zeros(a.shape, "timedelta64[s]"), DATES),
    "object-datetime": (
        lambda a: _object_with(a, datetime.datetime(2020, 1, 1)),
        DATES,
    ),
    "numeric-strings": (lambda a: a.astype(str), STRINGS),
    "bytes": (lambda a: a.astype("S32"), BYTES),
    "object-string": (lambda a: _object_with(a, "1.5"), STRINGS),
    "sparse": (_sparse, SPARSE),
}


def _snapshot(est: object) -> dict[str, object]:
    return dict(vars(est))


def _assert_unchanged(est: object, before: dict[str, object]) -> None:
    after = vars(est)
    assert set(after) == set(before)
    for key, value in before.items():
        assert after[key] is value, key


def _check(call, bad_kind: str, valid: np.ndarray, est: object, where: str) -> None:
    make, message = BAD[bad_kind]
    value = make(valid)
    before = _snapshot(est)
    expected = message if where == "X" else f"{message}"
    with pytest.raises(ValueError, match=expected) as caught:
        call(value)
    assert type(caught.value) is ValueError
    if where != "X":
        assert f"(in {where})" in str(caught.value)
    _assert_unchanged(est, before)


# --- fit / fit_transform / fit_predict --------------------------------------------


@pytest.mark.parametrize("bad", list(BAD))
@pytest.mark.parametrize("name", list(FACTORIES))
def test_fit_rejects_and_fits_nothing(name: str, bad: str) -> None:
    est = FACTORIES[name]()
    _check(est.fit, bad, X, est, "X")
    assert not hasattr(est, "n_features_in_")
    method = "fit_predict" if hasattr(est, "fit_predict") else "fit_transform"
    _check(getattr(est, method), bad, X, est, "X")
    assert not hasattr(est, "n_features_in_")


@pytest.mark.parametrize("bad", list(BAD))
@pytest.mark.parametrize("name", list(FACTORIES))
def test_a_refused_fit_with_a_callback_registers_nothing(name: str, bad: str) -> None:
    """On the progress path a refused X reaches no checkpoint, publishes nothing
    and leaves no fit registered: the next fit of the same estimator runs."""
    est = FACTORIES[name]()
    calls: list[object] = []
    method = "fit_predict" if hasattr(est, "fit_predict") else "fit_transform"
    for entry in ("fit", method):
        call = getattr(est, entry)
        _check(lambda v, call=call: call(v, callback=calls.append), bad, X, est, "X")
        assert not hasattr(est, "n_features_in_")
    assert calls == []
    est.fit(X, callback=calls.append)
    assert est.n_features_in_ == X.shape[1]


# --- Methods of a fitted estimator --------------------------------------------------

METHODS = [
    ("PCA", "transform", 3),
    ("PCA", "inverse_transform", 2),
    ("PPCA", "transform", 3),
    ("PPCA", "inverse_transform", 2),
    ("PPCA", "observation_mean", 2),
    ("TruncatedSVD", "transform", 3),
    ("TruncatedSVD", "inverse_transform", 2),
    ("KernelPCA", "transform", 3),
    ("Isomap", "transform", 3),
    ("UMAP", "transform", 3),
    ("KMeans", "transform", 3),
    ("KMeans", "predict", 3),
    ("KMeans", "score", 3),
    ("GaussianMixture", "predict", 3),
    ("GaussianMixture", "predict_proba", 3),
    ("GaussianMixture", "score_samples", 3),
    ("GaussianMixture", "score", 3),
    ("GaussianMixture", "aic", 3),
    ("GaussianMixture", "bic", 3),
]


@pytest.mark.parametrize("bad", list(BAD))
@pytest.mark.parametrize(("name", "method", "cols"), METHODS)
def test_methods_reject_and_leave_the_fit(
    name: str, method: str, cols: int, bad: str
) -> None:
    est = FACTORIES[name]().fit(X)
    _check(getattr(est, method), bad, X[:5, :cols].copy(), est, "X")


# --- Precomputed inputs, TSNE's init and the clusterers' initial arrays -----------


D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
A = np.exp(-(D**2))
np.fill_diagonal(A, 0.0)


@pytest.mark.parametrize("bad", list(BAD))
def test_precomputed_inputs_reject(bad: str) -> None:
    mds = MDS(dissimilarity="precomputed")
    _check(mds.fit, bad, D, mds, "X")
    spectral = SpectralEmbedding(affinity="precomputed")
    _check(spectral.fit, bad, A, spectral, "X")
    assert not hasattr(mds, "n_features_in_")
    assert not hasattr(spectral, "n_features_in_")


INITS = [
    ("TSNE", "init", RNG.normal(size=(30, 2))),
    ("KMeans", "init", X[:3].copy()),
    ("GaussianMixture", "weights_init", np.full(3, 1 / 3)),
    ("GaussianMixture", "means_init", X[:3].copy()),
    ("GaussianMixture", "precisions_init", np.stack([np.eye(3)] * 3)),
]


@pytest.mark.filterwarnings("ignore:Explicit initial center position")
@pytest.mark.parametrize("bad", list(BAD))
@pytest.mark.parametrize(("name", "param", "value"), INITS)
def test_initial_arrays_reject_and_name_the_parameter(
    name: str, param: str, value: np.ndarray, bad: str
) -> None:
    make, message = BAD[bad]
    bad_value = make(value)
    est = FACTORIES[name]().set_params(**{param: bad_value})
    with pytest.raises(ValueError, match=message) as caught:
        est.fit(X)
    assert type(caught.value) is ValueError
    assert f"(in {param})" in str(caught.value)
    assert not hasattr(est, "n_features_in_")
    calls: list[object] = []
    with pytest.raises(ValueError, match=message):
        est.fit(X, callback=calls.append)
    assert calls == []
    assert not hasattr(est, "n_features_in_")
    est.set_params(**{param: value}).fit(X, callback=calls.append)
    assert est.n_features_in_ == X.shape[1]


# --- Valid input converts exactly as before -----------------------------------------


def test_valid_numeric_kinds_convert_as_float64() -> None:
    ints = np.arange(30 * 3).reshape(30, 3) % 7
    reference = PCA().fit_transform(ints.astype(np.float64))
    for valid in (
        ints,
        ints.astype(np.int8),
        ints.astype(np.uint16),
        ints.astype(np.float32),
        ints.tolist(),
        ints.astype(object),
    ):
        np.testing.assert_array_equal(PCA().fit_transform(valid), reference)
    bools = (ints % 2).astype(bool)
    np.testing.assert_array_equal(
        PCA().fit_transform(bools), PCA().fit_transform(bools.astype(np.float64))
    )


def test_a_numeric_dataframe_converts_as_its_values() -> None:
    pd = optional("pandas")
    frame = pd.DataFrame(X, columns=["a", "b", "c"])
    np.testing.assert_array_equal(PCA().fit_transform(frame), PCA().fit_transform(X))


def test_missing_values_are_a_value_error() -> None:
    with_none = X.astype(object)
    with_none[0, 0] = None
    with pytest.raises(ValueError):
        PCA().fit(with_none)
    pd = optional("pandas")
    frame = pd.DataFrame(
        {"a": pd.array([1, None, 3] * 10, dtype="Int64"), "b": X[:, 0]}
    )
    with pytest.raises(ValueError):
        PCA().fit(frame)


def test_ragged_and_unconvertible_input_is_a_value_error() -> None:
    with pytest.raises(ValueError, match="must be a numeric array"):
        PCA().fit([[1.0, 2.0], [3.0]])
    with pytest.raises(ValueError, match="must be a numeric array"):
        PCA().fit(np.array([[object(), 1.0]], dtype=object))
