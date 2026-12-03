"""Estimator and independent sklearn differential contracts, written first."""

from typing import Any

import numpy as np
import pytest

from raso import DBSCAN, AgglomerativeClustering, GaussianMixture, KMeans

X = np.array(
    [[0.0, 0.0], [0.1, 0.2], [0.3, -0.1], [10.0, 9.0], [10.1, 9.2], [9.9, 8.8]]
)


def partition(labels):
    return np.asarray(labels)[:, None] == np.asarray(labels)[None, :]


@pytest.mark.parametrize(
    "factory",
    [
        lambda: KMeans(n_clusters=2, n_init=3, random_state=42),
        lambda: DBSCAN(eps=0.6, min_samples=2),
        lambda: AgglomerativeClustering(n_clusters=2),
        lambda: GaussianMixture(n_components=2, n_init=2, random_state=42),
    ],
)
def test_estimator_protocol(factory):
    model = factory()
    assert model.fit(X, y=None) is model
    labels = model.fit_predict(X, y=None)
    assert labels.shape == (6,)
    assert model.n_features_in_ == 2
    params = model.get_params()
    assert model.set_params(**params) is model
    sklearn = pytest.importorskip("sklearn.base")
    assert sklearn.clone(model).get_params() == params
    with pytest.raises(ValueError):
        model.set_params(no_such_parameter=3)


def test_kmeans_differential_and_fitted_methods():
    ref_mod = pytest.importorskip("sklearn.cluster")
    ref = ref_mod.KMeans(n_clusters=2, n_init=10, random_state=42).fit(X)
    model = KMeans(n_clusters=2, n_init=10, random_state=42).fit(X)
    np.testing.assert_array_equal(partition(model.labels_), partition(ref.labels_))
    assert model.inertia_ == pytest.approx(ref.inertia_, rel=1e-8)
    np.testing.assert_array_equal(model.predict(X), model.labels_)
    distances = model.transform(X)
    np.testing.assert_allclose(
        distances, np.linalg.norm(X[:, None, :] - model.cluster_centers_, axis=2)
    )
    assert model.n_iter_ >= 1
    assert KMeans(n_clusters=2).fit_transform(X).shape == (6, 2)


@pytest.mark.parametrize("metric", ["euclidean", "manhattan", "cosine"])
def test_dbscan_differential(metric):
    ref_mod = pytest.importorskip("sklearn.cluster")
    ref = ref_mod.DBSCAN(eps=0.3, min_samples=2, metric=metric).fit(X)
    model = DBSCAN(eps=0.3, min_samples=2, metric=metric).fit(X)
    np.testing.assert_array_equal(model.labels_, ref.labels_)
    np.testing.assert_array_equal(model.core_sample_indices_, ref.core_sample_indices_)
    np.testing.assert_allclose(model.components_, X[model.core_sample_indices_])


@pytest.mark.parametrize("linkage", ["ward", "complete", "average", "single"])
def test_agglomerative_differential(linkage):
    ref_mod = pytest.importorskip("sklearn.cluster")
    # Asymmetric distances avoid unspecified tie ordering.
    x = np.array([[0.0, 0.0], [0.2, 0.1], [1.0, 0.4], [5.0, 2.0], [8.0, 1.0]])
    ref = ref_mod.AgglomerativeClustering(
        n_clusters=2, linkage=linkage, compute_distances=True
    ).fit(x)
    model = AgglomerativeClustering(n_clusters=2, linkage=linkage).fit(x)
    np.testing.assert_array_equal(partition(model.labels_), partition(ref.labels_))
    np.testing.assert_allclose(model.distances_, ref.distances_, rtol=1e-9, atol=1e-10)
    assert model.children_.shape == (4, 2)


@pytest.mark.parametrize("covariance_type", ["full", "diag", "spherical", "tied"])
def test_gmm_single_component_differential(covariance_type):
    ref_mod = pytest.importorskip("sklearn.mixture")
    ref = ref_mod.GaussianMixture(
        n_components=1, covariance_type=covariance_type, reg_covar=1e-5, random_state=42
    ).fit(X)
    model = GaussianMixture(
        n_components=1, covariance_type=covariance_type, reg_covar=1e-5, random_state=42
    ).fit(X)
    np.testing.assert_allclose(model.means_, ref.means_, atol=1e-10)
    np.testing.assert_allclose(
        model.covariances_, ref.covariances_, rtol=1e-9, atol=1e-10
    )
    np.testing.assert_allclose(model.score_samples(X), ref.score_samples(X), atol=1e-8)
    np.testing.assert_allclose(model.predict_proba(X), ref.predict_proba(X), atol=1e-8)
    assert model.aic(X) == pytest.approx(ref.aic(X), abs=1e-7)
    assert model.bic(X) == pytest.approx(ref.bic(X), abs=1e-7)
    assert model.score(X) == pytest.approx(np.mean(model.score_samples(X)))
    assert model.converged_
    assert np.isfinite(model.lower_bound_)


def test_gmm_predict_consistent_and_seeded():
    a = GaussianMixture(n_components=2, random_state=42, n_init=3).fit(X)
    b = GaussianMixture(n_components=2, random_state=42, n_init=3).fit(X)
    np.testing.assert_array_equal(a.predict(X), a.predict_proba(X).argmax(axis=1))
    np.testing.assert_array_equal(a.means_, b.means_)
    np.testing.assert_allclose(a.predict_proba(X).sum(axis=1), 1.0)
    assert a.predict(X[:1]).shape == (1,)


@pytest.mark.parametrize(
    "model",
    [KMeans(n_clusters=2), DBSCAN(), AgglomerativeClustering(), GaussianMixture()],
)
def test_invalid_data(model):
    for x in [
        np.empty((0, 2)),
        np.ones((3, 0)),
        [[0.0, np.nan], [1.0, 2.0]],
        [1.0, 2.0],
    ]:
        with pytest.raises(ValueError):
            model.fit(x)


def test_ward_rejects_non_euclidean():
    with pytest.raises(ValueError):
        AgglomerativeClustering(linkage="ward", metric="cosine").fit(X)


@pytest.mark.parametrize(
    "factory",
    [
        lambda: KMeans(n_clusters=2),
        DBSCAN,
        AgglomerativeClustering,
        GaussianMixture,
    ],
)
def test_complex_input_rejected_without_silent_cast(factory):
    x = X.astype(np.complex128)
    x[0, 0] += 3j
    with pytest.raises(ValueError, match=r"[Cc]omplex"):
        factory().fit(x)


@pytest.mark.parametrize(
    "model",
    [
        KMeans(n_clusters=-1),
        KMeans(n_init=-1),
        KMeans(max_iter=-1),
        KMeans(n_clusters=1.5),  # ty: ignore[invalid-argument-type]  # rejected at run time
        KMeans(random_state=-1),
        DBSCAN(min_samples=-1),
        DBSCAN(min_samples=2.5),  # ty: ignore[invalid-argument-type]  # rejected at run time
        AgglomerativeClustering(n_clusters=-1),
        GaussianMixture(n_components=-1),
        GaussianMixture(n_init=-1),
        GaussianMixture(max_iter=-1),
        GaussianMixture(random_state=-1),
    ],
)
def test_invalid_integer_parameters_are_value_errors(model):
    with pytest.raises(ValueError):
        model.fit(X)


@pytest.mark.parametrize(
    "factory,methods",
    [
        (lambda: KMeans(n_clusters=2), ["predict", "transform", "score"]),
        (
            GaussianMixture,
            ["predict", "predict_proba", "score_samples", "score", "aic", "bic"],
        ),
    ],
)
def test_unfitted_errors_and_prediction_validation(factory, methods):
    sklearn_exceptions = pytest.importorskip("sklearn.exceptions")
    model = factory()
    for method in methods:
        with pytest.raises(sklearn_exceptions.NotFittedError):
            getattr(model, method)(X)
    model.fit(X)
    for method in methods:
        with pytest.raises(ValueError):
            getattr(model, method)(X[:, :1])
        with pytest.raises(ValueError):
            getattr(model, method)(np.array([[np.inf, 0.0]]))
        with pytest.raises(ValueError):
            getattr(model, method)(X.astype(complex) + 1j)


@pytest.mark.parametrize(
    "factory",
    [
        lambda: KMeans(n_clusters=2),
        DBSCAN,
        AgglomerativeClustering,
        GaussianMixture,
    ],
)
def test_failed_refit_preserves_public_fitted_state(factory):
    model = factory().fit(X)
    before = model.labels_.copy()
    with pytest.raises(ValueError):
        model.fit(np.array([[np.nan, 0.0], [1.0, 1.0]]))
    np.testing.assert_array_equal(model.labels_, before)
    assert model.n_features_in_ == X.shape[1]
    if hasattr(model, "predict"):
        np.testing.assert_array_equal(model.predict(X), before)


@pytest.mark.parametrize(
    "factory,param",
    [
        (lambda: KMeans(n_clusters=2), "n_clusters"),
        (lambda: GaussianMixture(n_components=2), "n_components"),
    ],
)
def test_set_params_does_not_mutate_previous_fit(factory, param):
    model = factory().fit(X)
    before = model.predict(X).copy()
    model.set_params(**{param: 1})
    np.testing.assert_array_equal(model.predict(X), before)
    model.fit(X)
    assert len(np.unique(model.predict(X))) == 1


@pytest.mark.parametrize(
    "model", [KMeans(), DBSCAN(), AgglomerativeClustering(), GaussianMixture()]
)
def test_sklearn_clusterer_tags(model):
    base = pytest.importorskip("sklearn.base")
    assert base.is_clusterer(model)


INIT_X = np.array(
    [
        [0.0, 0.0],
        [1.0, 0.5],
        [0.5, 1.2],
        [5.0, 5.0],
        [6.0, 5.5],
        [5.5, 6.5],
        [0.0, 6.0],
        [1.0, 7.0],
        [-0.5, 6.5],
        [3.0, 3.0],
    ]
)
INIT_C = np.array([[0.0, 0.0], [1.0, 1.0], [6.0, 6.0]])


@pytest.mark.parametrize("max_iter", [1, 2, 300])
def test_kmeans_init_array_differential(max_iter):
    ref_mod = pytest.importorskip("sklearn.cluster")
    ref = ref_mod.KMeans(3, init=INIT_C, n_init=1, max_iter=max_iter).fit(INIT_X)
    model = KMeans(3, init=INIT_C, n_init=1, max_iter=max_iter).fit(INIT_X)
    np.testing.assert_allclose(model.cluster_centers_, ref.cluster_centers_, atol=1e-12)
    np.testing.assert_array_equal(model.labels_, ref.labels_)
    assert model.inertia_ == pytest.approx(ref.inertia_, rel=1e-12)
    assert model.n_iter_ == ref.n_iter_


def test_kmeans_init_array_runs_once_and_warns():
    one = KMeans(3, init=INIT_C, n_init=1).fit(INIT_X)
    with pytest.warns(RuntimeWarning, match="n_init=10"):
        many = KMeans(3, init=INIT_C.tolist(), random_state=7).fit(INIT_X)
    np.testing.assert_array_equal(one.cluster_centers_, many.cluster_centers_)


@pytest.mark.parametrize(
    "init",
    ["random", INIT_C[:2], INIT_C[:, :1], INIT_C[0], [[0.0, np.nan]] * 3, INIT_C + 1j],
)
def test_kmeans_invalid_init(init):
    with pytest.raises(ValueError):
        KMeans(3, init=init, n_init=1).fit(INIT_X)


GMM_Y = np.array(
    [
        [-3.0, 0.2],
        [-2.0, 1.0],
        [-2.5, -0.5],
        [-1.5, 0.4],
        [-2.2, 0.1],
        [2.0, -1.0],
        [3.0, 0.3],
        [2.5, 1.1],
        [1.8, 0.0],
        [2.6, -0.4],
        [0.1, 0.2],
        [0.3, -0.2],
    ]
)
GMM_PRECISIONS = {
    "full": np.array([[[1.0, 0.2], [0.2, 0.5]], [[0.8, -0.1], [-0.1, 1.5]]]),
    "tied": np.array([[1.0, 0.2], [0.2, 0.5]]),
    "diag": np.array([[1.0, 0.5], [0.8, 1.5]]),
    "spherical": np.array([1.0, 0.8]),
}


@pytest.mark.parametrize("covariance_type", ["full", "diag", "spherical", "tied"])
def test_gmm_fixed_init_differential(covariance_type):
    ref_mod = pytest.importorskip("sklearn.mixture")
    # One set of keyword arguments for both libraries.
    kw: dict[str, Any] = {
        "covariance_type": covariance_type,
        "weights_init": [0.4, 0.6],
        "means_init": [[-1.0, 0.0], [1.0, 0.5]],
        "precisions_init": GMM_PRECISIONS[covariance_type],
        "max_iter": 5,
        "tol": 0.0,
    }
    with pytest.warns(Warning):  # sklearn's ConvergenceWarning for tol=0
        ref = ref_mod.GaussianMixture(2, **kw).fit(GMM_Y)
    model = GaussianMixture(2, n_init=3, **kw).fit(GMM_Y)
    np.testing.assert_allclose(model.weights_, ref.weights_, atol=1e-10)
    np.testing.assert_allclose(model.means_, ref.means_, atol=1e-10)
    np.testing.assert_allclose(model.covariances_, ref.covariances_, atol=1e-10)
    np.testing.assert_allclose(
        model.predict_proba(GMM_Y), ref.predict_proba(GMM_Y), atol=1e-9
    )
    assert model.lower_bound_ == pytest.approx(ref.score(GMM_Y), abs=1e-10)


@pytest.mark.parametrize(
    "kw",
    [
        {"weights_init": [0.5, 0.6]},
        {"weights_init": [[0.5, 0.5]]},
        {"weights_init": [-0.5, 1.5]},
        {"means_init": [[0.0, 0.0]]},
        {"means_init": [0.0, 0.0]},
        {"precisions_init": np.eye(2)},  # full needs a 3-d array
        {"precisions_init": [[[1.0, 2.0], [2.0, 1.0]], [[1.0, 0.0], [0.0, 1.0]]]},
        {"covariance_type": "spherical", "precisions_init": [1.0, 0.0]},
    ],
)
def test_gmm_invalid_init(kw):
    with pytest.raises(ValueError):
        GaussianMixture(2, **kw).fit(GMM_Y)
