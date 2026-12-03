"""Estimator and independent sklearn differential contracts, written first."""
import numpy as np
import pytest
from raso import KMeans, DBSCAN, AgglomerativeClustering, GaussianMixture

X = np.array([[0., 0.], [.1, .2], [.3, -.1], [10., 9.], [10.1, 9.2], [9.9, 8.8]])

def partition(labels):
    return np.asarray(labels)[:, None] == np.asarray(labels)[None, :]

@pytest.mark.parametrize("factory", [
    lambda: KMeans(n_clusters=2, n_init=3, random_state=42),
    lambda: DBSCAN(eps=0.6, min_samples=2),
    lambda: AgglomerativeClustering(n_clusters=2),
    lambda: GaussianMixture(n_components=2, n_init=2, random_state=42),
])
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
    with pytest.raises(ValueError): model.set_params(no_such_parameter=3)


def test_kmeans_differential_and_fitted_methods():
    ref_mod = pytest.importorskip("sklearn.cluster")
    ref = ref_mod.KMeans(n_clusters=2, n_init=10, random_state=42).fit(X)
    model = KMeans(n_clusters=2, n_init=10, random_state=42).fit(X)
    np.testing.assert_array_equal(partition(model.labels_), partition(ref.labels_))
    assert model.inertia_ == pytest.approx(ref.inertia_, rel=1e-8)
    np.testing.assert_array_equal(model.predict(X), model.labels_)
    distances = model.transform(X)
    np.testing.assert_allclose(distances, np.linalg.norm(X[:, None, :] - model.cluster_centers_, axis=2))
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
    x = np.array([[0., 0.], [.2, .1], [1., .4], [5., 2.], [8., 1.]])
    ref = ref_mod.AgglomerativeClustering(n_clusters=2, linkage=linkage, compute_distances=True).fit(x)
    model = AgglomerativeClustering(n_clusters=2, linkage=linkage).fit(x)
    np.testing.assert_array_equal(partition(model.labels_), partition(ref.labels_))
    np.testing.assert_allclose(model.distances_, ref.distances_, rtol=1e-9, atol=1e-10)
    assert model.children_.shape == (4, 2)


@pytest.mark.parametrize("covariance_type", ["full", "diag", "spherical", "tied"])
def test_gmm_single_component_differential(covariance_type):
    ref_mod = pytest.importorskip("sklearn.mixture")
    ref = ref_mod.GaussianMixture(n_components=1, covariance_type=covariance_type, reg_covar=1e-5, random_state=42).fit(X)
    model = GaussianMixture(n_components=1, covariance_type=covariance_type, reg_covar=1e-5, random_state=42).fit(X)
    np.testing.assert_allclose(model.means_, ref.means_, atol=1e-10)
    np.testing.assert_allclose(model.covariances_, ref.covariances_, rtol=1e-9, atol=1e-10)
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
    np.testing.assert_allclose(a.predict_proba(X).sum(axis=1), 1.)
    assert a.predict(X[:1]).shape == (1,)


@pytest.mark.parametrize("model", [KMeans(n_clusters=2), DBSCAN(), AgglomerativeClustering(), GaussianMixture()])
def test_invalid_data(model):
    for x in [np.empty((0, 2)), np.ones((3, 0)), [[0., np.nan], [1., 2.]], [1., 2.]]:
        with pytest.raises(ValueError): model.fit(x)


def test_ward_rejects_non_euclidean():
    with pytest.raises(ValueError): AgglomerativeClustering(linkage="ward", metric="cosine").fit(X)
