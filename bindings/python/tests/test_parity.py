"""Stage 2C Python parity: the estimator protocol on all fifteen classes, and the
parameters and fitted results that were not reachable from Python before."""

import inspect

import numpy as np
import pytest
from sklearn.base import clone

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


def _blobs(per: int = 15, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.vstack([rng.normal(c, 0.5, size=(per, 4)) for c in (0.0, 4.0, 8.0)])


X = _blobs()

# Every class with a non-default value for every parameter, so a round trip that
# silently drops or resets a parameter is visible.
NON_DEFAULT = [
    PCA(n_components=3),
    PPCA(n_components=1, max_iter=50, tol=1e-4, random_state=3, solver="em"),
    TruncatedSVD(n_components=3),
    KernelPCA(n_components=3, kernel="poly", gamma=0.5, degree=2, coef0=0.5),
    MDS(n_components=3, dissimilarity="precomputed"),
    SpectralEmbedding(n_components=3, n_neighbors=7, affinity="precomputed"),
    Isomap(n_components=3, n_neighbors=7),
    PaCMAP(
        n_components=3,
        n_neighbors=5,
        n_iter=90,
        learning_rate=0.5,
        mn_ratio=0.4,
        fp_ratio=1.5,
        random_state=4,
        apply_pca=False,
        init="random",
        num_iters=(10, 20, 30),
    ),
    TSNE(
        n_components=3,
        perplexity=5.0,
        learning_rate=50.0,
        n_iter=300,
        early_exaggeration=4.0,
        early_exaggeration_iter=50,
        metric="manhattan",
        random_state=5,
        init="random",
    ),
    UMAP(
        n_neighbors=7,
        n_components=3,
        min_dist=0.2,
        spread=1.5,
        metric="cosine",
        n_epochs=20,
        learning_rate=0.5,
        negative_sample_rate=3,
        random_state=6,
        init="random",
    ),
    HDBSCAN(
        min_cluster_size=4,
        min_samples=3,
        metric="manhattan",
        cluster_selection_epsilon=0.1,
        cluster_selection_method="leaf",
        allow_single_cluster=True,
    ),
    KMeans(n_clusters=4, n_init=2, max_iter=50, tol=1e-3, random_state=7),
    DBSCAN(eps=0.8, min_samples=3, metric="cosine"),
    AgglomerativeClustering(n_clusters=4, linkage="average", metric="manhattan"),
    GaussianMixture(
        n_components=2,
        covariance_type="diag",
        reg_covar=1e-5,
        max_iter=50,
        tol=1e-4,
        n_init=2,
        random_state=8,
    ),
]
IDS = [type(e).__name__ for e in NON_DEFAULT]


def test_all_fifteen_estimators_are_covered() -> None:
    assert len({type(e) for e in NON_DEFAULT}) == 15


@pytest.mark.parametrize("estimator", NON_DEFAULT, ids=IDS)
def test_get_params_names_every_constructor_parameter(estimator) -> None:
    names = [
        p for p in inspect.signature(type(estimator).__init__).parameters if p != "self"
    ]
    params = estimator.get_params()
    assert list(params) == names
    for name in names:
        assert params[name] is getattr(estimator, name)


@pytest.mark.parametrize("estimator", NON_DEFAULT, ids=IDS)
def test_sklearn_clone_round_trips_the_parameters(estimator) -> None:
    copy = clone(estimator)
    assert type(copy) is type(estimator)
    assert copy is not estimator
    assert copy.get_params() == estimator.get_params()


@pytest.mark.parametrize("estimator", NON_DEFAULT, ids=IDS)
def test_set_params_round_trips_and_rejects_unknown_names(estimator) -> None:
    fresh = type(estimator)()
    assert fresh.set_params(**estimator.get_params()) is fresh
    assert fresh.get_params() == estimator.get_params()
    with pytest.raises(ValueError, match="Unknown parameter"):
        fresh.set_params(not_a_parameter=1)


@pytest.mark.parametrize("estimator", NON_DEFAULT, ids=IDS)
def test_sklearn_tags_are_available(estimator) -> None:
    tags = estimator.__sklearn_tags__()
    assert tags.target_tags.required is False


@pytest.mark.parametrize(
    "cls", [PCA, PPCA, MDS, TSNE, UMAP, HDBSCAN], ids=lambda c: c.__name__
)
def test_converted_classes_have_no_fitted_attributes_before_fit(cls) -> None:
    estimator = cls()
    fitted = [name for name in vars(estimator) if name.endswith("_")]
    assert fitted == []


@pytest.mark.parametrize("cls", [PCA, PPCA, UMAP], ids=lambda c: c.__name__)
def test_transform_before_fit_raises(cls) -> None:
    with pytest.raises(ValueError, match="not fitted"):
        cls().transform(X)


def test_set_params_takes_effect_on_the_next_fit() -> None:
    pca = PCA(n_components=2).fit(X)
    assert pca.components_.shape == (2, 4)
    pca.set_params(n_components=3).fit(X)
    assert pca.components_.shape == (3, 4)
    umap = UMAP(n_neighbors=5, n_epochs=5, random_state=0)
    umap.set_params(init="random").fit(X)
    assert umap.init_used_ == "random"


def test_clone_refits_to_the_same_result() -> None:
    original = UMAP(n_neighbors=5, n_epochs=20, random_state=1)
    a = original.fit_transform(X)
    b = clone(original).fit_transform(X)
    np.testing.assert_array_equal(a, b)


def test_hdbscan_is_a_clusterer() -> None:
    model = HDBSCAN(min_cluster_size=5)
    assert model.__sklearn_tags__().estimator_type == "clusterer"
    labels = model.fit_predict(X)
    np.testing.assert_array_equal(labels, model.labels_)
    assert model.n_features_in_ == 4
    # Cluster fringes are weaker members than cores, and real clusters persist.
    assert np.ptp(model.probabilities_[labels >= 0]) > 0.0
    assert np.all(model.cluster_persistence_ > 0.0)


def test_array_valued_parameters_survive_clone() -> None:
    estimators = [
        KMeans(n_clusters=3, init=X[:3], n_init=1),
        GaussianMixture(
            n_components=3,
            weights_init=[0.3, 0.3, 0.4],
            means_init=X[[0, 15, 30]],
            precisions_init=np.array([np.eye(4)] * 3),
        ),
        TSNE(init=X[:, :2].copy(), n_iter=260, perplexity=10.0),
    ]
    for estimator, result in zip(
        estimators, ("cluster_centers_", "means_", "embedding_"), strict=True
    ):
        copy = clone(estimator)
        np.testing.assert_array_equal(
            getattr(copy.fit(X), result), getattr(estimator.fit(X), result)
        )


# UMAP init


def test_umap_init_selects_the_start() -> None:
    t = np.linspace(0.0, 2.0 * np.pi, 60, endpoint=False)
    x = np.column_stack([np.cos(t), np.sin(t), 0.1 * np.cos(3 * t)])
    spectral = UMAP(n_neighbors=5, n_epochs=0, random_state=0).fit(x)
    random = UMAP(n_neighbors=5, n_epochs=0, random_state=0, init="random").fit(x)
    assert spectral.init_used_ == "spectral"
    assert random.init_used_ == "random"
    assert not np.array_equal(spectral.embedding_, random.embedding_)
    with pytest.raises(ValueError, match="init"):
        UMAP(init="pca").fit(x)  # ty: ignore[invalid-argument-type]  # rejected at fit


# PPCA solver and diagnostics


def _model_covariance(model: PPCA) -> np.ndarray:
    w = model.components_
    return w.T @ w + model.noise_variance_ * np.eye(w.shape[1])


def test_ppca_closed_form_diagnostics() -> None:
    model = PPCA(n_components=2).fit(X)
    assert model.solver_used_ == "closed_form"
    assert model.stop_reason_ == "converged"
    assert model.converged_ is True
    assert model.n_iter_ == 0
    assert model.log_likelihood_history_.shape == (1,)


def test_ppca_em_matches_the_closed_form() -> None:
    exact = PPCA(n_components=2).fit(X)
    em = PPCA(n_components=2, solver="em", tol=1e-10, max_iter=20000).fit(X)
    assert em.solver_used_ == "em"
    assert em.stop_reason_ in ("converged", "stalled")
    assert em.n_iter_ > 1
    history = em.log_likelihood_history_
    assert history.shape == (em.n_iter_ + 1,)
    assert np.all(np.diff(history) >= -1e-8 * (1.0 + np.abs(history[:-1])))
    np.testing.assert_allclose(
        _model_covariance(em), _model_covariance(exact), rtol=1e-6, atol=1e-8
    )


def test_ppca_em_iteration_cap_is_reported() -> None:
    model = PPCA(n_components=2, solver="em", max_iter=2).fit(X)
    assert model.stop_reason_ == "max_iter"
    assert model.converged_ is False
    assert model.n_iter_ == 2


def test_ppca_rejects_an_unknown_solver() -> None:
    with pytest.raises(ValueError, match="solver"):
        PPCA(solver="svd").fit(X)  # ty: ignore[invalid-argument-type]  # rejected at fit


# SpectralEmbedding results and precomputed affinity


def test_spectral_embedding_exposes_its_spectrum_and_graph() -> None:
    model = SpectralEmbedding(n_components=2, n_neighbors=16)
    model.fit(X)
    n = X.shape[0]
    assert model.eigenvalues_.shape == (2,)
    assert np.all(np.diff(model.eigenvalues_) >= 0.0)
    assert model.affinity_matrix_.shape == (n, n)
    np.testing.assert_array_equal(model.affinity_matrix_, model.affinity_matrix_.T)
    w = model.affinity_matrix_
    degree = w.sum(axis=1)
    laplacian = np.eye(n) - w / np.sqrt(np.outer(degree, degree))
    np.testing.assert_allclose(model.normalized_laplacian_, laplacian, atol=1e-12)
    # The smallest eigenvalue, zero for a connected graph, is the omitted one.
    np.testing.assert_allclose(
        model.eigenvalues_, np.linalg.eigvalsh(laplacian)[1:3], atol=1e-10
    )


def test_spectral_embedding_precomputed_affinity_reproduces_the_fit() -> None:
    graph = SpectralEmbedding(n_components=2, n_neighbors=16).fit(X)
    precomputed = SpectralEmbedding(n_components=2, affinity="precomputed")
    embedding = precomputed.fit_transform(graph.affinity_matrix_)
    np.testing.assert_array_equal(embedding, graph.embedding_)
    np.testing.assert_array_equal(precomputed.eigenvalues_, graph.eigenvalues_)
    with pytest.raises(ValueError, match="affinity"):
        SpectralEmbedding(affinity="rbf").fit(X)  # ty: ignore[invalid-argument-type]  # rejected at fit


# Isomap geodesic distances


def test_isomap_dist_matrix_is_the_geodesic_distance() -> None:
    x = np.array([[0.0], [1.0], [3.0], [6.0]])
    model = Isomap(n_components=1, n_neighbors=1).fit(x)
    expected = np.abs(x - x.T)  # a chain: geodesic equals the line distance
    np.testing.assert_allclose(model.dist_matrix_, expected, atol=1e-12)


# PaCMAP phases and pairs


def test_pacmap_num_iters_matches_the_n_iter_split() -> None:
    a = PaCMAP(n_neighbors=5, random_state=1).fit_transform(X)
    b = PaCMAP(n_neighbors=5, random_state=1, num_iters=(100, 100, 250)).fit_transform(
        X
    )
    np.testing.assert_array_equal(a, b)


def test_pacmap_num_iters_accepts_an_empty_phase_and_validates() -> None:
    model = PaCMAP(n_neighbors=5, num_iters=(0, 0, 20)).fit(X)
    assert np.all(np.isfinite(model.embedding_))
    for bad in [(1, 2), (1, -1, 2), (1.5, 1, 1), "abc"]:
        with pytest.raises(ValueError, match="num_iters"):
            PaCMAP(num_iters=bad).fit(X)  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError):
        PaCMAP(num_iters=(0, 0, 0)).fit(X)


def test_pacmap_exposes_the_sampled_pairs() -> None:
    model = PaCMAP(n_neighbors=5, random_state=0).fit(X)
    n = X.shape[0]
    for pairs in (model.pair_neighbors_, model.pair_mid_near_, model.pair_further_):
        assert pairs.ndim == 2
        assert pairs.shape[1] == 2
        assert pairs.dtype == np.uintp
        assert np.all(pairs < n)
        assert np.all(pairs[:, 0] != pairs[:, 1])
    # Per sample: 5 neighbours, round_half_even(5 * 0.5) = 2 mid-near pairs and
    # 5 * 2.0 = 10 further pairs.
    for pairs, k in (
        (model.pair_neighbors_, 5),
        (model.pair_mid_near_, 2),
        (model.pair_further_, 10),
    ):
        np.testing.assert_array_equal(pairs[:, 0], np.repeat(np.arange(n), k))
    neighbors = {(i, j) for i, j in model.pair_neighbors_.tolist()}
    assert not neighbors & {(i, j) for i, j in model.pair_further_.tolist()}


# n_features_in_


@pytest.mark.parametrize(
    "estimator",
    [
        PCA(),
        PPCA(),
        MDS(),
        TSNE(n_iter=260, perplexity=10.0),
        UMAP(n_epochs=5),
        HDBSCAN(),
    ],
    ids=lambda e: type(e).__name__,
)
def test_converted_classes_record_the_number_of_features(estimator) -> None:
    assert estimator.fit(X).n_features_in_ == X.shape[1] != X.shape[0]


# GaussianMixture default seed


def test_gaussian_mixture_default_seed_is_zero() -> None:
    rng = np.random.default_rng(3)
    x = rng.normal(size=(60, 2))  # one blob: the k-means start depends on the seed
    default = GaussianMixture(n_components=3).fit(x)
    zero = GaussianMixture(n_components=3, random_state=0).fit(x)
    none = GaussianMixture(n_components=3, random_state=None).fit(x)
    other = GaussianMixture(n_components=3, random_state=42).fit(x)
    np.testing.assert_array_equal(default.means_, zero.means_)
    np.testing.assert_array_equal(none.means_, zero.means_)
    # The data are chosen so the seed matters; otherwise the test would not
    # distinguish 0 from the old default of 42.
    assert not np.array_equal(other.means_, zero.means_)
