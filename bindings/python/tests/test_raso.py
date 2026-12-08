"""Tests for the raso Python bindings."""

import numpy as np
import pytest

from raso import HDBSCAN, MDS, PCA, PPCA, TSNE, UMAP


def _make_blobs(n_per: int = 30, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    c0 = rng.normal(loc=[0.0, 0.0, 0.0], scale=0.3, size=(n_per, 3))
    c1 = rng.normal(loc=[10.0, 10.0, 10.0], scale=0.3, size=(n_per, 3))
    return np.vstack([c0, c1])


def test_pca_and_ppca():
    X = _make_blobs(20, seed=42)
    pca = PCA(n_components=2)
    scores = pca.fit_transform(X)
    assert scores.shape == (40, 2)
    assert pca.components_ is not None and pca.components_.shape == (2, 3)
    assert pca.explained_variance_ratio_ is not None
    assert pca.explained_variance_ratio_.sum() <= 1.0 + 1e-9
    recon = pca.inverse_transform(scores)
    assert recon.shape == X.shape

    ppca = PPCA(n_components=2, max_iter=200, random_state=42)
    latent = ppca.fit_transform(X)
    assert latent.shape == (40, 2)
    assert ppca.noise_variance_ is not None and ppca.noise_variance_ > 0.0
    assert ppca.inverse_transform(latent).shape == X.shape


def test_ppca_reconstruction_matches_pca_projection():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(80, 5)) * np.array([3.0, 2.0, 1.0, 0.3, 0.2])
    pca = PCA(n_components=2)
    want = pca.inverse_transform(pca.fit_transform(X))
    ppca = PPCA(n_components=2)
    latent = ppca.fit_transform(X)
    np.testing.assert_allclose(ppca.inverse_transform(latent), want, atol=1e-10)
    generated = ppca.observation_mean(latent)
    assert ppca.components_ is not None and ppca.mean_ is not None
    np.testing.assert_allclose(
        generated, latent @ ppca.components_ + ppca.mean_, atol=1e-12
    )
    assert not np.allclose(generated, want, atol=1e-3)


def test_mds_and_tsne():
    X = _make_blobs(15, seed=7)
    mds = MDS(n_components=2)
    emb_mds = mds.fit_transform(X)
    assert emb_mds.shape == (30, 2)
    assert mds.eigenvalues_ is not None and len(mds.eigenvalues_) == 30

    tsne = TSNE(n_components=2, perplexity=8.0, n_iter=150, random_state=42)
    emb_tsne = tsne.fit_transform(X)
    assert emb_tsne.shape == (30, 2)
    assert np.all(np.isfinite(emb_tsne))
    assert tsne.kl_divergence_ is not None and tsne.kl_divergence_ >= 0.0


def test_umap_fit_transform_and_transform():
    X = _make_blobs(25, seed=42).astype(
        np.float32
    )  # float32 inputs should auto-convert
    model = UMAP(n_neighbors=8, n_components=2, min_dist=0.1, random_state=42)
    emb = model.fit_transform(X)

    assert emb.shape == (50, 2)
    assert emb.dtype == np.float64
    assert np.all(np.isfinite(emb))
    assert model.embedding_ is not None
    np.testing.assert_array_equal(model.embedding_, emb)

    emb2 = UMAP(
        n_neighbors=8, n_components=2, min_dist=0.1, random_state=42
    ).fit_transform(X)
    np.testing.assert_array_equal(emb, emb2)

    x_new = _make_blobs(5, seed=99)
    proj = model.transform(x_new)
    assert proj.shape == (10, 2)
    assert np.all(np.isfinite(proj))


def test_umap_reports_the_initialisation_used():
    t = np.linspace(0.0, 2.0 * np.pi, 60, endpoint=False)
    x = np.column_stack([np.cos(t), np.sin(t), 0.1 * np.cos(3 * t)])
    model = UMAP(n_neighbors=5, n_epochs=5, random_state=0)
    assert not hasattr(model, "init_used_")  # fitted attributes appear on fit
    model.fit(x)
    assert model.init_used_ == "spectral"


def test_umap_validation_errors():
    X = _make_blobs(10)
    with pytest.raises(ValueError, match="n_neighbors"):
        UMAP(n_neighbors=0).fit_transform(X)
    with pytest.raises(ValueError, match="unknown metric"):
        UMAP(metric="invalid").fit_transform(X)  # ty: ignore[invalid-argument-type]  # rejected at fit
    with pytest.raises(ValueError, match="2D array"):
        UMAP().fit_transform(np.array([1.0, 2.0, 3.0]))


def test_hdbscan_fit_predict_and_attributes():
    X = _make_blobs(25, seed=7)
    clusterer = HDBSCAN(
        min_cluster_size=5, metric="euclidean", cluster_selection_method="eom"
    )
    labels = clusterer.fit_predict(X)

    assert labels.shape == (50,)
    assert labels.dtype == np.int32
    unique = {int(label) for label in labels if label >= 0}
    assert len(unique) == 2
    assert clusterer.probabilities_ is not None
    assert clusterer.cluster_persistence_ is not None
    assert clusterer.probabilities_.shape == (50,)
    assert np.all((clusterer.probabilities_ >= 0.0) & (clusterer.probabilities_ <= 1.0))
    assert len(clusterer.cluster_persistence_) == 2


def test_hdbscan_validation_errors():
    X = _make_blobs(5)
    with pytest.raises(ValueError, match="min_cluster_size"):
        HDBSCAN(min_cluster_size=1).fit(X)
    with pytest.raises(ValueError, match="unknown cluster_selection_method"):
        HDBSCAN(cluster_selection_method="bad").fit(X)  # ty: ignore[invalid-argument-type]  # rejected at run time


def test_tsne_initial_embedding():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20, 3))
    init = rng.normal(size=(20, 2)) * 1e-2
    a = TSNE(perplexity=5.0, n_iter=50, random_state=1, init=init).fit_transform(X)
    b = TSNE(perplexity=5.0, n_iter=50, random_state=2, init=init).fit_transform(X)
    np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError):
        TSNE(perplexity=5.0, init=np.zeros((20, 3))).fit_transform(X)
    with pytest.raises(ValueError):
        TSNE(perplexity=5.0, init="pca").fit_transform(X)


def test_hdbscan_explicit_min_samples_must_be_below_n_samples():
    x = np.arange(8, dtype=float).reshape(4, 2)
    HDBSCAN(min_cluster_size=2, min_samples=3).fit(x)
    with pytest.raises(ValueError, match="min_samples"):
        HDBSCAN(min_cluster_size=2, min_samples=4).fit(x)
    labels = HDBSCAN(min_cluster_size=10).fit(x).labels_
    assert np.all(labels == -1)


def test_umap_overflowing_neighbour_distances_raise() -> None:
    """Finite rows whose Euclidean distances overflow raise, not a wrong graph."""
    big = np.outer(np.arange(1, 11), [1e200, -1e200])
    with pytest.raises(ValueError, match="outside the finite f64 range"):
        UMAP(n_neighbors=3, n_epochs=1).fit(big)


def _extreme_rate() -> tuple[np.ndarray, UMAP]:
    """raso-dp9: ordinary data, a finite but enormous learning rate."""
    i, j = np.meshgrid(np.arange(50), np.arange(3), indexing="ij")
    x = ((i * 7 + j * 3) % 31).astype(float)
    umap = UMAP(
        n_neighbors=5,
        init="random",
        random_state=0,
        n_epochs=10,
        spread=0.1,
        min_dist=0.0,
        learning_rate=np.finfo(float).max,
    )
    return x, umap


def test_umap_non_finite_embedding_raises() -> None:
    """Overflowing optimiser steps raise instead of returning inf or NaN."""
    x, umap = _extreme_rate()
    with pytest.raises(ValueError, match="outside the finite f64 range"):
        umap.fit(x)


def test_umap_non_finite_embedding_after_a_stop_raises() -> None:
    """A fit stopped early does not return a non-finite model either."""
    x, umap = _extreme_rate()

    def stop(p):
        return "stop" if p.phase == "optimization" and p.step >= 2 else None

    with pytest.raises(ValueError, match="outside the finite f64 range"):
        umap.fit(x, callback=stop)
