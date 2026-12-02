"""Tests for the raso Python bindings."""

import numpy as np
import pytest

from raso import HDBSCAN, UMAP


def _make_blobs(n_per: int = 30, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    c0 = rng.normal(loc=[0.0, 0.0, 0.0], scale=0.3, size=(n_per, 3))
    c1 = rng.normal(loc=[10.0, 10.0, 10.0], scale=0.3, size=(n_per, 3))
    return np.vstack([c0, c1])


def test_umap_fit_transform_and_transform():
    X = _make_blobs(25, seed=42).astype(np.float32)  # float32 inputs should auto-convert
    model = UMAP(n_neighbors=8, n_components=2, min_dist=0.1, random_state=42)
    emb = model.fit_transform(X)

    assert emb.shape == (50, 2)
    assert emb.dtype == np.float64
    assert np.all(np.isfinite(emb))
    assert model.embedding_ is not None
    np.testing.assert_array_equal(model.embedding_, emb)

    # Determinism with same seed
    emb2 = UMAP(n_neighbors=8, n_components=2, min_dist=0.1, random_state=42).fit_transform(X)
    np.testing.assert_array_equal(emb, emb2)

    # Out-of-sample transform
    X_new = _make_blobs(5, seed=99)
    proj = model.transform(X_new)
    assert proj.shape == (10, 2)
    assert np.all(np.isfinite(proj))


def test_umap_validation_errors():
    X = _make_blobs(10)
    with pytest.raises(ValueError, match="n_neighbors"):
        UMAP(n_neighbors=0).fit_transform(X)
    with pytest.raises(ValueError, match="unknown metric"):
        UMAP(metric="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="2D array"):
        UMAP().fit_transform(np.array([1.0, 2.0, 3.0]))


def test_hdbscan_fit_predict_and_attributes():
    X = _make_blobs(25, seed=7)
    clusterer = HDBSCAN(min_cluster_size=5, metric="euclidean", cluster_selection_method="eom")
    labels = clusterer.fit_predict(X)

    assert labels.shape == (50,)
    assert labels.dtype == np.int32
    unique = {int(l) for l in labels if l >= 0}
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
        HDBSCAN(cluster_selection_method="bad").fit(X)  # type: ignore[arg-type]
