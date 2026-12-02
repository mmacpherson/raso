"""Pure-Rust UMAP and HDBSCAN for Python (abi3 wheels)."""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._raso import _hdbscan_fit, _UmapModel

Metric = Literal["euclidean", "cosine", "manhattan"]
SelectionMethod = Literal["eom", "leaf"]


def _as_2d_f64(X: ArrayLike) -> NDArray[np.float64]:
    arr = np.ascontiguousarray(np.asarray(X, dtype=np.float64))
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2D array, got shape {arr.shape}")
    return arr


class UMAP:
    """UMAP dimensionality reduction (scikit-learn compatible API)."""

    def __init__(
        self,
        *,
        n_neighbors: int = 15,
        n_components: int = 2,
        min_dist: float = 0.1,
        spread: float = 1.0,
        metric: Metric = "euclidean",
        n_epochs: int | None = None,
        learning_rate: float = 1.0,
        negative_sample_rate: int = 5,
        random_state: int | None = None,
    ) -> None:
        self.n_neighbors = n_neighbors
        self.n_components = n_components
        self.min_dist = min_dist
        self.spread = spread
        self.metric = metric
        self.n_epochs = n_epochs
        self.learning_rate = learning_rate
        self.negative_sample_rate = negative_sample_rate
        self.random_state = random_state
        self._model = _UmapModel(
            n_neighbors=n_neighbors,
            n_components=n_components,
            min_dist=min_dist,
            spread=spread,
            metric=metric,
            n_epochs=n_epochs,
            learning_rate=learning_rate,
            negative_sample_rate=negative_sample_rate,
            random_state=random_state,
        )
        self.embedding_: NDArray[np.float64] | None = None

    def fit(self, X: ArrayLike) -> UMAP:
        """Fit the UMAP model to ``X``."""
        arr = _as_2d_f64(X)
        self._model.fit(arr)
        self.embedding_ = self._model.embedding()
        return self

    def fit_transform(self, X: ArrayLike) -> NDArray[np.float64]:
        """Fit the UMAP model to ``X`` and return the low-dimensional embedding."""
        arr = _as_2d_f64(X)
        emb: NDArray[np.float64] = self._model.fit_transform(arr)
        self.embedding_ = emb
        return emb

    def transform(self, X: ArrayLike) -> NDArray[np.float64]:
        """Project new points ``X`` into the fitted embedding space."""
        arr = _as_2d_f64(X)
        result: NDArray[np.float64] = self._model.transform(arr)
        return result


class HDBSCAN:
    """HDBSCAN density-based clustering (scikit-learn compatible API)."""

    def __init__(
        self,
        *,
        min_cluster_size: int = 5,
        min_samples: int | None = None,
        metric: Metric = "euclidean",
        cluster_selection_epsilon: float = 0.0,
        cluster_selection_method: SelectionMethod = "eom",
        allow_single_cluster: bool = False,
    ) -> None:
        self.min_cluster_size = min_cluster_size
        self.min_samples = min_samples
        self.metric = metric
        self.cluster_selection_epsilon = cluster_selection_epsilon
        self.cluster_selection_method = cluster_selection_method
        self.allow_single_cluster = allow_single_cluster
        self.labels_: NDArray[np.int32] | None = None
        self.probabilities_: NDArray[np.float64] | None = None
        self.cluster_persistence_: NDArray[np.float64] | None = None

    def fit(self, X: ArrayLike) -> HDBSCAN:
        """Fit HDBSCAN to ``X`` and populate ``labels_``, ``probabilities_``, and ``cluster_persistence_``."""
        arr = _as_2d_f64(X)
        labels, probs, persistence = _hdbscan_fit(
            arr,
            min_cluster_size=self.min_cluster_size,
            min_samples=self.min_samples,
            metric=self.metric,
            cluster_selection_epsilon=self.cluster_selection_epsilon,
            cluster_selection_method=self.cluster_selection_method,
            allow_single_cluster=self.allow_single_cluster,
        )
        self.labels_ = labels
        self.probabilities_ = probs
        self.cluster_persistence_ = persistence
        return self

    def fit_predict(self, X: ArrayLike) -> NDArray[np.int32]:
        """Fit HDBSCAN to ``X`` and return cluster labels (``-1`` for noise)."""
        self.fit(X)
        assert self.labels_ is not None
        return self.labels_


__all__ = ["HDBSCAN", "UMAP"]
