"""Pure-Rust dimensionality reduction and clustering for Python (abi3 wheels)."""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._cluster import DBSCAN, AgglomerativeClustering, GaussianMixture, KMeans
from ._dr import Isomap, KernelPCA, PaCMAP, SpectralEmbedding, TruncatedSVD
from ._input import as_2d_f64 as _as_2d_f64
from ._raso import (
    _hdbscan_fit,
    _mds_fit_transform,
    _PcaModel,
    _PpcaModel,
    _tsne_fit_transform,
    _UmapModel,
)

Metric = Literal["euclidean", "cosine", "manhattan"]
SelectionMethod = Literal["eom", "leaf"]


class PCA:
    """Exact centered PCA (scikit-learn compatible API)."""

    def __init__(self, *, n_components: int = 2) -> None:
        self.n_components = n_components
        self._model = _PcaModel(n_components=n_components)
        self.components_: NDArray[np.float64] | None = None
        self.mean_: NDArray[np.float64] | None = None
        self.explained_variance_: NDArray[np.float64] | None = None
        self.explained_variance_ratio_: NDArray[np.float64] | None = None

    def _sync(self) -> None:
        self.components_ = self._model.components()
        self.mean_ = self._model.mean()
        self.explained_variance_ = self._model.explained_variance()
        self.explained_variance_ratio_ = self._model.explained_variance_ratio()

    def fit(self, X: ArrayLike) -> PCA:
        """Fit the model to ``X``."""
        self._model.fit(_as_2d_f64(X))
        self._sync()
        return self

    def fit_transform(self, X: ArrayLike) -> NDArray[np.float64]:
        """Fit to ``X`` and return the low-dimensional result."""
        scores: NDArray[np.float64] = self._model.fit_transform(_as_2d_f64(X))
        self._sync()
        return scores

    def transform(self, X: ArrayLike) -> NDArray[np.float64]:
        """Project ``X`` with the fitted model."""
        result: NDArray[np.float64] = self._model.transform(_as_2d_f64(X))
        return result

    def inverse_transform(self, X: ArrayLike) -> NDArray[np.float64]:
        """Reconstruct observations from scores ``X``."""
        result: NDArray[np.float64] = self._model.inverse_transform(_as_2d_f64(X))
        return result


class PPCA:
    """Probabilistic PCA (Tipping & Bishop 1999), scikit-learn compatible API.

    Fits the closed-form maximum-likelihood solution. Covariance and noise use
    divisor ``n`` (maximum likelihood), whereas ``PCA`` uses ``n - 1``, as do
    scikit-learn's PCA and MultivariateStats.jl's PPCA. ``transform`` returns
    posterior latent means; ``inverse_transform`` is the optimal
    reconstruction, so a round trip equals PCA's projection onto the principal
    subspace; ``observation_mean`` is the generative mapping ``z @ components_
    + mean_``, which shrinks toward the mean. ``max_iter`` and ``tol`` are
    validated but only used by the EM solver, which this binding does not
    select.
    """

    def __init__(
        self,
        *,
        n_components: int = 2,
        max_iter: int = 500,
        tol: float = 1e-6,
        random_state: int = 0,
    ) -> None:
        self.n_components = n_components
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self._model = _PpcaModel(
            n_components=n_components,
            max_iter=max_iter,
            tol=tol,
            random_state=random_state,
        )
        self.components_: NDArray[np.float64] | None = None
        self.mean_: NDArray[np.float64] | None = None
        self.noise_variance_: float | None = None

    def _sync(self) -> None:
        self.components_ = self._model.components()
        self.mean_ = self._model.mean()
        self.noise_variance_ = self._model.noise_variance()

    def fit(self, X: ArrayLike) -> PPCA:
        """Fit the model to ``X``."""
        self._model.fit(_as_2d_f64(X))
        self._sync()
        return self

    def fit_transform(self, X: ArrayLike) -> NDArray[np.float64]:
        """Fit to ``X`` and return the low-dimensional result."""
        latent: NDArray[np.float64] = self._model.fit_transform(_as_2d_f64(X))
        self._sync()
        return latent

    def transform(self, X: ArrayLike) -> NDArray[np.float64]:
        """Project ``X`` with the fitted model."""
        result: NDArray[np.float64] = self._model.transform(_as_2d_f64(X))
        return result

    def inverse_transform(self, X: ArrayLike) -> NDArray[np.float64]:
        """Reconstruct observations from scores ``X``."""
        result: NDArray[np.float64] = self._model.inverse_transform(_as_2d_f64(X))
        return result

    def observation_mean(self, Z: ArrayLike) -> NDArray[np.float64]:
        """Mean of the model's observation distribution at latent points Z."""
        result: NDArray[np.float64] = self._model.observation_mean(_as_2d_f64(Z))
        return result


class MDS:
    """Classical multidimensional scaling."""

    def __init__(
        self,
        *,
        n_components: int = 2,
        dissimilarity: Literal["euclidean", "precomputed"] = "euclidean",
    ) -> None:
        self.n_components = n_components
        self.dissimilarity = dissimilarity
        self.embedding_: NDArray[np.float64] | None = None
        self.eigenvalues_: NDArray[np.float64] | None = None

    def fit_transform(self, X: ArrayLike) -> NDArray[np.float64]:
        """Fit to ``X`` and return the low-dimensional result."""
        if self.dissimilarity not in ("euclidean", "precomputed"):
            raise ValueError(
                f"unknown dissimilarity {self.dissimilarity!r} "
                "(expected 'euclidean' or 'precomputed')"
            )
        emb, evals = _mds_fit_transform(
            _as_2d_f64(X),
            n_components=self.n_components,
            precomputed=self.dissimilarity == "precomputed",
        )
        self.embedding_ = emb
        self.eigenvalues_ = evals
        return emb


class TSNE:
    """Exact t-SNE (van der Maaten & Hinton, 2008).

    ``early_exaggeration_iter`` (default 250, as in scikit-learn) is the length
    of the early-exaggeration phase; if ``n_iter`` is at or below it, every
    iteration is exaggerated. scikit-learn rejects ``max_iter < 250``.

    ``init`` is ``"random"`` (default: Gaussian start with standard deviation
    1e-4, seeded by ``random_state``) or an array of shape
    ``(n_samples, n_components)`` used as given; with an array,
    ``random_state`` has no effect.

    Difference from scikit-learn: momentum and adaptive gains carry over from
    the early-exaggeration phase into the main phase, as in van der Maaten's
    reference implementations and openTSNE; scikit-learn resets them. The
    trajectory just after exaggeration therefore differs from scikit-learn's;
    final results agree within seed-to-seed variation.

    Under ``metric="cosine"`` a zero vector is at distance 1 from any nonzero
    vector and 0 from another zero vector.
    """

    def __init__(
        self,
        *,
        n_components: int = 2,
        perplexity: float = 30.0,
        learning_rate: float = 200.0,
        n_iter: int = 1000,
        early_exaggeration: float = 12.0,
        early_exaggeration_iter: int = 250,
        metric: Metric = "euclidean",
        random_state: int | None = None,
        init: str | ArrayLike = "random",
    ) -> None:
        self.n_components = n_components
        self.perplexity = perplexity
        self.learning_rate = learning_rate
        self.n_iter = n_iter
        self.early_exaggeration = early_exaggeration
        self.early_exaggeration_iter = early_exaggeration_iter
        self.init = init
        self.metric = metric
        self.random_state = random_state
        self.embedding_: NDArray[np.float64] | None = None
        self.kl_divergence_: float | None = None

    def fit_transform(self, X: ArrayLike) -> NDArray[np.float64]:
        """Fit to ``X`` and return the low-dimensional result."""
        if isinstance(self.init, str):
            if self.init != "random":
                raise ValueError(
                    f"init must be 'random' or an array, got {self.init!r}"
                )
            init = None
        else:
            init = _as_2d_f64(self.init)
        emb, kl = _tsne_fit_transform(
            _as_2d_f64(X),
            n_components=self.n_components,
            perplexity=self.perplexity,
            learning_rate=self.learning_rate,
            n_iter=self.n_iter,
            early_exaggeration=self.early_exaggeration,
            early_exaggeration_iter=self.early_exaggeration_iter,
            metric=self.metric,
            random_state=self.random_state,
            init=init,
        )
        self.embedding_ = emb
        self.kl_divergence_ = kl
        return emb


class UMAP:
    """UMAP dimensionality reduction (scikit-learn compatible API).

    Under ``metric="cosine"`` a zero vector is at distance 1 from any nonzero
    vector and 0 from another zero vector.

    ``n_neighbors`` must be less than the number of samples; raso raises
    ``ValueError`` where umap-learn warns and truncates it to
    ``n_samples - 1``.

    The embedding starts from umap-learn's spectral layout. After fitting,
    ``init_used_`` is ``"spectral"``, or ``"random"`` if that layout fell back
    to uniform random coordinates because an eigensolver failed or did not
    converge (for the whole graph, a component large enough to need one, or
    the component centroids) or the whole graph has fewer than
    ``n_components + 1`` points. Components of a disconnected graph too small
    for a spectral layout (fewer than ``2 * n_components`` points) are always
    placed at random around their centre, as in umap-learn; that does not
    change ``init_used_``.
    """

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
        self.init_used_: str | None = None

    def fit(self, X: ArrayLike) -> UMAP:
        """Fit the UMAP model to ``X``."""
        arr = _as_2d_f64(X)
        self._model.fit(arr)
        self.embedding_ = self._model.embedding()
        self.init_used_ = self._model.init_used()
        return self

    def fit_transform(self, X: ArrayLike) -> NDArray[np.float64]:
        """Fit the UMAP model to ``X`` and return the low-dimensional embedding."""
        arr = _as_2d_f64(X)
        emb: NDArray[np.float64] = self._model.fit_transform(arr)
        self.embedding_ = emb
        self.init_used_ = self._model.init_used()
        return emb

    def transform(self, X: ArrayLike) -> NDArray[np.float64]:
        """Project new points ``X`` into the fitted embedding space."""
        arr = _as_2d_f64(X)
        result: NDArray[np.float64] = self._model.transform(arr)
        return result


class HDBSCAN:
    """HDBSCAN density-based clustering (scikit-learn compatible API).

    ``min_samples`` excludes the point itself, as in the ``hdbscan`` package;
    scikit-learn's ``HDBSCAN`` counts the point, so its value is raso's plus one.
    An explicit ``min_samples`` must be less than the number of samples
    (``hdbscan`` clamps it; raso raises ``ValueError``). When it is left as
    ``None`` the default, ``min_cluster_size``, is clamped to ``n_samples - 1``.
    Under ``metric="cosine"`` a zero vector is at distance 1 from any nonzero
    vector and 0 from another zero vector.

    On exactly tied mutual-reachability distances the spanning tree follows
    raso's deterministic insertion order, which can differ from ``hdbscan``'s.
    Like ``hdbscan`` 0.8.44, raso removes tied edges one at a time rather than
    together as the HDBSCAN* definition does, so results on tied data depend
    on input row order and may place in a cluster a few points the definition
    leaves as noise (never the reverse).

    Differences from ``hdbscan`` 0.8.44, all deliberate:

    - EOM: an exact stability tie keeps the parent in both, but raso sums in
      float64 and ``hdbscan`` in float32, so a near tie that float32 rounding
      makes exact keeps the parent there and selects the children here.
    - Leaf selection with ``allow_single_cluster`` and no child clusters: raso
      returns the single root cluster; ``hdbscan`` labels every point noise.
    - Fewer points than ``min_cluster_size`` (EOM, ``allow_single_cluster``):
      raso labels every point noise; ``hdbscan`` returns one cluster.
    - ``cluster_selection_epsilon`` exactly equal to a birth distance: raso
      stops merging at a cluster born exactly at epsilon; ``hdbscan`` merges
      past it into its parent.
    - ``cluster_persistence_`` is clamped to [0, 1] and is 0.0 for a cluster
      left with no points; ``hdbscan`` can exceed 1 and reports 1.0 there. For
      a cluster promoted by ``cluster_selection_epsilon`` it is that cluster's
      own stability; under EOM ``hdbscan`` reports its children's propagated
      stability instead.
    """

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
        """Fit HDBSCAN to ``X``.

        Populates ``labels_``, ``probabilities_`` and ``cluster_persistence_``.
        """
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


__all__ = [
    "DBSCAN",
    "HDBSCAN",
    "MDS",
    "PCA",
    "PPCA",
    "TSNE",
    "UMAP",
    "AgglomerativeClustering",
    "GaussianMixture",
    "Isomap",
    "KMeans",
    "KernelPCA",
    "PaCMAP",
    "SpectralEmbedding",
    "TruncatedSVD",
]
