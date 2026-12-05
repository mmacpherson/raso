"""Dense clustering estimators with the sklearn parameter and fitted-state protocol.

Fits are exact and run on the CPU. When random_state is None, KMeans uses seed 42
and GaussianMixture seed 0 (the Rust defaults).
DBSCAN and hierarchical clustering do not define out-of-sample prediction.
"""

from __future__ import annotations

import numbers
import warnings
from typing import TYPE_CHECKING, Literal, Self, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._dr import _Estimator
from ._input import fitted_value
from ._progress import ProgressCallback, fitting
from ._raso import (
    _AgglomerativeModel,
    _DbscanModel,
    _GaussianMixtureModel,
    _hdbscan_fit,
    _KMeansModel,
)

if TYPE_CHECKING:
    from sklearn.utils import Tags

_Metric = Literal["euclidean", "cosine", "manhattan"]
_Linkage = Literal["ward", "single", "average", "complete"]
_CovarianceType = Literal["full", "diag", "spherical", "tied"]
_SelectionMethod = Literal["eom", "leaf"]


class _ClusterEstimator(_Estimator):
    _estimator_type = "clusterer"
    labels_: NDArray[np.int32]

    def _input(self, X: ArrayLike) -> NDArray[np.float64]:
        if np.iscomplexobj(X):
            raise ValueError("Complex data is not supported")
        return super()._input(X)

    def _validate_counts(self, *names: str) -> None:
        for name in names:
            value = getattr(self, name)
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, numbers.Integral)
                or int(value) < 1
            ):
                raise ValueError(f"{name} must be a positive integer")
        value = getattr(self, "random_state", None)
        if value is not None and (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, numbers.Integral)
            or not 0 <= int(value) < 2**64
        ):
            raise ValueError("random_state must be an integer in [0, 2**64) or None")

    @staticmethod
    def _init_array(
        value: ArrayLike, name: str, ndim: int | None = None
    ) -> NDArray[np.float64]:
        """Convert an initial parameter to a contiguous float64 array.

        Shape checks beyond ``ndim`` are made in Rust.
        """
        if np.iscomplexobj(value):
            raise ValueError(f"Complex {name} is not supported")
        try:
            arr = np.ascontiguousarray(value, dtype=np.float64)
        except (TypeError, ValueError) as e:
            raise ValueError(f"{name} must be a numeric array") from e
        if ndim is not None and arr.ndim != ndim:
            raise ValueError(
                f"{name} must be {ndim}-dimensional, got {arr.ndim} dimensions"
            )
        return arr

    def __sklearn_tags__(self) -> Tags:
        """Describe the estimator to scikit-learn."""
        # scikit-learn is an optional dependency, needed only when it asks.
        from sklearn.utils import Tags, TargetTags  # noqa: PLC0415

        return Tags(estimator_type="clusterer", target_tags=TargetTags(required=False))

    def _fit(
        self, x: NDArray[np.float64], callback: ProgressCallback | None
    ) -> dict[str, object]:
        """Fit and return the new fitted attributes; implemented by each estimator."""
        raise NotImplementedError

    def fit(
        self,
        X: ArrayLike,
        y: object = None,
        *,
        callback: ProgressCallback | None = None,
    ) -> Self:
        """Cluster ``X``; ``y`` is ignored.

        ``callback`` is called with a :class:`raso.Progress` at each checkpoint
        of the fit; see :mod:`raso` for the contract.
        """
        with fitting(self, callback):
            self._publish(self._fit(self._input(X), callback))
        return self

    def fit_predict(
        self,
        X: ArrayLike,
        y: object = None,
        *,
        callback: ProgressCallback | None = None,
    ) -> NDArray[np.int32]:
        """Cluster ``X`` and return the labels, published with the fit."""
        with fitting(self, callback):
            fitted = self._fit(self._input(X), callback)
            labels = cast("NDArray[np.int32]", fitted["labels_"])
            self._publish(fitted)
        return labels


class KMeans(_ClusterEstimator):
    """Lloyd k-means with seeded k-means++ restarts and exact dense distances.

    init is "k-means++" or an array of shape (n_clusters, n_features) of starting
    centres. With an array, fit runs once and warns (as sklearn does) if n_init > 1.
    """

    cluster_centers_: NDArray[np.float64]
    inertia_: float
    n_iter_: int
    stopped_early_: bool
    _model: _KMeansModel

    def __init__(
        self,
        n_clusters: int = 8,
        *,
        init: str | ArrayLike = "k-means++",
        n_init: int = 10,
        max_iter: int = 300,
        tol: float = 1e-4,
        random_state: int | None = None,
    ) -> None:
        self.n_clusters = n_clusters
        self.init = init
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    def _fit(
        self, x: NDArray[np.float64], callback: ProgressCallback | None
    ) -> dict[str, object]:
        self._validate_counts("n_clusters", "n_init", "max_iter")
        centers = None
        if isinstance(self.init, str):
            if self.init != "k-means++":
                raise ValueError(
                    'init must be "k-means++" or an array of initial centres'
                )
        else:
            centers = self._init_array(self.init, "init", ndim=2)
            if self.n_init != 1:
                warnings.warn(
                    "Explicit initial center position passed: performing only one init "
                    f"in KMeans instead of n_init={self.n_init}.",
                    RuntimeWarning,
                    stacklevel=3,
                )
        m = _KMeansModel(
            self.n_clusters,
            self.n_init,
            self.max_iter,
            self.tol,
            self.random_state,
            centers,
        )
        m.fit(x, callback)
        labels = fitted_value(m.labels())
        centers_ = fitted_value(m.cluster_centers())
        inertia = fitted_value(m.inertia())
        n_iter = fitted_value(m.n_iter())
        stopped = fitted_value(m.stopped_early())
        return {
            "_model": m,
            "labels_": labels,
            "cluster_centers_": centers_,
            "inertia_": inertia,
            "n_iter_": n_iter,
            "stopped_early_": stopped,
            "n_features_in_": x.shape[1],
        }

    def predict(self, X: ArrayLike) -> NDArray[np.int32]:
        """Return the nearest centre of each row of ``X``."""
        self._fitted()
        return self._model.predict(self._input(X))

    def transform(self, X: ArrayLike) -> NDArray[np.float64]:
        """Return the distances of each row of ``X`` to the centres."""
        self._fitted()
        return self._model.transform(self._input(X))

    def fit_transform(
        self,
        X: ArrayLike,
        y: object = None,
        *,
        callback: ProgressCallback | None = None,
    ) -> NDArray[np.float64]:
        """Cluster ``X`` and return its distances to the centres.

        The distances come from the new model before it is published, so if
        computing them fails, nothing is committed.
        """
        with fitting(self, callback):
            x = self._input(X)
            fitted = self._fit(x, callback)
            distances = fitted["_model"].transform(x)  # ty: ignore[missing-attribute]
            self._publish(fitted)
        return distances

    def score(self, X: ArrayLike, y: object = None) -> float:
        """Return the negative inertia of ``X``."""
        return -float(np.square(self.transform(X).min(axis=1)).sum())


class DBSCAN(_ClusterEstimator):
    """Fixed-radius density clustering. The closed neighborhood includes self.

    min_samples includes the point itself, as in scikit-learn's DBSCAN (unlike
    HDBSCAN's min_samples, which excludes it). Under metric="cosine" a zero
    vector is at distance 1 from any nonzero vector and 0 from another zero
    vector.
    """

    core_sample_indices_: NDArray[np.uintp]
    components_: NDArray[np.float64]

    def __init__(
        self, eps: float = 0.5, *, min_samples: int = 5, metric: _Metric = "euclidean"
    ) -> None:
        self.eps = eps
        self.min_samples = min_samples
        self.metric = metric

    def _fit(
        self, x: NDArray[np.float64], callback: ProgressCallback | None
    ) -> dict[str, object]:
        self._validate_counts("min_samples")
        m = _DbscanModel(self.eps, self.min_samples, self.metric)
        m.fit(x, callback)
        labels = fitted_value(m.labels())
        core = fitted_value(m.core_sample_indices())
        components = x[core].copy()
        return {
            "labels_": labels,
            "core_sample_indices_": core,
            "components_": components,
            "n_features_in_": x.shape[1],
        }


class AgglomerativeClustering(_ClusterEstimator):
    """Exact full hierarchy; distances_ contains all n_samples-1 merge heights.

    Under metric="cosine" a zero vector is at distance 1 from any nonzero vector
    and 0 from another zero vector (scikit-learn rejects zero vectors).
    """

    children_: NDArray[np.uintp]
    distances_: NDArray[np.float64]
    n_clusters_: int
    n_leaves_: int
    n_connected_components_: int

    def __init__(
        self,
        n_clusters: int = 2,
        *,
        linkage: _Linkage = "ward",
        metric: _Metric = "euclidean",
    ) -> None:
        self.n_clusters = n_clusters
        self.linkage = linkage
        self.metric = metric

    def _fit(
        self, x: NDArray[np.float64], callback: ProgressCallback | None
    ) -> dict[str, object]:
        self._validate_counts("n_clusters")
        m = _AgglomerativeModel(self.n_clusters, self.linkage, self.metric)
        m.fit(x, callback)
        labels = fitted_value(m.labels())
        children = fitted_value(m.children())
        distances = fitted_value(m.distances())
        return {
            "labels_": labels,
            "children_": children,
            "distances_": distances,
            # Not np.unique: its first call imports numpy.ma, and a signal
            # during that import could leave NumPy half imported.
            "n_clusters_": len(set(labels.tolist())),
            "n_leaves_": len(x),
            "n_connected_components_": 1,
            "n_features_in_": x.shape[1],
        }


class GaussianMixture(_ClusterEstimator):
    """Gaussian EM with full, diagonal, spherical, or tied covariance matrices.

    weights_init, means_init and precisions_init follow sklearn: parameters left as
    None are estimated from each restart's k-means labelling, and supplied ones are
    reused by every restart. When all three are supplied the fit runs once.

    Each fresh EM restart uses scikit-learn 1.9.1's iteration ordering and
    convergence test, including when ``max_iter`` is reached. With matching
    initial parameters, well-conditioned fits agree numerically, including
    ``n_iter_`` and ``converged_``. Empty components, degenerate covariance
    arithmetic and the choice among restarts can differ.

    ``lower_bound_`` is the mean log likelihood of the returned parameters;
    scikit-learn reports the bound from the E step before the final M step.
    The two need not be within ``tol``. raso also ranks restarts by the
    likelihood of the returned parameters, scikit-learn by that preceding
    bound.

    With ``reg_covar=0`` a component that collapses onto a single point raises
    an error; a positive ``reg_covar`` is the remedy.
    """

    weights_: NDArray[np.float64]
    means_: NDArray[np.float64]
    covariances_: NDArray[np.float64]
    converged_: bool
    n_iter_: int
    lower_bound_: float
    stopped_early_: bool
    _model: _GaussianMixtureModel

    def __init__(
        self,
        n_components: int = 1,
        *,
        covariance_type: _CovarianceType = "full",
        reg_covar: float = 1e-6,
        max_iter: int = 100,
        tol: float = 1e-3,
        n_init: int = 1,
        random_state: int | None = None,
        weights_init: ArrayLike | None = None,
        means_init: ArrayLike | None = None,
        precisions_init: ArrayLike | None = None,
    ) -> None:
        self.n_components = n_components
        self.covariance_type = covariance_type
        self.reg_covar = reg_covar
        self.max_iter = max_iter
        self.tol = tol
        self.n_init = n_init
        self.random_state = random_state
        self.weights_init = weights_init
        self.means_init = means_init
        self.precisions_init = precisions_init

    def _fit(
        self, x: NDArray[np.float64], callback: ProgressCallback | None
    ) -> dict[str, object]:
        self._validate_counts("n_components", "n_init", "max_iter")
        weights = (
            None
            if self.weights_init is None
            else self._init_array(self.weights_init, "weights_init", ndim=1)
        )
        means = (
            None
            if self.means_init is None
            else self._init_array(self.means_init, "means_init", ndim=2)
        )
        precisions = (
            None
            if self.precisions_init is None
            else self._init_array(self.precisions_init, "precisions_init")
        )
        m = _GaussianMixtureModel(
            self.n_components,
            self.covariance_type,
            self.reg_covar,
            self.max_iter,
            self.tol,
            self.n_init,
            self.random_state,
            weights,
            means,
            precisions,
        )
        m.fit(x, callback)
        fitted = {
            "weights_": fitted_value(m.weights()),
            "means_": fitted_value(m.means()),
            "covariances_": fitted_value(m.covariances()),
            "converged_": m.converged(),
            "n_iter_": fitted_value(m.n_iter()),
            "lower_bound_": fitted_value(m.lower_bound()),
            "stopped_early_": fitted_value(m.stopped_early()),
            "labels_": m.predict(x),
        }
        return {**fitted, "_model": m, "n_features_in_": x.shape[1]}

    def predict(self, X: ArrayLike) -> NDArray[np.int32]:
        """Return the most probable component of each row of ``X``."""
        self._fitted()
        return self._model.predict(self._input(X))

    def predict_proba(self, X: ArrayLike) -> NDArray[np.float64]:
        """Return the component probabilities of each row of ``X``."""
        self._fitted()
        return self._model.predict_proba(self._input(X))

    def score_samples(self, X: ArrayLike) -> NDArray[np.float64]:
        """Return the log likelihood of each row of ``X``."""
        self._fitted()
        return self._model.score_samples(self._input(X))

    def score(self, X: ArrayLike, y: object = None) -> float:
        """Return the mean log likelihood of ``X``."""
        return float(self.score_samples(X).mean())

    def aic(self, X: ArrayLike) -> float:
        """Akaike information criterion on ``X``."""
        self._fitted()
        return self._model.aic(self._input(X))

    def bic(self, X: ArrayLike) -> float:
        """Bayesian information criterion on ``X``."""
        self._fitted()
        return self._model.bic(self._input(X))


class HDBSCAN(_ClusterEstimator):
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

    probabilities_: NDArray[np.float64]
    cluster_persistence_: NDArray[np.float64]

    def __init__(
        self,
        *,
        min_cluster_size: int = 5,
        min_samples: int | None = None,
        metric: _Metric = "euclidean",
        cluster_selection_epsilon: float = 0.0,
        cluster_selection_method: _SelectionMethod = "eom",
        allow_single_cluster: bool = False,
    ) -> None:
        self.min_cluster_size = min_cluster_size
        self.min_samples = min_samples
        self.metric = metric
        self.cluster_selection_epsilon = cluster_selection_epsilon
        self.cluster_selection_method = cluster_selection_method
        self.allow_single_cluster = allow_single_cluster

    def _fit(
        self, x: NDArray[np.float64], callback: ProgressCallback | None
    ) -> dict[str, object]:
        """Populate ``labels_``, ``probabilities_`` and ``cluster_persistence_``."""
        labels, probs, persistence = _hdbscan_fit(
            x,
            min_cluster_size=self.min_cluster_size,
            min_samples=self.min_samples,
            metric=self.metric,
            cluster_selection_epsilon=self.cluster_selection_epsilon,
            cluster_selection_method=self.cluster_selection_method,
            allow_single_cluster=self.allow_single_cluster,
            callback=callback,
        )
        return {
            "labels_": labels,
            "probabilities_": probs,
            "cluster_persistence_": persistence,
            "n_features_in_": x.shape[1],
        }
