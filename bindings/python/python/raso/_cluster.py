"""Dense clustering estimators with the sklearn parameter and fitted-state protocol.

Fits are exact and run on the CPU. Seeds default to 42 when random_state is None.
DBSCAN and hierarchical clustering do not define out-of-sample prediction.
"""

from __future__ import annotations

import numbers
import warnings
from typing import TYPE_CHECKING, Literal, Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._dr import _Estimator
from ._input import fitted_value
from ._raso import (
    _AgglomerativeModel,
    _DbscanModel,
    _GaussianMixtureModel,
    _KMeansModel,
)

if TYPE_CHECKING:
    from sklearn.utils import Tags

_Metric = Literal["euclidean", "cosine", "manhattan"]
_Linkage = Literal["ward", "single", "average", "complete"]
_CovarianceType = Literal["full", "diag", "spherical", "tied"]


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

    def fit(self, X: ArrayLike, y: object = None) -> Self:
        """Cluster ``X``; implemented by each estimator."""
        raise NotImplementedError

    def fit_predict(self, X: ArrayLike, y: object = None) -> NDArray[np.int32]:
        """Cluster ``X`` and return the labels."""
        self.fit(X, y)
        return self.labels_


class KMeans(_ClusterEstimator):
    """Lloyd k-means with seeded k-means++ restarts and exact dense distances.

    init is "k-means++" or an array of shape (n_clusters, n_features) of starting
    centres. With an array, fit runs once and warns (as sklearn does) if n_init > 1.
    """

    cluster_centers_: NDArray[np.float64]
    inertia_: float
    n_iter_: int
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

    def fit(self, X: ArrayLike, y: object = None) -> Self:
        """Cluster ``X``; ``y`` is ignored."""
        x = self._input(X)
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
                    stacklevel=2,
                )
        m = _KMeansModel(
            self.n_clusters,
            self.n_init,
            self.max_iter,
            self.tol,
            self.random_state,
            centers,
        )
        m.fit(x)
        self._model = m
        self.labels_ = fitted_value(m.labels())
        self.cluster_centers_ = fitted_value(m.cluster_centers())
        self.inertia_ = fitted_value(m.inertia())
        self.n_iter_ = fitted_value(m.n_iter())
        self.n_features_in_ = x.shape[1]
        return self

    def predict(self, X: ArrayLike) -> NDArray[np.int32]:
        """Return the nearest centre of each row of ``X``."""
        self._fitted()
        return self._model.predict(self._input(X))

    def transform(self, X: ArrayLike) -> NDArray[np.float64]:
        """Return the distances of each row of ``X`` to the centres."""
        self._fitted()
        return self._model.transform(self._input(X))

    def fit_transform(self, X: ArrayLike, y: object = None) -> NDArray[np.float64]:
        """Cluster ``X`` and return its distances to the centres."""
        return self.fit(X, y).transform(X)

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

    def fit(self, X: ArrayLike, y: object = None) -> Self:
        """Cluster ``X``; ``y`` is ignored."""
        x = self._input(X)
        self._validate_counts("min_samples")
        m = _DbscanModel(self.eps, self.min_samples, self.metric)
        m.fit(x)
        self.labels_ = fitted_value(m.labels())
        self.core_sample_indices_ = fitted_value(m.core_sample_indices())
        self.components_ = x[self.core_sample_indices_].copy()
        self.n_features_in_ = x.shape[1]
        return self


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

    def fit(self, X: ArrayLike, y: object = None) -> Self:
        """Cluster ``X``; ``y`` is ignored."""
        x = self._input(X)
        self._validate_counts("n_clusters")
        m = _AgglomerativeModel(self.n_clusters, self.linkage, self.metric)
        m.fit(x)
        self.labels_ = fitted_value(m.labels())
        self.children_ = fitted_value(m.children())
        self.distances_ = fitted_value(m.distances())
        self.n_clusters_ = len(np.unique(self.labels_))
        self.n_leaves_ = len(x)
        self.n_connected_components_ = 1
        self.n_features_in_ = x.shape[1]
        return self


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

    def fit(self, X: ArrayLike, y: object = None) -> Self:
        """Cluster ``X``; ``y`` is ignored."""
        x = self._input(X)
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
        m.fit(x)
        self._model = m
        self.weights_ = fitted_value(m.weights())
        self.means_ = fitted_value(m.means())
        self.covariances_ = fitted_value(m.covariances())
        self.converged_ = m.converged()
        self.n_iter_ = fitted_value(m.n_iter())
        self.lower_bound_ = fitted_value(m.lower_bound())
        self.labels_ = m.predict(x)
        self.n_features_in_ = x.shape[1]
        return self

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
