"""Dense dimensionality reduction estimators backed by pure Rust.

All classes accept NumPy-compatible dense input. Sparse matrices are not supported.
Only SVD, KernelPCA and Isomap support transforming unseen samples.
"""

from __future__ import annotations

import inspect

from . import _as_2d_f64
from ._raso import (
    _IsomapModel,
    _KernelModel,
    _pacmap_fit_transform,
    _spectral_fit_transform,
    _SvdModel,
)


class _Estimator:
    """The sklearn estimator protocol without a mandatory sklearn dependency."""

    def get_params(self, deep=True):
        return {
            name: getattr(self, name)
            for name in inspect.signature(type(self).__init__).parameters
            if name != "self"
        }

    def set_params(self, **params):
        valid = self.get_params()
        for name in params:
            if name not in valid:
                raise ValueError(
                    f"Unknown parameter {name!r} for {type(self).__name__}"
                )
        for name, value in params.items():
            setattr(self, name, value)
        return self

    def __sklearn_tags__(self):
        from sklearn.utils import Tags, TargetTags, TransformerTags

        return Tags(
            estimator_type=None,
            target_tags=TargetTags(required=False),
            transformer_tags=TransformerTags(),
        )

    def fit(self, X, y=None):
        self.fit_transform(X, y)
        return self

    def _input(self, X):
        arr = _as_2d_f64(X)
        return arr

    def _fitted(self):
        if not hasattr(self, "n_features_in_"):
            # Match sklearn's exception when sklearn is available; remain usable without it.
            try:
                from sklearn.exceptions import NotFittedError
            except ImportError:
                raise ValueError("Estimator is not fitted") from None
            raise NotFittedError("Estimator is not fitted")


class TruncatedSVD(_Estimator):
    """Exact dense uncentered SVD; explained variances use population variance.

    Unlike PCA this preserves the mean direction. This implementation forms a
    dense feature Gram matrix, so it is not a sparse text-matrix LSA backend.
    """

    def __init__(self, *, n_components=2):
        self.n_components = n_components

    def fit_transform(self, X, y=None):
        arr = self._input(X)
        model = _SvdModel(n_components=self.n_components)
        scores = model.fit_transform(arr)
        self._model = model
        self.components_ = model.components()
        self.singular_values_ = model.singular_values()
        self.explained_variance_ = model.explained_variance()
        self.explained_variance_ratio_ = model.explained_variance_ratio()
        self.n_features_in_ = arr.shape[1]
        return scores

    def transform(self, X):
        self._fitted()
        return self._model.transform(self._input(X))

    def inverse_transform(self, X):
        self._fitted()
        return self._model.inverse_transform(self._input(X))


class KernelPCA(_Estimator):
    """Centered kernel PCA with RBF, polynomial (``poly``), or cosine kernel.

    gamma=None uses 1/n_features. Requested zero eigenmodes are zero-filled.
    """

    def __init__(
        self, *, n_components=2, kernel="rbf", gamma=None, degree=3, coef0=1.0
    ):
        self.n_components = n_components
        self.kernel = kernel
        self.gamma = gamma
        self.degree = degree
        self.coef0 = coef0

    def fit_transform(self, X, y=None):
        arr = self._input(X)
        gamma = 1.0 / max(1, arr.shape[1]) if self.gamma is None else self.gamma
        model = _KernelModel(
            n_components=self.n_components,
            kernel=self.kernel,
            gamma=gamma,
            degree=self.degree,
            coef0=self.coef0,
        )
        scores = model.fit_transform(arr)
        self._model = model
        self.eigenvalues_ = model.eigenvalues()
        self.embedding_ = scores
        self.n_features_in_ = arr.shape[1]
        return scores

    def transform(self, X):
        self._fitted()
        return self._model.transform(self._input(X))


class SpectralEmbedding(_Estimator):
    """Laplacian Eigenmaps of a symmetrized kNN connectivity graph.

    n_neighbors counts nonself neighbors: scikit-learn's SpectralEmbedding
    counts the point itself, so its value is raso's plus one. Disconnected
    graphs raise ValueError;
    increase n_neighbors or embed connected components separately. No out-of-sample
    transform is defined, matching sklearn's SpectralEmbedding interface.
    """

    def __init__(self, *, n_components=2, n_neighbors=5):
        self.n_components = n_components
        self.n_neighbors = n_neighbors

    def fit_transform(self, X, y=None):
        arr = self._input(X)
        scores = _spectral_fit_transform(
            arr, n_components=self.n_components, n_neighbors=self.n_neighbors
        )
        self.embedding_ = scores
        self.n_features_in_ = arr.shape[1]
        return scores


class Isomap(_Estimator):
    """Exact kNN geodesic distances followed by classical MDS.

    n_neighbors excludes the point itself, with the same meaning as
    scikit-learn's Isomap (the same value gives the same graph).

    Disconnected graphs raise ValueError rather than adding artificial bridges.
    Dense all-pairs shortest paths and eigendecomposition require O(n²) memory.
    """

    def __init__(self, *, n_components=2, n_neighbors=5):
        self.n_components = n_components
        self.n_neighbors = n_neighbors

    def fit_transform(self, X, y=None):
        arr = self._input(X)
        model = _IsomapModel(
            n_components=self.n_components, n_neighbors=self.n_neighbors
        )
        scores = model.fit_transform(arr)
        self._model = model
        self.embedding_ = scores
        self.eigenvalues_ = model.eigenvalues()
        self.n_features_in_ = arr.shape[1]
        return scores

    def transform(self, X):
        self._fitted()
        return self._model.transform(self._input(X))


class PaCMAP(_Estimator):
    """Pairwise Controlled Manifold Approximation, preprocessed as pacmap 0.9.1.

    Uses exact locally scaled neighbors, mid-near and further pairs, and the
    original three-phase loss with Adam. n_iter is split in a 100:100:250 ratio
    (at least one iteration per phase). Small datasets rebalance pair counts as
    pacmap does.

    apply_pca : bool, default=True
        With more than 100 features, centre the columns and reduce them to 100
        dimensions by an exact truncated SVD before sampling pairs (pacmap's
        ``apply_pca``; pacmap uses a randomized float32 SVD). No effect with
        100 features or fewer.
    init : {"pca", "random"}, default="pca"
        "pca" starts from 0.01 times the first principal-component scores of
        the preprocessed data (the SVD scores when reduced), as pacmap's
        default; it falls back to "random" when there are fewer dimensions or
        samples than n_components. "random" draws N(0, 1e-4^2) coordinates
        from the seeded stream.

    Changed after raso 0.3.0: the defaults were previously no reduction and a
    random start; ``apply_pca=False, init="random"`` restores those choices.
    Results still differ from 0.3.0 where the new pair counts apply: they
    follow pacmap 0.9.1 (half-to-even rounding of ``n_neighbors * ratio`` and
    rebalancing for small n; with the defaults, every n from 3 to 34).
    """

    def __init__(
        self,
        *,
        n_components=2,
        n_neighbors=10,
        n_iter=450,
        learning_rate=1.0,
        mn_ratio=0.5,
        fp_ratio=2.0,
        random_state=0,
        apply_pca=True,
        init="pca",
    ):
        self.n_components = n_components
        self.n_neighbors = n_neighbors
        self.n_iter = n_iter
        self.learning_rate = learning_rate
        self.mn_ratio = mn_ratio
        self.fp_ratio = fp_ratio
        self.random_state = random_state
        self.apply_pca = apply_pca
        self.init = init

    def fit_transform(self, X, y=None):
        arr = self._input(X)
        scores = _pacmap_fit_transform(arr, **self.get_params())
        self.embedding_ = scores
        self.n_features_in_ = arr.shape[1]
        return scores
