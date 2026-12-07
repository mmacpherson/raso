"""Dense dimensionality reduction estimators backed by pure Rust.

All classes accept NumPy-compatible dense input. Sparse matrices are not supported.
PCA, PPCA, TruncatedSVD, KernelPCA, Isomap and UMAP transform unseen samples.
"""

from __future__ import annotations

import contextlib
import inspect
from typing import TYPE_CHECKING, Any, Literal, Self, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._input import as_2d_f64, fitted_value
from ._progress import ProgressCallback, fitting
from ._raso import (
    _IsomapModel,
    _KernelModel,
    _mds_fit_transform,
    _pacmap_fit_transform,
    _PcaModel,
    _PpcaModel,
    _spectral_fit_transform,
    _SvdModel,
    _tsne_fit_transform,
    _UmapModel,
)

Metric = Literal["euclidean", "cosine", "manhattan"]

if TYPE_CHECKING:
    from sklearn.utils import Tags


_MISSING = object()


def _data_descriptors(cls: type, fitted: dict[str, object]) -> list[str]:
    """Return the fitted names that ``cls`` defines as data descriptors.

    Python's own rule: the first class in the MRO that defines the name
    decides, and a data descriptor is one whose type has ``__set__`` or
    ``__delete__`` (a slot, a property).
    """
    found = []
    for name in fitted:
        for klass in cls.__mro__:
            attribute = vars(klass).get(name, _MISSING)
            if attribute is _MISSING:
                continue
            kind = type(attribute)
            if hasattr(kind, "__set__") or hasattr(kind, "__delete__"):
                found.append(name)
            break
    return found


def _set_one_by_one(
    obj: object, values: dict[str, object], done: list[tuple[str, object]]
) -> None:
    """Set ``values`` through ``setattr``, in order.

    Each name is recorded in ``done`` with the value it held *before* its
    setter runs, so a setter that stores and then raises, or a signal that
    lands just after it, is still rolled back. ``done`` also holds every
    replaced value until publication is complete.
    """
    for name, value in values.items():
        try:
            previous = getattr(obj, name)
        except Exception:
            previous = _MISSING
        done.append((name, previous))
        setattr(obj, name, value)


def _restore(obj: object, done: list[tuple[str, object]], error: BaseException) -> None:
    """Put back every name in ``done``, last first, through ``setattr``.

    Best effort: a restore that raises does not stop the others; each such
    failure is attached to ``error``, the publication's own error, as a note.
    """
    for name, previous in reversed(done):
        try:
            if previous is _MISSING:
                if hasattr(obj, name):
                    delattr(obj, name)
            else:
                setattr(obj, name, previous)
        except Exception as failure:  # keep restoring the rest
            _note(error, name, failure)


def _note(error: BaseException, name: str, failure: Exception) -> None:
    """Attach a failed restore to ``error``, if that can be done at all.

    Diagnostics are best effort too: a failure whose message cannot be
    shown, or an error that refuses notes, never stops the remaining
    restores and never replaces ``error``.
    """
    kind = type(failure).__name__
    try:
        detail = f"{kind}: {failure}"
    except Exception:  # a __str__ that raises
        detail = f"{kind} (its message could not be shown)"
    # An error that refuses notes keeps its own message.
    with contextlib.suppress(Exception):
        error.add_note(
            f"raso: restoring {name!r} after the failed publication also failed: "
            f"{detail}"
        )


def _changing(state: dict[str, object], plain: dict[str, object]) -> list[str]:
    """Return the names that updating ``state`` with ``plain`` would change.

    A function of its own, not a comprehension inside ``_publish``'s ``try``:
    Sonnet found that on CPython 3.14 and 3.15 an exception raised by a signal
    handler at the backward jump of a loop or inlined comprehension written
    directly inside a ``try`` is not caught by that ``try`` (3.11 catches it),
    while the same loop in a called function is. This is CPython issue
    130279 (https://github.com/python/cpython/issues/130279): the loop's
    backward jump can sit outside the ``try``'s exception-table range.
    """
    return [k for k in plain if state.get(k, _MISSING) is not plain[k]]


class _Estimator:
    """The sklearn estimator protocol without a mandatory sklearn dependency."""

    n_features_in_: int

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """Return the constructor parameters; ``deep`` has no nested estimators."""
        return {
            name: getattr(self, name)
            for name in inspect.signature(type(self).__init__).parameters
            if name != "self"
        }

    def set_params(self, **params: Any) -> Self:
        """Set constructor parameters by name."""
        valid = self.get_params()
        for name in params:
            if name not in valid:
                raise ValueError(
                    f"Unknown parameter {name!r} for {type(self).__name__}"
                )
        for name, value in params.items():
            setattr(self, name, value)
        return self

    def _input(self, X: ArrayLike) -> NDArray[np.float64]:
        return as_2d_f64(X)

    def _publish(self, fitted: dict[str, object]) -> None:
        """Commit a fit's attributes; always a fit's last step.

        For an ordinary estimator every fitted attribute lives in the
        instance dict and is published by one ``dict.update``, while this
        method holds a reference to every value it replaces: no old value is
        destroyed during the update, so a finaliser (``__del__``) of one runs
        only afterwards, when the estimator is entirely new. At every point
        where Python code can run in the fitting thread, the estimator is all
        old or all new.

        A subclass's own hooks are honoured: a fitted name that resolves to a
        data descriptor on the class (a slot, a property) goes through its
        setter, and if the class overrides ``__setattr__``, every fitted name
        goes through ``setattr``. Those run one at a time, before the dict
        update. If anything raises (a setter, or a signal) before the dict
        update has happened, every name already attempted is restored through
        the same setters and the error propagates: the estimator is all old.
        Once the dict update has happened, the fit is committed. Restoration
        is best effort; see ``_restore``.
        """
        if type(self).__setattr__ is not object.__setattr__:
            own = list(fitted)
        else:
            own = _data_descriptors(type(self), fitted)
        plain = {k: v for k, v in fitted.items() if k not in own}
        state = getattr(self, "__dict__", None)
        if plain and state is None:
            # Refuse before any setter runs, so nothing has changed.
            name = next(iter(plain))
            msg = f"{type(self).__name__!r} object has no __dict__ to hold {name!r}"
            raise AttributeError(msg)
        # The commit point is the dict update, judged by the names it will
        # change, listed after the setters (one of them may have written into
        # the dict) and just before it: before the update at least one still
        # holds its old value, after it all hold their new ones. If it changes
        # none (every value already there, as a small int, None or a reused
        # array can be), the dict is the same either way, and rolling back is
        # always consistent.
        changing: list[str] = []
        hooked = {k: fitted[k] for k in own}
        # Hold every replaced value until publication is complete, so that no
        # finaliser can run part way through it and see a mix. ``done`` holds
        # those replaced through setters.
        replaced: list[object] = []
        done: list[tuple[str, object]] = []
        try:
            if own:
                _set_one_by_one(self, hooked, done)
            if plain and state is not None:
                changing = _changing(state, plain)
                replaced.extend(state[k] for k in plain if k in state)
                state.update(plain)
        except BaseException as error:
            # Committed once the dict holds every new value it was to change;
            # otherwise undo the setters.
            updated = (
                bool(changing)
                and state is not None
                and all(state.get(k, _MISSING) is plain[k] for k in changing)
            )
            if not updated:
                _restore(self, done, error)
            raise
        # Finalisers of replaced values run here, when publication is complete.
        del replaced, done

    def _fitted(self) -> None:
        # With scikit-learn installed this raises its NotFittedError, which
        # subclasses ValueError and AttributeError; without it, ValueError.
        if not hasattr(self, "n_features_in_"):
            # Match sklearn's exception when sklearn is available; remain usable
            # without it.
            try:
                from sklearn.exceptions import NotFittedError  # noqa: PLC0415 optional
            except ImportError:
                raise ValueError("Estimator is not fitted") from None
            raise NotFittedError("Estimator is not fitted")


class _Transformer(_Estimator):
    """A transformer: a fit is a transaction that publishes at its end.

    ``fit`` computes the new fitted attributes and publishes them in one
    step. ``fit_transform`` also computes its result from the new model
    before publishing, so if anything fails before then, nothing is committed.
    ``callback`` is called with a :class:`raso.Progress` at each checkpoint
    of the fit; see :mod:`raso` for the contract.
    """

    def _fit(
        self, arr: NDArray[np.float64], callback: ProgressCallback | None
    ) -> dict[str, object]:
        """Fit and return the new fitted attributes; implemented by each estimator."""
        raise NotImplementedError

    def _fitted_output(
        self, arr: NDArray[np.float64], fitted: dict[str, object]
    ) -> NDArray[np.float64]:
        """``fit_transform``'s result, from the new, not yet published fit."""
        return cast("NDArray[np.float64]", fitted["embedding_"])

    def fit(
        self,
        X: ArrayLike,
        y: object = None,
        *,
        callback: ProgressCallback | None = None,
    ) -> Self:
        """Fit to ``X``; ``y`` is ignored."""
        with fitting(self, callback):
            self._publish(self._fit(self._input(X), callback))
        return self

    def fit_transform(
        self,
        X: ArrayLike,
        y: object = None,
        *,
        callback: ProgressCallback | None = None,
    ) -> NDArray[np.float64]:
        """Fit to ``X`` and return the result for ``X``; ``y`` is ignored."""
        with fitting(self, callback):
            arr = self._input(X)
            fitted = self._fit(arr, callback)
            out = self._fitted_output(arr, fitted)
            self._publish(fitted)
        return out

    def __sklearn_tags__(self) -> Tags:
        """Describe the estimator to scikit-learn."""
        # scikit-learn is an optional dependency, needed only when it asks.
        from sklearn.utils import Tags, TargetTags, TransformerTags  # noqa: PLC0415

        return Tags(
            estimator_type=None,
            target_tags=TargetTags(required=False),
            transformer_tags=TransformerTags(),
        )


class TruncatedSVD(_Transformer):
    """Dense uncentered SVD; explained variances use population variance.

    Unlike PCA this preserves the mean direction. This implementation forms a
    dense feature Gram matrix, so it is not a sparse text-matrix LSA backend.

    Notes
    -----
    Accuracy: the solver forms the Gram matrix ``XᵀX`` of the uncentered data
    and diagonalizes it. Its eigenvalues are the squared singular values, so
    this squares the condition number of the data, and can introduce eigenvalue
    errors on the scale of machine precision (2.2e-16) times the largest
    eigenvalue, with constants that depend on the data and its dimensions.
    Singular values near or below about 1e-8 of the largest may lose all
    relative accuracy, be reported as zero or be dominated by roundoff, and
    their axes can be wrong. A large mean can dominate the uncentered Gram
    spectrum without contributing to centered score variance.

    ``explained_variance_`` is the centered variance of the scores on the fitted
    axes, recomputed after the fit. It is not a Gram eigenvalue, need not be in
    descending order, and can be affected by errors in the fitted axes. Center
    the data or use PCA when a large mean is the cause, standardize or rescale
    the features when their scales differ, and use an SVD of the data matrix
    when trailing components matter (``numpy.linalg.svd`` or LAPACK). PPCA's
    closed form takes the same covariance or Gram approach.
    """

    components_: NDArray[np.float64]
    singular_values_: NDArray[np.float64]
    explained_variance_: NDArray[np.float64]
    explained_variance_ratio_: NDArray[np.float64]
    _model: _SvdModel

    def __init__(self, *, n_components: int = 2) -> None:
        self.n_components = n_components

    def _fit(
        self, arr: NDArray[np.float64], callback: ProgressCallback | None
    ) -> dict[str, object]:
        model = _SvdModel(n_components=self.n_components)
        model.fit(arr, callback)
        components = fitted_value(model.components())
        singular_values = fitted_value(model.singular_values())
        explained_variance = fitted_value(model.explained_variance())
        ratio = fitted_value(model.explained_variance_ratio())
        return {
            "_model": model,
            "components_": components,
            "singular_values_": singular_values,
            "explained_variance_": explained_variance,
            "explained_variance_ratio_": ratio,
            "n_features_in_": arr.shape[1],
        }

    def _fitted_output(
        self, arr: NDArray[np.float64], fitted: dict[str, object]
    ) -> NDArray[np.float64]:
        return fitted["_model"].transform(arr)  # ty: ignore[missing-attribute]

    def transform(self, X: ArrayLike) -> NDArray[np.float64]:
        """Project ``X`` with the fitted model."""
        self._fitted()
        return self._model.transform(self._input(X))

    def inverse_transform(self, X: ArrayLike) -> NDArray[np.float64]:
        """Map scores ``X`` back to the input space."""
        self._fitted()
        return self._model.inverse_transform(self._input(X))


class KernelPCA(_Transformer):
    """Centered kernel PCA with RBF, polynomial (``poly``), or cosine kernel.

    gamma=None uses 1/n_features. Requested zero eigenmodes are zero-filled.
    """

    eigenvalues_: NDArray[np.float64]
    embedding_: NDArray[np.float64]
    _model: _KernelModel

    def __init__(
        self,
        *,
        n_components: int = 2,
        kernel: Literal["rbf", "poly", "cosine"] = "rbf",
        gamma: float | None = None,
        degree: int = 3,
        coef0: float = 1.0,
    ) -> None:
        self.n_components = n_components
        self.kernel = kernel
        self.gamma = gamma
        self.degree = degree
        self.coef0 = coef0

    def _fit(
        self, arr: NDArray[np.float64], callback: ProgressCallback | None
    ) -> dict[str, object]:
        gamma = 1.0 / max(1, arr.shape[1]) if self.gamma is None else self.gamma
        model = _KernelModel(
            n_components=self.n_components,
            kernel=self.kernel,
            gamma=gamma,
            degree=self.degree,
            coef0=self.coef0,
        )
        model.fit(arr, callback)
        eigenvalues = fitted_value(model.eigenvalues())
        embedding = fitted_value(model.embedding())
        return {
            "_model": model,
            "eigenvalues_": eigenvalues,
            "embedding_": embedding,
            "n_features_in_": arr.shape[1],
        }

    def transform(self, X: ArrayLike) -> NDArray[np.float64]:
        """Project ``X`` with the fitted model."""
        self._fitted()
        return self._model.transform(self._input(X))


class SpectralEmbedding(_Transformer):
    """Laplacian Eigenmaps of a symmetrized kNN connectivity graph.

    n_neighbors counts nonself neighbors: scikit-learn's SpectralEmbedding
    counts the point itself, so its value is raso's plus one. Disconnected
    graphs raise ValueError; increase n_neighbors or embed connected components
    separately. No out-of-sample transform is defined, matching sklearn's
    SpectralEmbedding interface.

    affinity : {"nearest_neighbors", "precomputed"}, default="nearest_neighbors"
        "precomputed" treats ``X`` as a square, symmetric, nonnegative affinity
        matrix with a zero diagonal (asymmetry up to rounding is symmetrised),
        as scikit-learn's ``affinity="precomputed"``; ``n_neighbors`` is then
        unused.

    After fitting, ``eigenvalues_`` holds the selected Laplacian eigenvalues in
    ascending order, ``affinity_matrix_`` the symmetrised affinity and
    ``normalized_laplacian_`` the matrix ``I - D^-1/2 W D^-1/2``.
    """

    embedding_: NDArray[np.float64]
    eigenvalues_: NDArray[np.float64]
    affinity_matrix_: NDArray[np.float64]
    normalized_laplacian_: NDArray[np.float64]

    def __init__(
        self,
        *,
        n_components: int = 2,
        n_neighbors: int = 5,
        affinity: Literal["nearest_neighbors", "precomputed"] = "nearest_neighbors",
    ) -> None:
        self.n_components = n_components
        self.n_neighbors = n_neighbors
        self.affinity = affinity

    def _fit(
        self, arr: NDArray[np.float64], callback: ProgressCallback | None
    ) -> dict[str, object]:
        if self.affinity not in ("nearest_neighbors", "precomputed"):
            raise ValueError(
                f"unknown affinity {self.affinity!r} "
                "(expected 'nearest_neighbors' or 'precomputed')"
            )
        scores, eigenvalues, affinity, laplacian = _spectral_fit_transform(
            arr,
            n_components=self.n_components,
            n_neighbors=self.n_neighbors,
            precomputed=self.affinity == "precomputed",
            callback=callback,
        )
        return {
            "embedding_": scores,
            "eigenvalues_": eigenvalues,
            "affinity_matrix_": affinity,
            "normalized_laplacian_": laplacian,
            "n_features_in_": arr.shape[1],
        }

    def __sklearn_tags__(self) -> Tags:
        """Describe the estimator to scikit-learn; precomputed input is pairwise."""
        tags = super().__sklearn_tags__()
        tags.input_tags.pairwise = self.affinity == "precomputed"
        return tags


class Isomap(_Transformer):
    """Exact kNN geodesic distances followed by classical MDS.

    n_neighbors excludes the point itself, with the same meaning as
    scikit-learn's Isomap (the same value gives the same graph).

    Disconnected graphs raise ValueError rather than adding artificial bridges.
    Dense all-pairs shortest paths and eigendecomposition require O(n²) memory.
    After fitting, ``dist_matrix_`` holds the geodesic (shortest-path)
    distances between training samples, as scikit-learn's Isomap.
    """

    embedding_: NDArray[np.float64]
    eigenvalues_: NDArray[np.float64]
    dist_matrix_: NDArray[np.float64]
    _model: _IsomapModel

    def __init__(self, *, n_components: int = 2, n_neighbors: int = 5) -> None:
        self.n_components = n_components
        self.n_neighbors = n_neighbors

    def _fit(
        self, arr: NDArray[np.float64], callback: ProgressCallback | None
    ) -> dict[str, object]:
        model = _IsomapModel(
            n_components=self.n_components, n_neighbors=self.n_neighbors
        )
        model.fit(arr, callback)
        embedding = fitted_value(model.embedding())
        eigenvalues = fitted_value(model.eigenvalues())
        dist_matrix = fitted_value(model.geodesic_distances())
        return {
            "_model": model,
            "embedding_": embedding,
            "eigenvalues_": eigenvalues,
            "dist_matrix_": dist_matrix,
            "n_features_in_": arr.shape[1],
        }

    def transform(self, X: ArrayLike) -> NDArray[np.float64]:
        """Project ``X`` with the fitted model."""
        self._fitted()
        return self._model.transform(self._input(X))


class PaCMAP(_Transformer):
    """Pairwise Controlled Manifold Approximation, preprocessed as pacmap 0.9.1.

    Uses exact locally scaled neighbors, mid-near and further pairs, and the
    original three-phase loss with Adam. n_iter is split in a 100:100:250 ratio
    (at least one iteration per phase). Small datasets rebalance pair counts as
    pacmap does. n_neighbors excludes the point itself, as in pacmap (the same
    value gives the same count of neighbour pairs).

    num_iters : tuple of three ints, optional
        The iteration counts of the three weight phases (neighbour, mid-near
        and further weighting), for example ``(100, 100, 250)``. When given it
        replaces the split of ``n_iter``, and a phase may be zero; the total must
        be positive.

    apply_pca : bool, default=True
        With more than 100 features, centre the columns and reduce them to 100
        dimensions by a deterministic truncated SVD before sampling pairs (pacmap's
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

    After fitting, ``pair_neighbors_``, ``pair_mid_near_`` and
    ``pair_further_`` are the sampled pairs as ``(m, 2)`` index arrays
    ``[i, j]``, the neighbour pairs in the layout of pacmap's
    ``pair_neighbors``.
    """

    embedding_: NDArray[np.float64]
    n_iter_: int
    stopped_early_: bool
    pair_neighbors_: NDArray[np.uintp]
    pair_mid_near_: NDArray[np.uintp]
    pair_further_: NDArray[np.uintp]

    def __init__(
        self,
        *,
        n_components: int = 2,
        n_neighbors: int = 10,
        n_iter: int = 450,
        learning_rate: float = 1.0,
        mn_ratio: float = 0.5,
        fp_ratio: float = 2.0,
        random_state: int = 0,
        apply_pca: bool = True,
        init: Literal["pca", "random"] = "pca",
        num_iters: tuple[int, int, int] | None = None,
    ) -> None:
        self.n_components = n_components
        self.n_neighbors = n_neighbors
        self.n_iter = n_iter
        self.learning_rate = learning_rate
        self.mn_ratio = mn_ratio
        self.fp_ratio = fp_ratio
        self.random_state = random_state
        self.apply_pca = apply_pca
        self.init = init
        self.num_iters = num_iters

    def _fit(
        self, arr: NDArray[np.float64], callback: ProgressCallback | None
    ) -> dict[str, object]:
        params = self.get_params()
        if self.num_iters is not None:
            params["num_iters"] = self._phases(self.num_iters)
        scores, neighbors, mid_near, further, n_iter, stopped = _pacmap_fit_transform(
            arr, **params, callback=callback
        )
        return {
            "embedding_": scores,
            "n_iter_": n_iter,
            "stopped_early_": stopped,
            "pair_neighbors_": neighbors,
            "pair_mid_near_": mid_near,
            "pair_further_": further,
            "n_features_in_": arr.shape[1],
        }

    @staticmethod
    def _phases(value: object) -> tuple[int, int, int]:
        """Validate ``num_iters``: three nonnegative integers."""
        try:
            phases = tuple(value)  # ty: ignore[invalid-argument-type]
        except TypeError:
            raise ValueError("num_iters must be three nonnegative integers") from None
        if len(phases) != 3 or not all(  # noqa: PLR2004 three phases
            isinstance(p, (int, np.integer)) and not isinstance(p, bool) and p >= 0
            for p in phases
        ):
            raise ValueError("num_iters must be three nonnegative integers")
        return (int(phases[0]), int(phases[1]), int(phases[2]))


class PCA(_Transformer):
    """Centered PCA (scikit-learn compatible API).

    Notes
    -----
    Accuracy: the solver forms the covariance matrix and diagonalizes it, which
    squares the condition number of the data. This can introduce eigenvalue
    errors on the scale of machine precision (2.2e-16) times the largest
    eigenvalue, with constants that depend on the data and its dimensions.
    Components whose variance is near or below that scale (about 1e-16 of the
    largest) may lose all relative accuracy, be reported as zero or be dominated
    by roundoff, and their axes can be wrong. The potential relative error grows
    as a component's variance shrinks relative to the largest.

    Features of very different scales and nearly collinear columns are the usual
    cause. Standardize or rescale the features when their scales differ, and use
    an SVD of the centered data when trailing components matter (scikit-learn's
    ``svd_solver="full"``, ``numpy.linalg.svd`` or LAPACK). scikit-learn's
    default (``svd_solver="auto"``) uses the same kind of covariance solver for
    dense input with at most 1000 features and at least ten times as many rows;
    its "full" solver is usually more accurate on small singular values, though
    not always (raso's centering is more accurate under a large common offset).
    PPCA's closed form takes the same covariance or Gram approach.
    """

    components_: NDArray[np.float64]
    mean_: NDArray[np.float64]
    explained_variance_: NDArray[np.float64]
    explained_variance_ratio_: NDArray[np.float64]
    _model: _PcaModel

    def __init__(self, *, n_components: int = 2) -> None:
        self.n_components = n_components

    def _fit(
        self, arr: NDArray[np.float64], callback: ProgressCallback | None
    ) -> dict[str, object]:
        model = _PcaModel(n_components=self.n_components)
        model.fit(arr, callback)
        components = fitted_value(model.components())
        mean = fitted_value(model.mean())
        explained_variance = fitted_value(model.explained_variance())
        ratio = fitted_value(model.explained_variance_ratio())
        return {
            "_model": model,
            "components_": components,
            "mean_": mean,
            "explained_variance_": explained_variance,
            "explained_variance_ratio_": ratio,
            "n_features_in_": arr.shape[1],
        }

    def _fitted_output(
        self, arr: NDArray[np.float64], fitted: dict[str, object]
    ) -> NDArray[np.float64]:
        return fitted["_model"].transform(arr)  # ty: ignore[missing-attribute]

    def transform(self, X: ArrayLike) -> NDArray[np.float64]:
        """Project ``X`` with the fitted model."""
        self._fitted()
        return self._model.transform(self._input(X))

    def inverse_transform(self, X: ArrayLike) -> NDArray[np.float64]:
        """Reconstruct observations from scores ``X``."""
        self._fitted()
        return self._model.inverse_transform(self._input(X))


class PPCA(_Transformer):
    """Probabilistic PCA (Tipping & Bishop 1999), scikit-learn compatible API.

    ``solver="closed_form"`` (default) computes the maximum-likelihood
    solution from an eigendecomposition; ``solver="em"`` fits the same model by
    expectation maximization without forming a feature-by-feature or
    sample-by-sample matrix, for inputs where both dimensions are large.
    ``max_iter``, ``tol`` and ``random_state`` are validated for both solvers
    but only EM uses them. After fitting, ``solver_used_``, ``stop_reason_``
    (``"converged"``, ``"stalled"`` or ``"max_iter"``), ``converged_``,
    ``n_iter_`` (zero for the closed form) and ``log_likelihood_history_``
    report how the fit ended; an EM fit that reached ``max_iter`` returns its
    last accepted parameters with ``converged_`` false. ``stopped_early_`` is
    true when a callback stopped the fit; ``stop_reason_`` is then
    ``"stopped"`` if EM would have continued, or the reason it had reached.

    Covariance and noise use divisor ``n`` (maximum likelihood), whereas
    ``PCA`` uses ``n - 1``, as do scikit-learn's PCA and MultivariateStats.jl's
    PPCA. ``transform`` returns posterior latent means; ``inverse_transform``
    is the optimal reconstruction, so a round trip equals PCA's projection onto
    the principal subspace; ``observation_mean`` is the generative mapping
    ``z @ components_ + mean_``, which shrinks toward the mean.
    """

    components_: NDArray[np.float64]
    mean_: NDArray[np.float64]
    noise_variance_: float
    solver_used_: str
    stop_reason_: str
    stopped_early_: bool
    converged_: bool
    n_iter_: int
    log_likelihood_history_: NDArray[np.float64]
    _model: _PpcaModel

    def __init__(
        self,
        *,
        n_components: int = 2,
        max_iter: int = 500,
        tol: float = 1e-6,
        random_state: int = 0,
        solver: Literal["closed_form", "em"] = "closed_form",
    ) -> None:
        self.n_components = n_components
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.solver = solver

    def _new_model(self) -> _PpcaModel:
        return _PpcaModel(
            n_components=self.n_components,
            max_iter=self.max_iter,
            tol=self.tol,
            random_state=self.random_state,
            solver=self.solver,
        )

    def _fit(
        self, arr: NDArray[np.float64], callback: ProgressCallback | None
    ) -> dict[str, object]:
        model = self._new_model()
        model.fit(arr, callback)
        fitted = {
            "components_": fitted_value(model.components()),
            "mean_": fitted_value(model.mean()),
            "noise_variance_": fitted_value(model.noise_variance()),
            "solver_used_": fitted_value(model.solver_used()),
            "stop_reason_": fitted_value(model.stop_reason()),
            "stopped_early_": fitted_value(model.stopped_early()),
            "converged_": fitted_value(model.converged()),
            "n_iter_": fitted_value(model.n_iter()),
            "log_likelihood_history_": fitted_value(model.log_likelihood_history()),
        }
        return {**fitted, "_model": model, "n_features_in_": arr.shape[1]}

    def _fitted_output(
        self, arr: NDArray[np.float64], fitted: dict[str, object]
    ) -> NDArray[np.float64]:
        return fitted["_model"].transform(arr)  # ty: ignore[missing-attribute]

    def transform(self, X: ArrayLike) -> NDArray[np.float64]:
        """Project ``X`` with the fitted model."""
        self._fitted()
        return self._model.transform(self._input(X))

    def inverse_transform(self, X: ArrayLike) -> NDArray[np.float64]:
        """Reconstruct observations from scores ``X``."""
        self._fitted()
        return self._model.inverse_transform(self._input(X))

    def observation_mean(self, Z: ArrayLike) -> NDArray[np.float64]:
        """Mean of the model's observation distribution at latent points Z."""
        self._fitted()
        return self._model.observation_mean(self._input(Z))


class MDS(_Transformer):
    """Classical multidimensional scaling."""

    embedding_: NDArray[np.float64]
    eigenvalues_: NDArray[np.float64]

    def __init__(
        self,
        *,
        n_components: int = 2,
        dissimilarity: Literal["euclidean", "precomputed"] = "euclidean",
    ) -> None:
        self.n_components = n_components
        self.dissimilarity = dissimilarity

    def _fit(
        self, arr: NDArray[np.float64], callback: ProgressCallback | None
    ) -> dict[str, object]:
        if self.dissimilarity not in ("euclidean", "precomputed"):
            raise ValueError(
                f"unknown dissimilarity {self.dissimilarity!r} "
                "(expected 'euclidean' or 'precomputed')"
            )
        emb, evals = _mds_fit_transform(
            arr,
            n_components=self.n_components,
            precomputed=self.dissimilarity == "precomputed",
            callback=callback,
        )
        return {
            "embedding_": emb,
            "eigenvalues_": evals,
            "n_features_in_": arr.shape[1],
        }

    def __sklearn_tags__(self) -> Tags:
        """Describe the estimator to scikit-learn; precomputed input is pairwise."""
        tags = super().__sklearn_tags__()
        tags.input_tags.pairwise = self.dissimilarity == "precomputed"
        return tags


class TSNE(_Transformer):
    """Exact t-SNE (van der Maaten & Hinton, 2008).

    ``perplexity`` sets each point's conditional distribution over all other
    points, as in scikit-learn's exact method, so the same value means the
    same as there.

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

    embedding_: NDArray[np.float64]
    kl_divergence_: float
    n_iter_: int
    stopped_early_: bool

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

    def _fit(
        self, arr: NDArray[np.float64], callback: ProgressCallback | None
    ) -> dict[str, object]:
        if isinstance(self.init, str):
            if self.init != "random":
                raise ValueError(
                    f"init must be 'random' or an array, got {self.init!r}"
                )
            init = None
        else:
            init = as_2d_f64(self.init, "init")
        emb, kl, n_iter, stopped = _tsne_fit_transform(
            arr,
            n_components=self.n_components,
            perplexity=self.perplexity,
            learning_rate=self.learning_rate,
            n_iter=self.n_iter,
            early_exaggeration=self.early_exaggeration,
            early_exaggeration_iter=self.early_exaggeration_iter,
            metric=self.metric,
            random_state=self.random_state,
            init=init,
            callback=callback,
        )
        return {
            "embedding_": emb,
            "kl_divergence_": kl,
            "n_iter_": n_iter,
            "stopped_early_": stopped,
            "n_features_in_": arr.shape[1],
        }


class UMAP(_Transformer):
    """UMAP dimensionality reduction (scikit-learn compatible API).

    Under ``metric="cosine"`` a zero vector is at distance 1 from any nonzero
    vector and 0 from another zero vector.

    ``n_neighbors`` counts the nearest neighbours of each point **excluding
    the point itself**. umap-learn counts the point as its own first
    neighbour, so its ``n_neighbors`` is raso's plus one for the same number
    of other points (umap-learn's 15 is raso's 14). This converts the count;
    it does not make the graphs identical. The membership weights differ,
    more at small values, because raso's bandwidth search aims for log2(k)
    and umap-learn's for log2(k + 1), and duplicate points and ties in
    neighbour distance can make the graphs differ further. One neighbour more
    or fewer matters mainly on small or sparse data near a connectivity
    threshold, where it can add or remove the edges that join separate parts
    of the data.

    ``n_neighbors`` must be less than the number of samples; raso raises
    ``ValueError`` where umap-learn warns and truncates it to
    ``n_samples - 1``.

    ``init="spectral"`` (default) starts from umap-learn's spectral layout;
    ``init="random"`` starts from uniform random coordinates. After fitting,
    ``init_used_`` is the start actually used: ``"random"`` for
    ``init="random"``; for ``init="spectral"``, ``"spectral"``, or ``"random"``
    if that layout fell back
    to uniform random coordinates because an eigensolver failed or did not
    converge (for the whole graph, a component large enough to need one, or
    the component centroids) or the whole graph has fewer than
    ``n_components + 1`` points. Components of a disconnected graph too small
    for a spectral layout (fewer than ``2 * n_components`` points) are always
    placed at random around their centre, as in umap-learn; that does not
    change ``init_used_``.
    """

    embedding_: NDArray[np.float64]
    init_used_: str
    stopped_early_: bool
    n_epochs_run_: int
    _model: _UmapModel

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
        init: Literal["spectral", "random"] = "spectral",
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
        self.init = init

    def _new_model(self) -> _UmapModel:
        return _UmapModel(
            n_neighbors=self.n_neighbors,
            n_components=self.n_components,
            min_dist=self.min_dist,
            spread=self.spread,
            metric=self.metric,
            n_epochs=self.n_epochs,
            learning_rate=self.learning_rate,
            negative_sample_rate=self.negative_sample_rate,
            random_state=self.random_state,
            init=self.init,
        )

    def _fit(
        self, arr: NDArray[np.float64], callback: ProgressCallback | None
    ) -> dict[str, object]:
        model = self._new_model()
        model.fit(arr, callback)
        embedding = fitted_value(model.embedding())
        init_used = fitted_value(model.init_used())
        stopped = fitted_value(model.stopped_early())
        return {
            "_model": model,
            "embedding_": embedding,
            "init_used_": init_used,
            "stopped_early_": stopped,
            "n_epochs_run_": fitted_value(model.n_epochs_run()),
            "n_features_in_": arr.shape[1],
        }

    def transform(self, X: ArrayLike) -> NDArray[np.float64]:
        """Project new points ``X`` into the fitted embedding space.

        Each new row starts at the weighted mean of its ``n_neighbors`` nearest
        training rows' embedded positions and is refined for 100 epochs against
        the fixed training embedding. The weights and the refinement differ
        from umap-learn's ``transform``: the nearest training row gets weight 1,
        and every epoch uses every neighbour of weight at least 1e-10, its
        gradient scaled by its weight, plus ``negative_sample_rate`` negative
        samples per row. ``docs/methods.md`` (neighbour counts) compares the two.
        """
        self._fitted()
        return self._model.transform(self._input(X))
