"""The fitting transaction against real signals (PR #35 review, F1 to F4).

A trace function raises a real signal while one chosen source line is about
to run, so every line of the guard and of publication is tried in turn. The
signal is delivered at the interpreter's next check, wherever that falls.
"""

from __future__ import annotations

import faulthandler
import inspect
import signal
import sys
from collections.abc import Callable, Iterator
from types import FunctionType
from typing import Any

import numpy as np
import pytest

import raso
from raso import _progress
from raso._cluster import KMeans, _ClusterEstimator
from raso._dr import _Estimator, _Transformer

WATCHDOG_SECONDS = 120


@pytest.fixture(autouse=True)
def watchdog() -> Iterator[None]:
    # A deadlock fails the test instead of hanging the run.
    faulthandler.dump_traceback_later(WATCHDOG_SECONDS, exit=True)
    yield
    faulthandler.cancel_dump_traceback_later()


def blobs(scale: float = 1.0) -> np.ndarray:
    rng = np.random.default_rng(0)
    return scale * np.vstack([rng.normal(c, 0.5, (12, 3)) for c in (0.0, 4.0, 8.0)])


X = blobs()

ESTIMATORS: dict[str, Callable[[], Any]] = {
    "TruncatedSVD": raso.TruncatedSVD,
    "KernelPCA": raso.KernelPCA,
    "SpectralEmbedding": lambda: raso.SpectralEmbedding(n_neighbors=12),
    "Isomap": lambda: raso.Isomap(n_neighbors=12),
    "PaCMAP": lambda: raso.PaCMAP(n_neighbors=5, num_iters=(2, 2, 2)),
    "PCA": raso.PCA,
    "PPCA": lambda: raso.PPCA(solver="em", max_iter=5),
    "MDS": raso.MDS,
    "TSNE": lambda: raso.TSNE(perplexity=5.0, n_iter=10, random_state=0),
    "UMAP": lambda: raso.UMAP(n_neighbors=5, n_epochs=5, random_state=0),
    "KMeans": lambda: raso.KMeans(3, random_state=0),
    "DBSCAN": lambda: raso.DBSCAN(eps=1.5),
    "AgglomerativeClustering": lambda: raso.AgglomerativeClustering(3),
    "GaussianMixture": lambda: raso.GaussianMixture(3, random_state=0),
    "HDBSCAN": lambda: raso.HDBSCAN(min_cluster_size=4),
}


def test_the_list_covers_every_estimator() -> None:
    names = {name for name in raso.__all__ if isinstance(getattr(raso, name), type)}
    assert set(ESTIMATORS) == names - {"Interrupted", "Progress"}


def methods(est: object) -> list[str]:
    """Every fitting method of ``est``."""
    found = ["fit"]
    for name in ("fit_transform", "fit_predict"):
        if hasattr(est, name):
            found.append(name)
    return found


def lines_of(function: Callable[..., object]) -> tuple[str, list[int]]:
    code = inspect.unwrap(function)
    source, first = inspect.getsourcelines(code)
    return inspect.getsourcefile(code) or "", list(range(first, first + len(source)))


def signal_at(filename: str, line: int, signum: int) -> None:
    """Raise ``signum`` once, when ``filename:line`` is about to run."""

    def trace(frame, event, _arg):
        if (
            event == "line"
            and frame.f_lineno == line
            and frame.f_code.co_filename == filename
        ):
            sys.settrace(None)
            signal.raise_signal(signum)
        return trace

    sys.settrace(trace)


def consistent(est: object, before: dict[str, object], after_fit: set[str]) -> str:
    """'old', 'new', or 'mixed': whether the array-valued state moved together."""
    now = vars(est)
    moving = [
        k for k in after_fit if isinstance(before.get(k), np.ndarray) or k == "_model"
    ]
    changed = [k for k in moving if now.get(k) is not before.get(k)]
    if not changed:
        return "old"
    return "new" if len(changed) == len(moving) else f"mixed: {sorted(changed)}"


# --- F1: the guard ---------------------------------------------------------------


@pytest.mark.parametrize("line", lines_of(_progress.fitting)[1])
def test_a_signal_anywhere_in_the_guard_leaves_nothing_registered(line: int) -> None:
    filename = lines_of(_progress.fitting)[0]
    est = raso.PCA(n_components=1)
    signal_at(filename, line, signal.SIGINT)
    try:
        est.fit(X)
    except KeyboardInterrupt:
        pass
    finally:
        sys.settrace(None)
    # Registered or not, nothing is left behind: the next fit works.
    est.fit(X)
    assert est.n_features_in_ == 3


@pytest.mark.parametrize("line", lines_of(_progress.fitting)[1])
def test_a_signal_handler_can_fit_another_estimator_anywhere_in_the_guard(
    line: int,
) -> None:
    filename = lines_of(_progress.fitting)[0]
    inner: list[object] = []

    def handler(_signum: int, _frame: object) -> None:
        inner.append(raso.PCA(n_components=1).fit(X).components_)

    previous = signal.signal(signal.SIGINT, handler)
    try:
        signal_at(filename, line, signal.SIGINT)
        outer = raso.PCA(n_components=1).fit(X)
    finally:
        sys.settrace(None)
        signal.signal(signal.SIGINT, previous)
    assert len(inner) <= 1
    if inner:
        np.testing.assert_array_equal(inner[0], outer.components_)


def test_a_reentrant_fit_from_a_handler_on_the_same_estimator_raises() -> None:
    est = raso.PCA(n_components=1)
    seen: list[BaseException] = []

    def handler(_signum: int, _frame: object) -> None:
        try:
            est.fit(X)
        except RuntimeError as error:
            seen.append(error)

    previous = signal.signal(signal.SIGINT, handler)
    try:
        est.fit(
            X,
            callback=lambda p: (
                signal.raise_signal(signal.SIGINT) if p.step == 0 else None
            ),
        )
    finally:
        signal.signal(signal.SIGINT, previous)
    assert seen
    assert "already fitting" in str(seen[0])


# --- F2: publication is one step ---------------------------------------------------

WINDOWS = [
    _Transformer.fit,
    _Transformer.fit_transform,
    _ClusterEstimator.fit,
    _ClusterEstimator.fit_predict,
    KMeans.fit_transform,
    _Estimator._publish,
]


def _window_cases() -> list[tuple[str, str, int]]:
    cases = []
    for name, make in ESTIMATORS.items():
        est = make()
        fit = type(est)._fit
        for line in lines_of(fit)[1][1:]:
            cases.append((name, "_fit", line))
    for window in WINDOWS:
        for line in lines_of(window)[1][1:]:
            cases.append(
                (
                    "PCA" if issubclass(_owner(window), _Transformer) else "KMeans",
                    window.__qualname__,
                    line,
                )
            )
    return cases


def _owner(function: FunctionType) -> type:
    owner = function.__qualname__.split(".")[0]
    return {
        "_Transformer": _Transformer,
        "_ClusterEstimator": _ClusterEstimator,
        "KMeans": KMeans,
    }.get(owner, _Transformer)


@pytest.mark.parametrize(("name", "where", "line"), _window_cases())
def test_a_signal_anywhere_in_a_fit_leaves_old_or_new_state_never_a_mix(
    name: str, where: str, line: int
) -> None:
    est = ESTIMATORS[name]()
    for method in methods(est):
        est.fit(X)
        before = dict(vars(est))
        filename = (
            lines_of(type(est)._fit)[0]
            if where == "_fit"
            else lines_of(next(w for w in WINDOWS if w.__qualname__ == where))[0]
        )
        signal_at(filename, line, signal.SIGINT)
        try:
            getattr(est, method)(blobs(2.0))
        except KeyboardInterrupt:
            pass
        finally:
            sys.settrace(None)
        state = consistent(est, before, set(before))
        assert state in ("old", "new"), (method, state)
        # And the estimator still fits.
        getattr(est, method)(X)


def test_every_fitting_method_publishes_through_the_one_helper(monkeypatch) -> None:
    calls: list[str] = []

    def refuse(self: object, _fitted: dict[str, object]) -> None:
        calls.append(type(self).__name__)
        raise RuntimeError("publication refused")

    for name, make in ESTIMATORS.items():
        est = make()
        est.fit(X)
        for method in methods(est):
            before = dict(vars(est))
            monkeypatch.setattr(_Estimator, "_publish", refuse)
            with pytest.raises(RuntimeError, match="publication refused"):
                getattr(est, method)(blobs(2.0))
            monkeypatch.undo()
            # Nothing changed: no attribute is assigned outside _publish.
            now = vars(est)
            assert set(now) == set(before), (name, method)
            assert all(now[k] is before[k] for k in before), (name, method)
    assert len(calls) == sum(len(methods(make())) for make in ESTIMATORS.values())


def test_each_fitting_method_publishes_exactly_once(monkeypatch) -> None:
    real = _Estimator._publish
    count = [0]

    def counting(self: _Estimator, fitted: dict[str, object]) -> None:
        count[0] += 1
        real(self, fitted)

    monkeypatch.setattr(_Estimator, "_publish", counting)
    for make in ESTIMATORS.values():
        est = make()
        for method in methods(est):
            count[0] = 0
            getattr(est, method)(X)
            assert count[0] == 1, (type(est).__name__, method)


# --- The transaction boundary: fit_transform and fit_predict --------------------------


@pytest.mark.parametrize("name", ["PCA", "PPCA", "TruncatedSVD", "KMeans"])
def test_a_failing_output_commits_nothing(name: str) -> None:
    # Codex's probe: the callback turns the caller's input to NaN while the fit
    # runs on its own copy, so computing fit_transform's output fails.
    est = ESTIMATORS[name]()
    est.fit(X)
    before = dict(vars(est))
    data = blobs(2.0)

    def poison(_p: raso.Progress) -> None:
        data[:] = np.nan

    with pytest.raises(ValueError):
        est.fit_transform(data, callback=poison)
    now = vars(est)
    assert set(now) == set(before)
    assert all(now[k] is before[k] for k in before)


# --- F3 and F4 ---------------------------------------------------------------------


def test_a_raising_repr_does_not_replace_the_type_error() -> None:
    class Bad:
        def __repr__(self) -> str:
            raise LookupError("repr exploded")

    with pytest.raises(TypeError, match="got a Bad object"):
        raso.KMeans(3).fit(X, callback=lambda _p: Bad())  # ty: ignore[invalid-argument-type]


def test_umap_reports_the_epochs_it_ran() -> None:
    full = raso.UMAP(n_neighbors=5, n_epochs=12, random_state=0).fit(X)
    assert full.n_epochs_run_ == 12
    assert full.stopped_early_ is False
    stopped = raso.UMAP(n_neighbors=5, n_epochs=12, random_state=0).fit(
        X,
        callback=lambda p: (
            "stop" if p.phase == "optimization" and p.step == 4 else None
        ),
    )
    assert stopped.n_epochs_run_ == 4
    assert stopped.stopped_early_ is True
    none = raso.UMAP(n_neighbors=5, n_epochs=0, random_state=0).fit(X)
    assert none.n_epochs_run_ == 0
