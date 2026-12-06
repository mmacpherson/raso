"""Transaction cases a mutation pass found unpinned, and the stranding that is
still open (a strict expected failure).

An exception's traceback keeps frames alive, as ``sys.last_traceback`` does in
an interactive session, so these tests keep the exception while they refit.
"""

from __future__ import annotations

import inspect
import signal
import sys
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

import raso
from raso import _progress
from raso._cluster import KMeans, _ClusterEstimator
from raso._dr import _Estimator, _Transformer
from raso._raso import _FitGuard

RNG = np.random.default_rng(0)
X = np.vstack([RNG.normal(c, 0.5, (12, 3)) for c in (0.0, 4.0, 8.0)])


def held(estimator: object) -> bool:
    try:
        _FitGuard(estimator).release()
    except RuntimeError:
        return True
    return False


def methods(est: object) -> list[str]:
    return ["fit"] + [n for n in ("fit_transform", "fit_predict") if hasattr(est, n)]


MAKERS: list[Callable[[], Any]] = [raso.PCA, lambda: raso.KMeans(3, random_state=0)]


# --- The guard itself -----------------------------------------------------------


def test_a_refused_guard_leaves_the_holder_registered() -> None:
    est = raso.PCA()
    first = _FitGuard(est)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="this PCA is already fitting"):
            _FitGuard(est)
    first.release()
    assert not held(est)


def test_a_released_guard_cannot_release_its_successor() -> None:
    est = raso.PCA()
    first = _FitGuard(est)
    first.release()
    second = _FitGuard(est)
    first.release()
    assert held(est)
    del first
    assert held(est)
    del second
    assert not held(est)


# --- A kept exception strands nothing --------------------------------------------


@pytest.mark.parametrize("make", MAKERS, ids=["PCA", "KMeans"])
@pytest.mark.parametrize(
    ("bad", "error"),
    [
        ({"X": np.full((4, 3), np.nan)}, ValueError),
        ({"X": X, "callback": 3}, TypeError),
        ({"X": X, "callback": lambda _p: "halt"}, TypeError),
    ],
    ids=["bad-input", "bad-callback", "bad-return"],
)
def test_after_a_failed_fit_whose_exception_is_kept_a_refit_works(
    make: Callable[[], Any], bad: dict[str, Any], error: type[Exception]
) -> None:
    est = make()
    for method in methods(est):
        with pytest.raises(error) as kept:
            getattr(est, method)(**bad)
        getattr(est, method)(X)
        assert kept.value is not None


# --- The whole fit is inside the guard -----------------------------------------


@pytest.mark.parametrize("make", MAKERS, ids=["PCA", "KMeans"])
def test_input_conversion_and_publication_happen_under_the_guard(
    make: Callable[[], Any], monkeypatch
) -> None:
    est = make()
    seen: list[tuple[str, bool]] = []

    class Peek:
        def __array__(self, dtype=None, copy=None):
            seen.append(("conversion", held(est)))
            return X

    real = _Estimator._publish

    def publish(self: _Estimator, fitted: dict[str, object]) -> None:
        seen.append(("publication", held(self)))
        real(self, fitted)

    monkeypatch.setattr(_Estimator, "_publish", publish)
    names = methods(est) + (["fit_transform"] if isinstance(est, KMeans) else [])
    for method in dict.fromkeys(names):
        seen.clear()
        getattr(est, method)(Peek())
        assert {stage for stage, _ in seen} == {"conversion", "publication"}
        assert all(under for _, under in seen), (method, seen)


# --- Signals at every occurrence of a line --------------------------------------


def lines_of(function: Callable[..., object]) -> tuple[str, list[int]]:
    code = inspect.unwrap(function).__code__
    source, first = inspect.getsourcelines(code)
    return code.co_filename, list(range(first, first + len(source)))


def signal_at(filename: str, line: int, occurrence: int) -> list[bool]:
    """Raise SIGINT before the ``occurrence``-th run of ``filename:line``."""
    count = [0]
    hit: list[bool] = []

    def trace(frame, event, _arg):
        if (
            event == "line"
            and frame.f_lineno == line
            and frame.f_code.co_filename == filename
        ):
            count[0] += 1
            if count[0] == occurrence:
                hit.append(True)
                sys.settrace(None)
                signal.raise_signal(signal.SIGINT)
        return trace

    sys.settrace(trace)
    return hit


@pytest.mark.parametrize(
    "window",
    [
        _Estimator._publish,
        _Transformer.fit,
        _Transformer.fit_transform,
        _ClusterEstimator.fit,
        _ClusterEstimator.fit_predict,
        KMeans.fit_transform,
    ],
    ids=lambda f: f.__qualname__,
)
def test_no_occurrence_of_a_publication_line_leaves_a_mix(window) -> None:
    owner = window.__qualname__.split(".")[0]
    make = MAKERS[1] if owner in ("KMeans", "_ClusterEstimator") else MAKERS[0]
    method = "fit" if window.__name__ == "_publish" else window.__name__
    filename, lines = lines_of(window)
    for line in lines:
        occurrence = 1
        while True:
            est = make().fit(X)
            before = dict(vars(est))
            hit = signal_at(filename, line, occurrence)
            try:
                getattr(est, method)(2.0 * X)
            except KeyboardInterrupt:
                pass
            finally:
                sys.settrace(None)
            arrays = [k for k, v in before.items() if isinstance(v, np.ndarray)]
            moved = [k for k in arrays if vars(est)[k] is not before[k]]
            assert len(moved) in (0, len(arrays)), (line, occurrence, moved)
            if not hit:
                break
            occurrence += 1


@pytest.mark.parametrize(
    "window",
    ["guard", "with"],
)
def test_an_interrupted_fit_whose_exception_is_kept_can_be_refitted(
    window: str,
) -> None:
    # The guard's own lines, and the fit method around the `with` block.
    if window == "guard":
        function: Callable[..., object] = _progress.fitting
    else:
        function = _Transformer.fit
    filename, lines = lines_of(function)
    stranded = []
    kept: list[BaseException] = []
    for line in lines:
        est = raso.PCA()
        signal_at(filename, line, 1)
        try:
            est.fit(X)
        except KeyboardInterrupt as error:
            kept.append(error)
        finally:
            sys.settrace(None)
        if held(est):
            stranded.append(line)
    assert not stranded
