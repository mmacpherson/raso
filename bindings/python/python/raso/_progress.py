"""Progress callbacks: the public types, and the rules every fit applies.

``fit``, ``fit_transform`` and ``fit_predict`` take ``callback=``, a function
called with a :class:`Progress` at each checkpoint. It returns ``None`` to
continue or exactly ``"stop"`` to stop; anything else raises ``TypeError``.
An exception it raises propagates as itself. A stop before the fit has a
usable model raises :class:`Interrupted`; a stop after it returns that model
with ``stopped_early_`` true (TSNE, UMAP, PaCMAP, KMeans, GaussianMixture and
PPCA). A fit commits its fitted attributes only when it succeeds: after an
error the estimator is exactly as it was.

Ctrl-C stops a fit on the main thread at its next checkpoint, polled at most
every 100 ms (a throttle, not a latency bound). A fit in another thread is not
interrupted by Ctrl-C: return ``"stop"`` from a callback when a
``threading.Event`` is set instead.
"""

from __future__ import annotations

import inspect
import threading
from collections.abc import Callable, Generator
from contextlib import contextmanager
from typing import Literal, TypeAlias

from ._raso import Interrupted, Progress

__all__ = ["Interrupted", "PhaseName", "Progress", "ProgressCallback"]

PhaseName: TypeAlias = Literal[
    "neighbors",
    "affinities",
    "initialization",
    "optimization",
    "eigensolver",
    "shortest_paths",
    "tree",
    "expansion",
]
"""The phases reported today. The set is open: later releases may add more."""

ProgressCallback: TypeAlias = Callable[[Progress], Literal["stop"] | None]
"""A fit's ``callback``: ``None`` continues, ``"stop"`` stops."""

_lock = threading.Lock()
_fitting_now: set[int] = set()


def check_callback(callback: object) -> None:
    """Reject a callback that cannot follow the contract, before any work."""
    if callback is None:
        return
    if not callable(callback):
        raise TypeError(
            f"callback must be callable or None, got {type(callback).__name__}"
        )
    call = getattr(callback, "__call__", None)  # noqa: B004 async callable objects
    if inspect.iscoroutinefunction(callback) or inspect.iscoroutinefunction(call):
        raise TypeError(
            "callback must be a plain function: an async callback returns a "
            "coroutine, which cannot ask a fit to stop"
        )


@contextmanager
def fitting(estimator: object, callback: object) -> Generator[None]:
    """Validate ``callback`` and hold the estimator's in-progress flag.

    A second fit of the same estimator while one runs (from a callback, a
    signal handler or another thread) raises ``RuntimeError``.
    """
    check_callback(callback)
    key = id(estimator)
    with _lock:
        if key in _fitting_now:
            raise RuntimeError(
                f"this {type(estimator).__name__} is already fitting; "
                "it cannot be refitted until that fit returns"
            )
        _fitting_now.add(key)
    try:
        yield
    finally:
        with _lock:
            _fitting_now.discard(key)
