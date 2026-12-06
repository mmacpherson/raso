"""Progress callbacks: the public types, and the rules every fit applies.

``fit``, ``fit_transform`` and ``fit_predict`` take ``callback=``, a function
called with a :class:`Progress` at each checkpoint. It returns ``None`` to
continue or exactly ``"stop"`` to stop; anything else raises ``TypeError``.
An exception it raises propagates as itself. A stop before the fit has a
usable model raises :class:`Interrupted`; a stop after it returns that model
with ``stopped_early_`` true (TSNE, UMAP, PaCMAP, KMeans, GaussianMixture and
PPCA), if finalizing it succeeds.

A fit publishes its fitted attributes as its last step, after computing the
result of ``fit_transform`` or ``fit_predict``. For an ordinary estimator a
failure before then leaves the previous fit. Publication is a commit point: a
signal raised after it can leave the new fit installed while the exception
propagates. Attributes stored in the instance dict are all old or all new
wherever Python code can run in the fitting thread; the Python README covers a
subclass's own hooks and reads from other threads.

Ctrl-C stops a fit on the main thread at a checkpoint. Without a callback,
signal checks at checkpoints are throttled to one per 100 ms; with a callback,
signals are checked before and after every callback. Neither bounds how soon a
fit stops. A fit in another thread is not interrupted by Ctrl-C: return
``"stop"`` from a callback when a ``threading.Event`` is set instead.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Literal, TypeAlias

from ._raso import Interrupted, Progress, _FitGuard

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


def fitting(estimator: object, callback: object) -> _FitGuard:
    """Validate ``callback`` and return the estimator's in-progress guard.

    Use it as ``with fitting(self, callback):``. A second fit of the same
    estimator while one runs (from a callback, a signal handler or another
    thread) raises ``RuntimeError``; independent estimators are unaffected.

    The guard is native and is its own context manager: creating it
    registers the estimator, and its ``__exit__``, called by the ``with``
    statement however the block ends, unregisters it, as does its
    destruction. No Python code runs between the block's end and the
    release, and a retained exception traceback cannot keep the estimator
    registered. No lock is held while Python runs, so a signal handler that
    fits another estimator cannot deadlock.
    """
    check_callback(callback)
    return _FitGuard(estimator)
