"""Progress callbacks, every estimator by every fitting method.

``test_progress.py`` checks the rules on a few estimators; these check that
each route to a fit applies them.
"""

from __future__ import annotations

import _thread
import faulthandler
import functools
import itertools
import signal
from typing import Any

import numpy as np
import pytest

import raso
from raso import Interrupted, Progress

WATCHDOG_SECONDS = 120


@pytest.fixture(autouse=True)
def watchdog():
    faulthandler.dump_traceback_later(WATCHDOG_SECONDS, exit=True)
    yield
    faulthandler.cancel_dump_traceback_later()


X = np.vstack(
    [np.random.default_rng(i).normal(4.0 * i, 0.7, (12, 3)) for i in range(3)]
)
DISTANCES = np.linalg.norm(X[:, None] - X[None], axis=2)
AFFINITY = np.exp(-((DISTANCES / 4.0) ** 2))
np.fill_diagonal(AFFINITY, 0.0)

# Each estimator with the data it is fitted to.
ESTIMATORS = {
    "PCA": (raso.PCA, X),
    "TruncatedSVD": (raso.TruncatedSVD, X),
    "PPCA": (raso.PPCA, X),
    "PPCA-em": (lambda: raso.PPCA(solver="em", max_iter=8, tol=1e-300), X),
    "KernelPCA": (raso.KernelPCA, X),
    "MDS": (raso.MDS, X),
    "MDS-precomputed": (lambda: raso.MDS(dissimilarity="precomputed"), DISTANCES),
    "Isomap": (lambda: raso.Isomap(n_neighbors=14), X),
    "SpectralEmbedding": (lambda: raso.SpectralEmbedding(n_neighbors=14), X),
    "SpectralEmbedding-precomputed": (
        lambda: raso.SpectralEmbedding(affinity="precomputed"),
        AFFINITY,
    ),
    "TSNE": (lambda: raso.TSNE(perplexity=5.0, n_iter=8, random_state=0), X),
    "UMAP": (lambda: raso.UMAP(n_neighbors=5, n_epochs=8, random_state=0), X),
    "PaCMAP": (lambda: raso.PaCMAP(n_neighbors=5, num_iters=(3, 3, 3)), X),
    "KMeans": (lambda: raso.KMeans(3, n_init=2, random_state=0), X),
    "DBSCAN": (lambda: raso.DBSCAN(eps=2.0), X),
    "AgglomerativeClustering": (lambda: raso.AgglomerativeClustering(3), X),
    "GaussianMixture": (lambda: raso.GaussianMixture(3, random_state=0), X),
    "HDBSCAN": (lambda: raso.HDBSCAN(min_cluster_size=5), X),
}

ROUTES = [
    (name, method)
    for name, (make, _) in ESTIMATORS.items()
    for method in ("fit", "fit_transform", "fit_predict")
    if hasattr(make(), method)
]


def route(name: str, method: str) -> tuple[Any, Any, np.ndarray]:
    make, data = ESTIMATORS[name]
    estimator = make()
    return estimator, getattr(estimator, method), data


def events(name: str) -> list[Progress]:
    _, fit, data = route(name, "fit")
    log: list[Progress] = []
    fit(data, callback=log.append)
    return log


@pytest.mark.parametrize(("name", "method"), ROUTES)
def test_every_route_calls_the_callback_and_obeys_its_stop(name, method) -> None:
    estimator, fit, data = route(name, method)
    calls = []

    def callback(p: Progress):
        calls.append(p)
        return "stop"

    with pytest.raises(Interrupted):
        fit(data, callback=callback)
    assert len(calls) == 1
    assert not hasattr(estimator, "n_features_in_")


@pytest.mark.parametrize(("name", "method"), ROUTES)
def test_every_route_refuses_a_reentrant_fit(name, method) -> None:
    estimator, fit, data = route(name, method)

    def callback(_p: Progress) -> None:
        estimator.fit(data)

    with pytest.raises(RuntimeError, match="already fitting"):
        fit(data, callback=callback)
    # Released: the same estimator fits afterwards.
    fit(data)


class BoomError(Exception):
    pass


@pytest.mark.parametrize("name", list(ESTIMATORS))
def test_a_refit_failing_at_its_last_event_changes_nothing(name) -> None:
    estimator, fit, data = route(name, "fit")
    fit(data)
    before = dict(vars(estimator))
    last = len(events(name))
    seen = itertools.count(1)

    def callback(_p: Progress) -> None:
        if next(seen) == last:
            raise BoomError

    with pytest.raises(BoomError):
        fit(data, callback=callback)
    after = vars(estimator)
    assert after.keys() == before.keys()
    assert all(after[key] is value for key, value in before.items())


@pytest.mark.parametrize("name", ["PCA", "DBSCAN", "KMeans", "UMAP", "HDBSCAN"])
def test_a_signal_raised_without_running_python_ends_the_calls(name) -> None:
    # A callback made of C calls only, so nothing but the binding can run the
    # signal handler before the next checkpoint.
    estimator, fit, data = route(name, "fit")
    later: list[int] = []
    script = itertools.chain(
        itertools.islice(iter(_thread.interrupt_main, object()), 1),
        map(later.append, itertools.repeat(1)),
    )
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        with pytest.raises(KeyboardInterrupt):
            fit(data, callback=functools.partial(next, script))
    finally:
        signal.signal(signal.SIGINT, previous)
    assert later == []
    assert not hasattr(estimator, "n_features_in_")


@pytest.mark.parametrize(
    ("name", "count"), [("PPCA-em", "n_iter_"), ("PaCMAP", "n_iter_")]
)
def test_a_stopped_fit_reports_the_iterations_it_ran(name, count) -> None:
    estimator, fit, data = route(name, "fit")
    fit(
        data,
        callback=lambda p: (
            "stop" if p.phase == "optimization" and p.step == 2 else None
        ),
    )
    assert getattr(estimator, count) == 2
    assert estimator.stopped_early_ is True


def test_a_stopped_em_fit_says_why_it_ended() -> None:
    estimator, fit, data = route("PPCA-em", "fit")
    fit(data, callback=lambda p: "stop" if p.step == 2 else None)
    assert estimator.stop_reason_ == "stopped"
    assert estimator.converged_ is False


def test_a_rejected_callback_is_rejected_by_the_check_and_holds_nothing() -> None:
    # The messages are the check's own: a call that merely fails would raise a
    # TypeError too, and a coroutine's repr names the test it came from.
    calls = []

    async def waits(p: Progress) -> None:
        calls.append(p)

    class Waits:
        async def __call__(self, p: Progress) -> None:
            calls.append(p)

    estimator = raso.KMeans(3)
    # Any: each of these is wrong by type as well.
    rejected: list[tuple[Any, str]] = [
        ("stop", "callback must be callable or None, got str"),
        (waits, "callback must be a plain function"),
        (Waits(), "callback must be a plain function"),
    ]
    for callback, message in rejected:
        for method in (estimator.fit, estimator.fit_predict, estimator.fit_transform):
            with pytest.raises(TypeError, match=message):
                method(X, callback=callback)
    assert not calls
    estimator.fit(X)
