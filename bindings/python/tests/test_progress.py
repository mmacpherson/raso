"""Progress callbacks, stops, Ctrl-C and the fitted-state transaction.

Signals are sent with ``signal.raise_signal``, which delivers through the C
runtime's signal machinery on every platform, as a console Ctrl-C does. Not
``os.kill``: on Windows, ``os.kill`` with ``SIGINT`` terminates the process
with exit code 2 instead of delivering a signal.

Every test asserts values and orderings. A process-level watchdog fails any
test that hangs (a stop that never lands); no test asserts wall-clock speed.
"""

from __future__ import annotations

import faulthandler
import gc
import signal
import threading
import typing
import warnings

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


def blobs(n: int = 20, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.vstack([rng.normal(c, 0.5, (n, 3)) for c in (0.0, 4.0, 8.0)])


X = blobs()
# Uniform data: k-means with k = 8 runs 26 Lloyd iterations at tol = 0.
U = np.random.default_rng(0).uniform(0.0, 1.0, (300, 2))


def fields(p: Progress) -> tuple[object, ...]:
    return (p.segment, p.phase, p.step, p.total, p.total_kind, p.restart, p.objective)


def recorder():
    log: list[Progress] = []

    def callback(p: Progress) -> None:
        log.append(p)

    return log, callback


def stop_at(phase: str, step: int, log: list[Progress] | None = None):
    def callback(p: Progress):
        if log is not None:
            log.append(p)
        if p.phase == phase and p.step == step:
            return "stop"
        return None

    return callback


# Fitted attributes per estimator, to compare before and after a failed refit.
FITTED = {
    raso.KMeans: (
        "labels_",
        "cluster_centers_",
        "inertia_",
        "n_iter_",
        "stopped_early_",
    ),
    raso.GaussianMixture: (
        "means_",
        "weights_",
        "n_iter_",
        "stopped_early_",
        "labels_",
    ),
    raso.PPCA: ("components_", "n_iter_", "stop_reason_", "stopped_early_"),
    raso.TSNE: ("embedding_", "kl_divergence_", "n_iter_", "stopped_early_"),
    raso.UMAP: ("embedding_", "init_used_", "stopped_early_"),
    raso.PaCMAP: ("embedding_", "n_iter_", "stopped_early_", "pair_neighbors_"),
    raso.PCA: ("components_", "mean_"),
    raso.HDBSCAN: ("labels_", "probabilities_"),
}


def make(cls):
    return {
        raso.KMeans: lambda: raso.KMeans(3, n_init=1, random_state=0, tol=0.0),
        raso.GaussianMixture: lambda: raso.GaussianMixture(3, random_state=0, tol=0.0),
        raso.PPCA: lambda: raso.PPCA(solver="em", max_iter=20, tol=1e-300),
        raso.TSNE: lambda: raso.TSNE(perplexity=5.0, n_iter=20, random_state=0),
        raso.UMAP: lambda: raso.UMAP(n_neighbors=5, n_epochs=20, random_state=0),
        raso.PaCMAP: lambda: raso.PaCMAP(n_neighbors=5, num_iters=(5, 5, 5)),
        raso.PCA: raso.PCA,
        raso.HDBSCAN: lambda: raso.HDBSCAN(min_cluster_size=5),
    }[cls]()


# --- The Progress object and the public names ---------------------------------


def test_public_names() -> None:
    for name in ("Progress", "Interrupted", "ProgressCallback", "PhaseName"):
        assert name in raso.__all__
    assert issubclass(Interrupted, RuntimeError)
    assert Progress.__module__ == "raso"
    assert Interrupted.__module__ == "raso"
    assert set(typing.get_args(raso.PhaseName)) == {
        "neighbors",
        "affinities",
        "initialization",
        "optimization",
        "eigensolver",
        "shortest_paths",
        "tree",
        "expansion",
    }


def test_progress_is_frozen_and_not_constructible() -> None:
    log, callback = recorder()
    raso.PCA().fit(X, callback=callback)
    p = log[0]
    with pytest.raises(AttributeError):
        p.step = 5
    with pytest.raises(TypeError):
        Progress()
    assert p == log[0]
    assert p != log[1]
    assert repr(p) == (
        f'Progress(segment=0, phase="eigensolver", step=0, total={p.total}, '
        'total_kind="exact", restart=None, objective=None)'
    )


def test_callback_is_not_a_parameter() -> None:
    est = raso.KMeans(3)
    assert "callback" not in est.get_params()
    est.fit(X, callback=lambda _p: None)
    assert "callback" not in est.get_params()
    assert "callback" not in vars(est)


# --- Exact events --------------------------------------------------------------


def test_exact_first_and_last_events_of_a_ppca_em_fit() -> None:
    log, callback = recorder()
    est = raso.PPCA(solver="em", max_iter=5, tol=1e-300).fit(X, callback=callback)
    assert est.n_iter_ == 5
    assert est.stopped_early_ is False
    assert [fields(p)[:6] for p in log] == [
        (0, "optimization", step, 5, "at_most", None) for step in range(6)
    ]
    assert log[0].objective is None
    # The objective is the log likelihood up to a constant: its steps are
    # the history's steps, and EM never decreases it.
    objectives = np.array([p.objective for p in log[1:]])
    history = est.log_likelihood_history_
    np.testing.assert_allclose(
        np.diff(objectives), np.diff(history[-5:]), rtol=1e-12, atol=1e-9
    )
    assert np.all(np.diff(objectives) > 0)


def test_exact_events_of_a_kmeans_fit_with_restarts() -> None:
    log, callback = recorder()
    est = raso.KMeans(3, n_init=2, random_state=0).fit(X, callback=callback)
    assert fields(log[0]) == (0, "initialization", 0, 1, "exact", (0, 2), None)
    assert fields(log[1]) == (0, "initialization", 1, 1, "exact", (0, 2), None)
    assert fields(log[2]) == (1, "optimization", 0, 300, "at_most", (0, 2), None)
    assert [p.restart for p in log] == sorted(p.restart for p in log)
    assert {p.restart for p in log} == {(0, 2), (1, 2)}
    assert [p.segment for p in log if p.step == 0] == [0, 1, 2, 3]
    assert log[-1].phase == "optimization"
    assert log[-1].restart == (1, 2)
    assert est.stopped_early_ is False


def test_an_unknown_total_is_none() -> None:
    log, callback = recorder()
    raso.HDBSCAN(min_cluster_size=5).fit(X, callback=callback)
    assert [fields(p)[:5] for p in log] == [
        (0, "neighbors", 0, 1, "exact"),
        (0, "neighbors", 1, 1, "exact"),
        (1, "tree", 0, None, "unknown"),
    ]


@pytest.mark.parametrize("cls", list(FITTED), ids=lambda c: c.__name__)
def test_segment_contract_and_bit_identity(cls) -> None:
    plain = make(cls).fit(X)
    log, callback = recorder()
    watched = make(cls).fit(X, callback=callback)
    for name in FITTED[cls]:
        np.testing.assert_array_equal(getattr(plain, name), getattr(watched, name))
    assert log
    expected = 0
    previous = None
    for p in log:
        assert p.phase in typing.get_args(raso.PhaseName)
        assert (p.total is None) == (p.total_kind == "unknown")
        if p.step == 0:
            assert p.segment == expected
            expected += 1
        else:
            assert previous is not None
            assert (p.segment, p.step, p.total) == (
                previous.segment,
                previous.step + 1,
                previous.total,
            )
        previous = p


# --- Stops -----------------------------------------------------------------------


def test_a_stop_at_step_3_gives_three_iterations() -> None:
    log: list[Progress] = []
    est = raso.KMeans(8, n_init=1, random_state=0, tol=0.0, max_iter=50)
    est.fit(U, callback=stop_at("optimization", 3, log))
    assert est.n_iter_ == 3
    assert est.stopped_early_ is True
    assert fields(log[-1])[:3] == (1, "optimization", 3)
    short = raso.KMeans(8, n_init=1, random_state=0, tol=0.0, max_iter=3).fit(U)
    np.testing.assert_array_equal(est.cluster_centers_, short.cluster_centers_)
    assert short.stopped_early_ is False


def test_a_stop_ends_the_events() -> None:
    log: list[Progress] = []
    est = raso.TSNE(perplexity=5.0, n_iter=50, random_state=0)
    out = est.fit_transform(X, callback=stop_at("optimization", 7, log))
    assert fields(log[-1])[1:3] == ("optimization", 7)
    assert est.n_iter_ == 7
    assert est.stopped_early_ is True
    assert out is not None
    np.testing.assert_array_equal(out, est.embedding_)


@pytest.mark.parametrize(
    "cls", [raso.UMAP, raso.PaCMAP, raso.GaussianMixture, raso.PPCA]
)
def test_a_partial_model_is_committed_and_flagged(cls) -> None:
    est = make(cls)
    est.fit(X, callback=stop_at("optimization", 2))
    assert est.stopped_early_ is True
    full = make(cls).fit(X)
    assert full.stopped_early_ is False


def test_a_stop_before_any_model_raises_interrupted() -> None:
    for cls in (raso.KMeans, raso.TSNE, raso.HDBSCAN, raso.PCA, raso.UMAP):
        est = make(cls)
        with pytest.raises(Interrupted):
            est.fit(X, callback=lambda _p: "stop")
        assert not hasattr(est, "n_features_in_"), cls


# --- The strict return contract ---------------------------------------------------


class _StopString(str):
    pass


@pytest.mark.parametrize(
    "returned", [True, False, 0, 1, "Stop", "STOP", " stop", "", _StopString("stop")]
)
def test_anything_but_none_or_stop_is_a_type_error(returned) -> None:
    est = raso.KMeans(3)
    calls = []

    def callback(p: Progress):
        calls.append(p)
        return returned

    with pytest.raises(TypeError, match='must return None or "stop"'):
        est.fit(X, callback=callback)
    assert len(calls) == 1
    assert not hasattr(est, "labels_")


def test_a_returned_coroutine_is_a_type_error_and_is_closed() -> None:
    async def coroutine() -> None:
        return None

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(TypeError, match="coroutine"):
            raso.KMeans(3).fit(
                X,
                callback=lambda _p: coroutine(),  # ty: ignore[invalid-argument-type]
            )
        gc.collect()
    assert not [w for w in caught if "never awaited" in str(w.message)]


def test_async_callbacks_are_rejected_before_any_work() -> None:
    async def async_callback(_p: Progress) -> None:
        return None

    class AsyncCallable:
        async def __call__(self, _p: Progress) -> None:
            return None

    for callback in (async_callback, AsyncCallable()):
        est = raso.KMeans(3)
        with pytest.raises(
            TypeError, match="callback must be a plain function: an async callback"
        ):
            est.fit(X, callback=callback)  # ty: ignore[invalid-argument-type]
        assert not hasattr(est, "labels_")


def test_a_non_callable_callback_is_a_type_error() -> None:
    with pytest.raises(TypeError, match="callback must be callable or None, got str"):
        raso.PCA().fit(X, callback="stop")  # ty: ignore[invalid-argument-type]


# --- Exceptions and the fitted-state transaction ------------------------------------


class BoomError(Exception):
    pass


def test_a_callback_exception_is_reraised_as_itself() -> None:
    raised = BoomError("from the callback")

    def callback(p: Progress) -> None:
        if p.phase == "optimization" and p.step == 2:
            raise raised

    with pytest.raises(BoomError) as info:
        raso.TSNE(perplexity=5.0, n_iter=20).fit(X, callback=callback)
    assert info.value is raised
    assert info.value.__traceback__ is not None


@pytest.mark.parametrize("cls", list(FITTED), ids=lambda c: c.__name__)
def test_a_failed_refit_leaves_the_previous_fit(cls) -> None:
    est = make(cls).fit(blobs(seed=1))
    before = {name: getattr(est, name) for name in (*FITTED[cls], "n_features_in_")}

    def fail(p: Progress) -> None:
        if p.step == 1:
            raise BoomError

    with pytest.raises(BoomError):
        est.fit(X, callback=fail)
    with pytest.raises(Interrupted):
        est.fit(X, callback=lambda _p: "stop")
    for name, value in before.items():
        assert getattr(est, name) is value, name


def test_a_failed_first_fit_leaves_the_estimator_unfitted() -> None:
    est = raso.UMAP(n_neighbors=5, n_epochs=20)
    with pytest.raises(BoomError):
        est.fit(X, callback=lambda p: (_ for _ in ()).throw(BoomError()))
    assert vars(est) == vars(raso.UMAP(n_neighbors=5, n_epochs=20))


def test_reentrant_fit_raises_and_leaves_the_previous_fit() -> None:
    est = raso.KMeans(3, n_init=1, random_state=0).fit(X)
    centers = est.cluster_centers_
    seen = []

    def callback(p: Progress) -> None:
        seen.append(p)
        # Reading the previous fitted state during a fit is allowed.
        assert est.cluster_centers_ is centers
        est.fit(X)

    with pytest.raises(RuntimeError, match="already fitting"):
        est.fit(X, callback=callback)
    assert len(seen) == 1
    assert est.cluster_centers_ is centers
    # The flag is released: the next fit works.
    est.fit(X)


def test_other_estimators_can_fit_inside_a_callback() -> None:
    inner = raso.PCA()
    fitted = []

    def callback(_p: Progress) -> None:
        if not fitted:
            fitted.append(inner.fit(X).components_)

    raso.KMeans(3).fit(X, callback=callback)
    np.testing.assert_array_equal(fitted[0], raso.PCA().fit(X).components_)


def test_set_params_during_a_fit_has_no_effect_on_it() -> None:
    reference = raso.TSNE(perplexity=5.0, n_iter=20, random_state=0).fit(X)
    est = raso.TSNE(perplexity=5.0, n_iter=20, random_state=0)

    def callback(_p: Progress) -> None:
        est.set_params(n_iter=3, random_state=9, perplexity=2.0)

    est.fit(X, callback=callback)
    np.testing.assert_array_equal(est.embedding_, reference.embedding_)
    assert est.n_iter_ == 20
    assert est.get_params()["n_iter"] == 3


# --- Ctrl-C and signals --------------------------------------------------------------


def test_ctrl_c_on_the_main_thread_stops_at_the_next_poll() -> None:
    log: list[Progress] = []

    def callback(p: Progress) -> None:
        log.append(p)
        if p.phase == "optimization" and p.step == 3:
            signal.raise_signal(signal.SIGINT)

    est = raso.KMeans(8, n_init=1, random_state=0, tol=0.0, max_iter=50)
    with pytest.raises(KeyboardInterrupt):
        est.fit(U, callback=callback)
    assert fields(log[-1])[1:3] == ("optimization", 3)
    assert not hasattr(est, "labels_")


class CustomError(Exception):
    pass


def test_a_custom_handler_exception_propagates_as_itself() -> None:
    raised = CustomError("from the handler")

    def handler(_signum, _frame):
        raise raised

    previous = signal.signal(signal.SIGINT, handler)
    try:

        def callback(p: Progress) -> None:
            if p.step == 2:
                signal.raise_signal(signal.SIGINT)

        with pytest.raises(CustomError) as info:
            raso.TSNE(perplexity=5.0, n_iter=20).fit(X, callback=callback)
        assert info.value is raised
    finally:
        signal.signal(signal.SIGINT, previous)


def test_ctrl_c_without_a_callback_stops_an_endless_fit() -> None:
    # Without polling this fit would not return before the watchdog fires.
    raised = CustomError("polled")

    def handler(_signum, _frame):
        raise raised

    previous = signal.signal(signal.SIGINT, handler)
    timer = threading.Timer(0.5, lambda: signal.raise_signal(signal.SIGINT))
    try:
        est = raso.UMAP(n_neighbors=5, n_epochs=10**9, random_state=0)
        timer.start()
        with pytest.raises(CustomError) as info:
            est.fit(X)
        assert info.value is raised
        assert not hasattr(est, "embedding_")
    finally:
        timer.cancel()
        signal.signal(signal.SIGINT, previous)


def test_ctrl_c_does_not_stop_a_fit_in_a_worker_thread() -> None:
    started = threading.Event()
    signalled = threading.Event()
    after_signal: list[Progress] = []
    outcome: dict[str, object] = {}

    def callback(p: Progress):
        if p.phase != "optimization":
            return None
        started.set()
        if signalled.is_set():
            after_signal.append(p)
            if len(after_signal) == 5:
                return "stop"
        return None

    est = raso.UMAP(n_neighbors=5, n_epochs=10**9, random_state=0)

    def work() -> None:
        try:
            est.fit(X, callback=callback)
            outcome["result"] = "returned"
        except BaseException as error:
            outcome["result"] = error

    handled = threading.Event()
    previous = signal.signal(signal.SIGINT, lambda signum, frame: handled.set())
    worker = threading.Thread(target=work)
    try:
        worker.start()
        assert started.wait(WATCHDOG_SECONDS)
        signal.raise_signal(signal.SIGINT)
        while not handled.wait(0.01):
            pass
        signalled.set()
        worker.join(WATCHDOG_SECONDS)
    finally:
        signal.signal(signal.SIGINT, previous)
    assert outcome["result"] == "returned"
    assert len(after_signal) == 5
    assert est.stopped_early_ is True
