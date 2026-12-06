"""Publication against finalisers and descriptors (PR #35 re-review, F2, F5),
and a signal during the numpy crate's first initialisation (F6)."""

from __future__ import annotations

import subprocess
import sys
import textwrap
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import raso
from raso import _dr

X = np.random.default_rng(1).normal(size=(30, 3))


def moving(est: object) -> list[str]:
    """The fitted attributes a refit replaces: arrays and the native model."""
    return [
        k for k, v in vars(est).items() if isinstance(v, np.ndarray) or k == "_model"
    ]


# --- F2: a finaliser of a replaced value sees the whole new state ----------------

# One estimator per base class, and every fitting method.
CASES: list[tuple[Callable[[], Any], str, str]] = [
    (lambda: raso.PCA(n_components=2), "components_", "fit"),
    (lambda: raso.PCA(n_components=2), "components_", "fit_transform"),
    (lambda: raso.KMeans(3, random_state=0), "cluster_centers_", "fit"),
    (lambda: raso.KMeans(3, random_state=0), "cluster_centers_", "fit_predict"),
    (lambda: raso.KMeans(3, random_state=0), "cluster_centers_", "fit_transform"),
    (lambda: raso.TSNE(perplexity=5.0, n_iter=10, random_state=0), "embedding_", "fit"),
]


@pytest.mark.parametrize(("make", "attribute", "method"), CASES)
def test_a_replaced_values_finaliser_sees_only_the_new_state(
    make: Callable[[], Any], attribute: str, method: str
) -> None:
    est = make().fit(X)
    names = [k for k in moving(est) if k != attribute]
    before = {k: vars(est)[k] for k in names}
    seen: list[dict[str, bool]] = []

    class Old(np.ndarray):
        def __del__(self) -> None:
            still = {k: vars(est)[k] is before[k] for k in names}
            still[attribute] = isinstance(vars(est)[attribute], Old)
            seen.append(still)

    # The test keeps no reference to the view, so the refit frees it.
    setattr(est, attribute, getattr(est, attribute).view(Old))
    getattr(est, method)(2.0 * X)
    assert len(seen) == 1
    # Codex's probe saw the new model with the old mean; now nothing is old.
    assert not any(seen[0].values()), seen[0]


def test_an_exception_in_a_replaced_values_finaliser_is_unraisable(monkeypatch) -> None:
    est = raso.PCA(n_components=2).fit(X)
    old_model = est._model
    caught: list[BaseException | None] = []
    monkeypatch.setattr(sys, "unraisablehook", lambda u: caught.append(u.exc_value))

    class Old(np.ndarray):
        def __del__(self) -> None:
            raise KeyboardInterrupt

    est.components_ = est.components_.view(Old)
    # Python's rule for exceptions raised in __del__: unraisable, not the fit's.
    est.fit(2.0 * X)
    assert len(caught) == 1
    assert isinstance(caught[0], KeyboardInterrupt)
    assert est._model is not old_model
    np.testing.assert_allclose(
        est.components_, raso.PCA(n_components=2).fit(2.0 * X).components_
    )


# --- F5: descriptors are honoured ----------------------------------------------------


class SlotsPCA(raso.PCA):
    __slots__ = ("components_",)


class SlotsKMeans(raso.KMeans):
    __slots__ = ("cluster_centers_", "labels_")


class PropertyPCA(raso.PCA):
    @property
    def components_(self) -> np.ndarray:
        return self._saved

    @components_.setter
    def components_(self, value: np.ndarray) -> None:
        self._saved = value


@pytest.mark.parametrize(
    ("make", "plain", "names"),
    [
        (SlotsPCA, raso.PCA, ["components_"]),
        (PropertyPCA, raso.PCA, ["components_"]),
        (
            lambda: SlotsKMeans(3, random_state=0),
            lambda: raso.KMeans(3, random_state=0),
            ["cluster_centers_", "labels_"],
        ),
    ],
    ids=["slots", "property", "slots-cluster"],
)
def test_a_subclass_descriptor_receives_its_fitted_attribute(
    make: Callable[[], Any], plain: Callable[[], Any], names: list[str]
) -> None:
    est = make().fit(X)
    reference = plain().fit(X)
    for name in names:
        np.testing.assert_array_equal(getattr(est, name), getattr(reference, name))
        # Stored through the descriptor, not shadowed in the instance dict.
        assert name not in vars(est)
    # The rest of the state is ordinary and complete.
    np.testing.assert_array_equal(est.transform(X), reference.transform(X))


def test_a_setter_that_raises_restores_the_names_already_set() -> None:
    calls = [0]
    fail = [False]

    def stored(name: str) -> property:
        def get(self: raso.PCA) -> np.ndarray:
            return self.__dict__["_saved_" + name]

        def put(self: raso.PCA, value: np.ndarray) -> None:
            calls[0] += 1
            if fail[0] and calls[0] == 2:
                raise ValueError("refused the second attribute")
            self.__dict__["_saved_" + name] = value

        return property(get, put)

    class TwoProperties(raso.PCA):
        components_ = stored("components_")  # ty: ignore[invalid-assignment]
        mean_ = stored("mean_")  # ty: ignore[invalid-assignment]

    est = TwoProperties(n_components=2).fit(X)
    before = dict(vars(est))
    old = (est.components_, est.mean_)
    calls[0] = 0
    fail[0] = True
    with pytest.raises(ValueError, match="refused the second attribute"):
        est.fit(2.0 * X)
    # The first setter's change is undone through the same setter, and the
    # dict update never ran: everything is as before.
    assert est.components_ is old[0]
    assert est.mean_ is old[1]
    assert set(vars(est)) == set(before)
    assert all(vars(est)[k] is before[k] for k in before)
    fail[0] = False
    est.fit(2.0 * X)
    np.testing.assert_allclose(est.mean_, (2.0 * X).mean(axis=0))


THREE = ("components_", "mean_", "explained_variance_")


def three_properties(behaviour: dict[str, Callable[[str, object], None]]) -> type:
    """A PCA whose three fitted names are properties; ``behaviour`` maps a name
    to a hook called after its setter stores (it may raise)."""

    def stored(name: str) -> property:
        def get(self: raso.PCA) -> object:
            return self.__dict__["_saved_" + name]

        def put(self: raso.PCA, value: object) -> None:
            self.__dict__["_saved_" + name] = value
            hook = behaviour.get(name)
            if hook is not None:
                hook(name, value)

        return property(get, put)

    return type("ThreeProperties", (raso.PCA,), {n: stored(n) for n in THREE})


@pytest.mark.parametrize("position", [0, 1, 2], ids=["first", "middle", "last"])
def test_a_setter_that_stores_then_raises_is_rolled_back(position: int) -> None:
    behaviour: dict[str, Callable[[str, object], None]] = {}
    est = three_properties(behaviour)(n_components=2).fit(X)
    order: list[str] = []

    def record(name: str, _value: object) -> None:
        order.append(name)

    for n in THREE:
        behaviour[n] = record
    est.fit(X)  # learn the setters' order
    target = order[position]
    for n in THREE:
        del behaviour[n]
    # Refit to the old values (same input), then make the target store and raise.
    est = three_properties(behaviour)(n_components=2).fit(X)
    before = dict(vars(est))
    old = {n: getattr(est, n) for n in THREE}

    def store_then_raise(name: str, value: object) -> None:
        if not any(value is v for v in old.values()):
            raise ValueError(f"{name} stored, then refused")

    behaviour[target] = store_then_raise
    with pytest.raises(ValueError, match=f"{target} stored, then refused"):
        est.fit(2.0 * X)
    for n in THREE:
        assert getattr(est, n) is old[n], n
    assert set(vars(est)) == set(before)
    assert all(vars(est)[k] is before[k] for k in before)


def test_a_failing_restore_does_not_stop_the_rest_and_is_noted() -> None:
    behaviour: dict[str, Callable[[str, object], None]] = {}
    cls = three_properties(behaviour)
    est = cls(n_components=2).fit(X)
    order: list[str] = []
    for n in THREE:
        behaviour[n] = lambda name, _v: order.append(name)
    est.fit(X)
    first, middle, last = order[:3]
    for n in THREE:
        del behaviour[n]
    est = cls(n_components=2).fit(X)
    old = {n: getattr(est, n) for n in THREE}

    def refuse_new(name: str, value: object) -> None:
        if value is not old[name]:
            raise ValueError("last setter refused")

    def refuse_restore(name: str, value: object) -> None:
        if value is old[name]:
            raise LookupError("restore refused")

    behaviour[last] = refuse_new
    behaviour[first] = refuse_restore
    with pytest.raises(ValueError, match="last setter refused") as caught:
        est.fit(2.0 * X)
    notes = getattr(caught.value, "__notes__", [])
    assert len(notes) == 1
    assert repr(first) in notes[0]
    assert "LookupError: restore refused" in notes[0]
    # The names after the failing restore were still restored. (This setter
    # stores before refusing, so its own name holds the old value too.)
    assert getattr(est, middle) is old[middle]
    assert getattr(est, last) is old[last]


def test_an_overridden_setattr_sees_every_fitted_name() -> None:
    seen: list[str] = []

    class Recording(raso.KMeans):
        def __setattr__(self, name: str, value: object) -> None:
            seen.append(name)
            super().__setattr__(name, value)

    est = Recording(3, random_state=0)
    seen.clear()
    est.fit(X)
    fitted = {k for k in vars(est) if k.endswith("_") or k == "_model"}
    assert fitted
    assert fitted <= set(seen), fitted - set(seen)
    reference = raso.KMeans(3, random_state=0).fit(X)
    np.testing.assert_array_equal(est.cluster_centers_, reference.cluster_centers_)


@pytest.mark.parametrize("refused", ["_model", "mean_", "components_"])
def test_an_overridden_setattr_that_raises_leaves_everything_old(refused: str) -> None:
    armed = [False]

    class Validating(raso.PCA):
        def __setattr__(self, name: str, value: object) -> None:
            if armed[0] and name == refused and value is not vars(self).get(name):
                raise ValueError(f"{name} refused")
            super().__setattr__(name, value)

    est = Validating(n_components=2).fit(X)
    before = dict(vars(est))
    armed[0] = True
    with pytest.raises(ValueError, match=f"{refused} refused"):
        est.fit(2.0 * X)
    assert set(vars(est)) == set(before)
    assert all(vars(est)[k] is before[k] for k in before)
    armed[0] = False
    est.fit(2.0 * X)
    np.testing.assert_allclose(est.mean_, (2.0 * X).mean(axis=0))


def test_an_ordinary_estimator_publishes_by_one_dict_update(monkeypatch) -> None:
    from test_transaction import (  # noqa: PLC0415  # ty: ignore[import-not-found]
        ESTIMATORS,
        methods,
    )

    def no_setters(*_args: object) -> list[tuple[str, object]]:
        raise AssertionError("an ordinary estimator went through setters")

    monkeypatch.setattr(_dr, "_set_one_by_one", no_setters)
    for make in ESTIMATORS.values():
        est = make()
        for method in methods(est):
            getattr(est, method)(X)


def test_an_instance_without_a_dict_is_refused_before_anything_changes() -> None:
    class Hidden(raso.PCA):
        @property
        def __dict__(self) -> dict[str, object]:
            raise AttributeError("__dict__")

    est = Hidden(n_components=2)
    with pytest.raises(AttributeError, match="no __dict__ to hold"):
        est.fit(X)
    assert not hasattr(est, "_model")
    # And the guard was released: the same refusal, not "already fitting".
    with pytest.raises(AttributeError, match="no __dict__ to hold"):
        est.fit(X)


# --- F6: the numpy crate initialises at import, not during a fit ------------------


def run(code: str) -> str:
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


PROBE = """
    import signal, sys
    import numpy as np
    code = np.lib.NumpyVersion.__init__.__code__
    def trace(frame, event, arg):
        if frame.f_code is code and event == "call":
            sys.settrace(None)
            signal.raise_signal(signal.SIGINT)
        return trace
"""


def test_a_first_fit_runs_no_numpy_version_check() -> None:
    # Codex's probe: a signal on entry to NumPy's version check during the
    # first fit in a process became a PanicException. The check now runs at
    # import, so the first fit never reaches it.
    out = run(
        PROBE
        + """
    import raso
    X = np.array([[1., 2.], [3., 5.], [7., 11.]])
    sys.settrace(trace)
    try:
        raso.PCA(n_components=1).fit(X)
        print("fit")
    except BaseException as err:
        print(type(err).__name__)
    finally:
        sys.settrace(None)
    raso.PCA(n_components=1).fit(X)
    print("refit")
    """
    )
    assert out.split() == ["fit", "refit"]


def test_a_signal_during_the_imports_numpy_initialisation_fails_the_import() -> None:
    out = run(
        PROBE
        + """
    sys.settrace(trace)
    try:
        import raso
        print("imported")
    except BaseException as err:
        print(type(err).__name__)
    finally:
        sys.settrace(None)
    import raso
    raso.PCA(n_components=1).fit(np.array([[1., 2.], [3., 5.], [7., 11.]]))
    print("second import and fit")
    """
    )
    assert out.split("\n")[:2] == ["KeyboardInterrupt", "second import and fit"]


# An "event" is one call of the trace function: a call, line, return or
# exception event in any Python frame that runs while the first fit runs
# (raso's Python code and any library Python code it reaches). The count is
# platform-dependent, so the test takes fractions of it. Tracing stops the
# moment the fit returns, so nothing after it (printing, for one: on Windows a
# pipe's codec is Python code) is counted or interrupted by the trace.
FIRST_FIT = """
    import signal, sys
    import numpy as np
    import raso
    X = np.array([[1., 2.], [3., 5.], [7., 11.]])
    k, n = {k}, [0]
    def trace(frame, event, arg):
        n[0] += 1
        if n[0] == k:
            sys.settrace(None)
            signal.raise_signal(signal.SIGINT)
        return trace
    est = raso.PCA(n_components=1)
    lines = []
    try:
        sys.settrace(trace)
        try:
            est.fit(X)
        finally:
            sys.settrace(None)
        lines.append("completed")
        for _ in range(3):  # the next opportunity to deliver a pending signal
            pass
        lines.append("no signal")
    except BaseException as err:
        lines.append("raised " + type(err).__module__ + "." + type(err).__name__)
    fitted = [hasattr(est, a) for a in ("_model", "components_", "mean_")]
    state = "new" if all(fitted) else "old" if not any(fitted) else "mixed"
    lines.append("state " + state)
    lines.append("events " + str(n[0]))
    est.fit(X)
    lines.append("refit")
    print("\\n".join(lines))
"""


def first_fit(k: int) -> list[str]:
    return run(FIRST_FIT.format(k=k)).splitlines()


@pytest.fixture(scope="module")
def first_fit_events() -> int:
    lines = first_fit(-1)
    assert lines[:2] == ["completed", "no signal"], lines
    return int(lines[3].split()[1])


@pytest.mark.parametrize("fraction", [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
def test_a_signal_anywhere_in_a_first_fit_is_a_keyboard_interrupt(
    first_fit_events: int, fraction: float
) -> None:
    # Before the fix most of a first fit's Python events (NumPy's own module
    # loading and version check) gave pyo3_runtime.PanicException. Now a
    # signal is never lost and never becomes another type: either the fit
    # raises KeyboardInterrupt, or (a signal at its very last event) it
    # completes and KeyboardInterrupt comes at the next opportunity; the
    # estimator is all old or all new either way, and fits again.
    k = max(1, round(fraction * first_fit_events))
    lines = first_fit(k)
    outcome = lines[:-3]
    assert outcome in (
        ["raised builtins.KeyboardInterrupt"],
        ["completed", "raised builtins.KeyboardInterrupt"],
    ), lines
    assert lines[-3] in ("state old", "state new"), lines
    assert lines[-1] == "refit", lines


def test_no_first_fit_imports_a_numpy_submodule() -> None:
    # A signal during a lazy import can leave a module half imported, and the
    # next fit failing; AgglomerativeClustering's np.unique imported numpy.ma.
    out = run(
        f"""
    import sys
    sys.path.insert(0, {str(Path(__file__).parent)!r})
    import numpy as np
    import raso
    from test_transaction import ESTIMATORS, X, methods
    before = set(sys.modules)
    for make in ESTIMATORS.values():
        est = make()
        for method in methods(est):
            getattr(est, method)(X)
    new = set(sys.modules) - before
    print(sorted(m for m in new if m.startswith("numpy")))
    """
    )
    assert out.strip() == "[]"


# --- F8: the commit point does not depend on the values being new ---------------

PARAMS = set(raso.PCA().get_params())
FITTED = [k for k in vars(raso.PCA(n_components=2).fit(X)) if k not in PARAMS]
SHARED = np.arange(3.0)
# The names a refit gives a new object (a setter can only refuse those).
_A = vars(raso.PCA(n_components=2).fit(X))
_B = vars(raso.PCA(n_components=2).fit(2.0 * X))
CHANGING = [k for k in FITTED if _A[k] is not _B[k]]


def hooked(names: list[str], extra: object = _dr._MISSING) -> type:
    """A PCA whose ``names`` are properties; ``fail[0]`` names one to refuse.

    The refused setter refuses only a new value, so its restore succeeds.
    ``extra``, if given, is published under ``extra_`` by every fit.
    """
    fail: list[str | None] = [None]

    def prop(name: str) -> property:
        key = "_saved_" + name

        def get(self: raso.PCA) -> object:
            return self.__dict__[key]

        def put(self: raso.PCA, value: object) -> None:
            if fail[0] == name and value is not self.__dict__.get(key):
                raise ValueError(f"{name} refused")
            self.__dict__[key] = value

        return property(get, put)

    body: dict[str, object] = {n: prop(n) for n in names}
    body["fail"] = fail
    if extra is not _dr._MISSING:

        def _fit(self: raso.PCA, x: np.ndarray, callback: Any) -> dict[str, object]:
            return {**raso.PCA._fit(self, x, callback), "extra_": extra}

        body["_fit"] = _fit
    return type("Hooked", (raso.PCA,), body)


def state_of(est: object, names: list[str]) -> dict[str, object]:
    return {**{n: getattr(est, n) for n in names}, **dict(vars(est))}


def refused_refit_leaves_everything_old(cls: Any, names: list[str]) -> None:
    for refused in [n for n in names if n in CHANGING]:
        est = cls(n_components=2).fit(X)
        before = state_of(est, names)
        cls.fail[0] = refused
        try:
            with pytest.raises(ValueError, match=f"{refused} refused"):
                est.fit(2.0 * X)
        finally:
            cls.fail[0] = None
        now = state_of(est, names)
        assert set(now) == set(before), refused
        changed = [k for k in before if now[k] is not before[k]]
        assert not changed, (refused, changed)


def test_hooks_roll_back_when_the_only_dict_value_is_unchanged() -> None:
    # Codex's case: every fitted name but n_features_in_ is a property, and
    # n_features_in_ is the same small int before and after.
    names = [n for n in FITTED if n != "n_features_in_"]
    refused_refit_leaves_everything_old(hooked(names), names)


@pytest.mark.parametrize(
    "extra", [None, "unchanged", SHARED], ids=["None", "str", "array"]
)
def test_hooks_roll_back_when_every_dict_value_is_unchanged(extra: object) -> None:
    refused_refit_leaves_everything_old(hooked(FITTED, extra), FITTED)


# --- F9: diagnostics never stop the restores or replace the error ---------------


class NoNotesError(ValueError):
    def add_note(self, _note: str) -> None:
        raise TypeError("no notes here")


class UnprintableError(LookupError):
    def __str__(self) -> str:
        raise RuntimeError("unprintable")


@pytest.mark.parametrize("case", ["error refuses notes", "restore error unprintable"])
def test_a_failing_diagnostic_does_not_stop_the_restores(case: str) -> None:
    behaviour: dict[str, Callable[[str, object], None]] = {}
    cls = three_properties(behaviour)
    order: list[str] = []
    for n in THREE:
        behaviour[n] = lambda name, _v: order.append(name)
    cls(n_components=2).fit(X)
    first, middle, last = order[:3]
    for n in THREE:
        del behaviour[n]
    est = cls(n_components=2).fit(X)
    old = {n: getattr(est, n) for n in THREE}
    raised = (
        NoNotesError("last refused")
        if case == "error refuses notes"
        else ValueError("last refused")
    )

    def refuse_new(name: str, value: object) -> None:
        if value is not old[name]:
            raise raised

    def refuse_restore(name: str, value: object) -> None:
        if value is old[name]:
            raise (
                LookupError("restore")
                if case == "error refuses notes"
                else UnprintableError()
            )

    behaviour[last] = refuse_new
    behaviour[middle] = refuse_restore
    with pytest.raises(ValueError, match="last refused") as caught:
        est.fit(2.0 * X)
    # The original error, unchanged in identity, and the restore after the
    # failing one still ran.
    assert caught.value is raised
    assert getattr(est, first) is old[first]
    assert getattr(est, last) is old[last]
    if case == "restore error unprintable":
        assert any("could not be shown" in n for n in caught.value.__notes__)
