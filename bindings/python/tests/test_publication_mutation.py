"""Publication cases a mutation pass found unpinned, and the mix a signal can
still leave on a subclass with slot-backed fitted attributes (a strict expected
failure).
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
from raso import _dr

X = np.random.default_rng(1).normal(size=(30, 3))


# --- Which names go through setters ------------------------------------------------


class OnlySet:
    def __set__(self, obj: object, value: object) -> None: ...


class OnlyDelete:
    def __delete__(self, obj: object) -> None: ...


class Plain:
    pass


def instance_with_set() -> Plain:
    value = Plain()
    setattr(value, "__set__", lambda *_: None)  # noqa: B010 on the instance
    return value


@pytest.mark.parametrize(
    ("attribute", "expected"),
    [
        (OnlySet(), ["name"]),
        (OnlyDelete(), ["name"]),
        (property(lambda _s: 0), ["name"]),
        (None, []),
        (lambda _s: 0, []),
        (instance_with_set(), []),
    ],
    ids=["set", "delete", "property", "none", "function", "instance-set"],
)
def test_only_data_descriptors_are_set_through(
    attribute: object, expected: list[str]
) -> None:
    owner = type("Owner", (), {"name": attribute})
    assert _dr._data_descriptors(owner, {"name": 0, "other": 0}) == expected


def test_the_first_class_in_the_mro_decides() -> None:
    base = type("Base", (), {"a": property(lambda _s: 0), "b": 1})
    child = type("Child", (base,), {"a": 1, "b": property(lambda _s: 0)})
    grandchild = type("Grandchild", (child,), {})
    assert _dr._data_descriptors(base, {"a": 0, "b": 0}) == ["a"]
    assert _dr._data_descriptors(child, {"a": 0, "b": 0}) == ["b"]
    assert _dr._data_descriptors(grandchild, {"a": 0, "b": 0}) == ["b"]


# --- Rollback -----------------------------------------------------------------------

NAMES = ("components_", "mean_", "explained_variance_")


def hooked_pca(hook: Callable[[str], None]) -> type[raso.PCA]:
    def stored(name: str) -> property:
        def get(self: raso.PCA) -> object:
            return self.__dict__["_saved_" + name]

        def put(self: raso.PCA, value: object) -> None:
            hook(name)
            self.__dict__["_saved_" + name] = value

        def drop(self: raso.PCA) -> None:
            del self.__dict__["_saved_" + name]

        return property(get, put, drop)

    return type("Hooked", (raso.PCA,), {name: stored(name) for name in NAMES})


@pytest.mark.parametrize("error", [ValueError, KeyboardInterrupt])
def test_every_name_already_set_is_restored_newest_first(
    error: type[BaseException],
) -> None:
    calls: list[str] = []
    armed = [False]

    def hook(name: str) -> None:
        if armed[0]:
            calls.append(name)
            if len(calls) == 3:
                raise error("third setter")

    est = hooked_pca(hook)().fit(X)
    before = [getattr(est, n) for n in NAMES]
    armed[0] = True
    with pytest.raises(error, match="third setter"):
        est.fit(2.0 * X)
    assert all(getattr(est, n) is old for n, old in zip(NAMES, before, strict=True))
    assert calls[-2:] == calls[:2][::-1]


def test_a_failing_restore_keeps_the_error_and_restores_the_rest() -> None:
    calls: list[str] = []
    armed = [False]

    def hook(name: str) -> None:
        if armed[0]:
            calls.append(name)
            if len(calls) == 3:
                raise ValueError("third setter")
            if len(calls) == 4:
                raise OSError("restore")

    est = hooked_pca(hook)().fit(X)
    before = {n: getattr(est, n) for n in NAMES}
    armed[0] = True
    with pytest.raises(ValueError, match="third setter"):
        est.fit(2.0 * X)
    assert getattr(est, calls[0]) is before[calls[0]]


def test_a_failed_first_fit_leaves_set_names_unset() -> None:
    calls: list[str] = []

    def hook(name: str) -> None:
        calls.append(name)
        if len(calls) == 3:
            raise ValueError("third setter")

    est = hooked_pca(hook)()
    with pytest.raises(ValueError, match="third setter"):
        est.fit(X)
    assert not [k for k in vars(est) if k.startswith("_saved_")]


# --- Replaced values are held until publication is complete -------------------------


def test_a_value_replaced_through_a_slot_dies_after_publication() -> None:
    class Slots(raso.PCA):
        __slots__ = ("components_",)

    est = Slots().fit(X)
    before = dict(vars(est))
    seen: list[bool] = []

    class Old(np.ndarray):
        def __del__(self) -> None:
            seen.append(any(vars(est)[k] is before[k] for k in ("_model", "mean_")))

    est.components_ = est.components_.view(Old)
    est.fit(2.0 * X)
    assert seen == [False]


@pytest.mark.parametrize("attribute", ["_model", "n_features_in_"])
def test_a_replaced_value_that_is_not_an_array_is_held_too(attribute: str) -> None:
    est = raso.PCA().fit(X)
    before = dict(vars(est))
    others = ("_model", "components_", "mean_")
    seen: list[bool] = []

    class Old(int):
        def __del__(self) -> None:
            seen.append(
                any(vars(est)[k] is before[k] for k in others if k != attribute)
            )

    setattr(est, attribute, Old(3))
    est.fit(2.0 * X)
    assert seen == [False]


def test_an_instance_without_a_dict_is_refused_before_any_setter() -> None:
    calls: list[str] = []
    base: Any = hooked_pca(calls.append)

    class Hidden(base):
        @property
        def __dict__(self) -> dict[str, object]:
            raise AttributeError("__dict__")

    with pytest.raises(AttributeError, match="no __dict__ to hold"):
        Hidden().fit(X)
    assert calls == []


# --- NumPy is initialised at import ---------------------------------------------------


def test_a_first_fit_runs_the_same_python_as_a_later_one() -> None:
    import subprocess  # noqa: PLC0415

    code = """
import sys, numpy as np, raso
X = np.random.default_rng(0).normal(size=(24, 3))
def events():
    seen = [0]
    def trace(frame, event, arg):
        seen[0] += 1
        return trace
    est = raso.PCA()
    sys.settrace(trace)
    est.fit(X)
    sys.settrace(None)
    return seen[0]
print(events(), events())
"""
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    ).stdout.split()
    assert out[0] == out[1]


# --- Still open ------------------------------------------------------------------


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


def test_a_signal_during_publication_leaves_a_slot_backed_estimator_unmixed() -> None:
    class Slots(raso.KMeans):
        __slots__ = ("cluster_centers_", "labels_")

    names = ("_model", "cluster_centers_", "labels_")
    mixed: list[tuple[str, int]] = []
    for function in (_dr._Estimator._publish, _dr._set_one_by_one):
        source, first = inspect.getsourcelines(function)
        filename = function.__code__.co_filename
        for line in range(first, first + len(source)):
            occurrence = 1
            while True:
                est: Any = Slots(3, random_state=0).fit(X)
                before = [getattr(est, n) for n in names]
                hit = signal_at(filename, line, occurrence)
                try:
                    est.fit(2.0 * X)
                except KeyboardInterrupt:
                    pass
                finally:
                    sys.settrace(None)
                moved = {
                    getattr(est, n) is not old
                    for n, old in zip(names, before, strict=True)
                }
                if len(moved) > 1:
                    mixed.append((function.__name__, line))
                if not hit:
                    break
                occurrence += 1
    assert not mixed
