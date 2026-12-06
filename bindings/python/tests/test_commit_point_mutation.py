"""The commit point of hooked publication: cases a mutation pass found unpinned,
and the one a hook can still fool (a strict expected failure).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

import raso
from raso import _dr

X = np.random.default_rng(1).normal(size=(30, 3))
PARAMS = set(raso.PCA().get_params())
FITTED = [k for k in vars(raso.PCA(n_components=2).fit(X)) if k not in PARAMS]


class AroundUpdate(dict[str, object]):
    """An instance dict whose update is interrupted just before or just after."""

    when: str | None = None

    def update(self, *args, **kwargs) -> None:
        if self.when == "before":
            raise KeyboardInterrupt
        super().update(*args, **kwargs)
        if self.when == "after":
            raise KeyboardInterrupt


Setter = Callable[[object, str, object], None]


def hooked(names: list[str], also: Setter | None = None, extra: bool = False) -> type:
    """A PCA whose ``names`` are properties; ``also`` runs inside each setter."""

    def prop(name: str) -> property:
        key = "_saved_" + name

        def put(self: raso.PCA, value: object) -> None:
            if also is not None:
                also(self, name, value)
            self.__dict__[key] = value

        def drop(self: raso.PCA) -> None:
            del self.__dict__[key]

        return property(lambda self: self.__dict__[key], put, drop)

    body: dict[str, object] = {n: prop(n) for n in names}
    if extra:

        def _fit(self: raso.PCA, x: np.ndarray, callback: Any) -> dict[str, object]:
            return {**raso.PCA._fit(self, x, callback), "extra_": None}

        body["_fit"] = _fit
    return type("Hooked", (raso.PCA,), body)


def fitted_state(est: object) -> dict[str, object]:
    state = {k: v for k, v in vars(est).items() if k not in PARAMS}
    return {k.removeprefix("_saved_"): v for k, v in state.items()}


def interrupted_fit(est: raso.PCA, when: str, data: np.ndarray) -> None:
    box = AroundUpdate(vars(est))
    est.__dict__ = box
    box.when = when
    with pytest.raises(KeyboardInterrupt):
        est.fit(data)
    box.when = None


ONE_PLAIN = [n for n in FITTED if n != "mean_"]


@pytest.mark.parametrize("when", ["before", "after"])
def test_an_interrupt_around_the_update_leaves_all_old_or_all_new(when: str) -> None:
    est = hooked(ONE_PLAIN)(n_components=2).fit(X)
    old = fitted_state(est)
    interrupted_fit(est, when, 2.0 * X)
    now = fitted_state(est)
    if when == "before":
        assert all(now[k] is old[k] for k in old)
    else:
        new = ("_model", "components_", "mean_", "explained_variance_")
        assert not [k for k in new if now[k] is old[k]]


def test_an_interrupt_after_a_first_update_that_adds_a_none_is_committed() -> None:
    est = hooked(FITTED, extra=True)(n_components=2)
    interrupted_fit(est, "after", X)
    assert set(fitted_state(est)) == {*FITTED, "extra_"}


def test_an_interrupt_before_a_first_update_that_adds_a_none_leaves_nothing() -> None:
    est = hooked(FITTED, extra=True)(n_components=2)
    interrupted_fit(est, "before", X)
    assert not fitted_state(est)


def early_write(plain_names: list[str], written: str) -> list[str]:
    """Names still new after a refused refit whose setter wrote ``written`` early."""
    names = [n for n in FITTED if n not in plain_names]
    new_value: dict[str, object] = {}
    armed = [False]
    refused = "explained_variance_ratio_"  # hooked, set last, always new
    count = [0]

    def also(self: object, name: str, value: object) -> None:
        if not armed[0]:
            return
        count[0] += 1
        if count[0] == 1:
            vars(self)[written] = new_value[written]
        if name == refused and value is not vars(self).get("_saved_" + name):
            raise ValueError("refused")

    cls = hooked(names, also)
    est = cls(n_components=2).fit(X)
    old = fitted_state(est)
    real = raso.PCA._fit

    def remember(self: raso.PCA, x: np.ndarray, callback: Any) -> dict[str, object]:
        fitted = real(self, x, callback)
        new_value[written] = fitted[written]
        return fitted

    setattr(cls, "_fit", remember)  # noqa: B010 replaced per test
    armed[0] = True
    with pytest.raises(ValueError, match="refused"):
        est.fit(2.0 * X)
    now = fitted_state(est)
    return [k for k in names if now[k] is not old[k]]


def test_one_plain_value_written_early_among_several_does_not_commit() -> None:
    assert early_write(["mean_", "explained_variance_"], "mean_") == []


def test_the_only_plain_value_written_early_does_not_commit() -> None:
    assert early_write(["mean_"], "mean_") == []


# --- Diagnostics -------------------------------------------------------------


class BadStrError(Exception):
    def __str__(self) -> str:
        raise KeyError("unprintable")


class RefusesNotesError(ValueError):
    def add_note(self, _note: str) -> None:
        raise RuntimeError("no notes")


def test_a_note_names_the_attribute_the_type_and_the_message() -> None:
    error = ValueError("first")
    _dr._note(error, "mean_", OSError("disk"))
    (note,) = error.__notes__
    assert "'mean_'" in note
    assert "OSError: disk" in note


def test_an_unprintable_failure_is_still_noted_by_type() -> None:
    error = ValueError("first")
    _dr._note(error, "mean_", BadStrError())
    (note,) = error.__notes__
    assert "BadStrError (its message could not be shown)" in note


def test_an_error_refusing_notes_in_any_way_is_left_alone() -> None:
    _dr._note(RefusesNotesError("first"), "mean_", OSError("disk"))
