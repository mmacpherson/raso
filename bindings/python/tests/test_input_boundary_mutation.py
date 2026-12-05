"""The input boundary, case by case: the branches ``test_input_boundary.py``
leaves unchecked, and inputs that the stated policy rejects but that still get
through (marked as expected failures, strictly, so a fix shows up).
"""

from __future__ import annotations

import datetime
import importlib
import os
import subprocess
import sys
import textwrap
import threading
import warnings
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from raso import KMeans, _input
from raso._input import as_f64


def optional(module: str) -> ModuleType:
    """Import ``module``, or skip; with RASO_REQUIRE_OPTIONAL=1 (make and CI),
    a missing pandas, polars, pyarrow or SciPy fails instead, so these cases cannot
    silently stop running."""
    if os.environ.get("RASO_REQUIRE_OPTIONAL") == "1":
        return importlib.import_module(module)
    return pytest.importorskip(module)


COMPLEX = "Complex data is not supported"
STRINGS = "String data is not supported"
DATES = "Datetime and timedelta data is not supported"
BYTES = "Bytes and byte buffers are not supported"


def holding(element: object, at: int = -1) -> np.ndarray:
    """A 3 x 2 object array of floats with ``element`` at one place."""
    out = np.arange(6.0).reshape(3, 2).astype(object)
    out.flat[at] = element
    return out


def zero_d(element: object) -> np.ndarray:
    out = np.empty((), dtype=object)
    out[()] = element
    return out


def rejected(value: object, message: str, name: str = "X") -> str:
    with pytest.raises(ValueError, match=message) as caught:
        as_f64(value, name)
    assert type(caught.value) is ValueError
    return str(caught.value)


@pytest.mark.parametrize(
    ("element", "message"),
    [
        (np.complex64(1 + 2j), COMPLEX),
        (b"1.5", BYTES),
        (np.datetime64("2020-01-01"), DATES),
        (np.timedelta64(3, "s"), DATES),
        (datetime.date(2020, 1, 1), DATES),
        (datetime.timedelta(seconds=3), DATES),
        (np.array(1 + 2j), COMPLEX),
    ],
    ids=["complex64", "bytes", "datetime64", "timedelta64", "date", "timedelta", "0d"],
)
def test_an_element_anywhere_in_an_object_array_is_rejected(element, message) -> None:
    for at in (0, -1):
        assert "(in " not in rejected(holding(element, at), message)
        assert "(in means_init)" in rejected(
            holding(element, at), message, "means_init"
        )


def test_structured_data_is_named_as_such() -> None:
    structured = np.zeros((3,), dtype=[("a", "f8"), ("b", "f8")])
    rejected(structured, "X must be a numeric array, not structured data")


class Raises:
    def __init__(self, error: type[Exception]) -> None:
        self.error = error

    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
        raise self.error("from __array__")


@pytest.mark.parametrize("error", [TypeError, ValueError, OverflowError])
def test_a_failing_array_protocol_is_a_named_value_error(error) -> None:
    rejected(Raises(error), "init must be a numeric array: from __array__", "init")


@pytest.mark.parametrize(
    "value",
    [[[1.0, object()]], [[1.0, 10**400]], holding(np.array([1.0, 2.0]))],
    ids=["object", "OverflowError", "nested array"],
)
def test_a_failing_conversion_is_a_named_value_error(value) -> None:
    rejected(value, "init must be a numeric array: ", "init")


def test_a_complex_array_inside_an_object_array_is_complex() -> None:
    rejected(holding(np.array([1 + 2j])), COMPLEX, "init")


def test_an_initial_array_that_cannot_convert_is_named() -> None:
    estimator = KMeans(2, init=[[1.0], [object()]])
    with pytest.raises(ValueError, match="init must be a numeric array"):
        estimator.fit(np.arange(8.0).reshape(8, 1))


# --- Inputs that converted silently at b2c0e3f ------------------------------------


class ArrayOfMasked:
    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
        return np.ma.masked_array([[1.0, 2.0]], mask=[[False, True]])


@pytest.mark.parametrize(
    "value",
    [
        [np.ma.masked_array([1.0, 2.0], mask=[False, True]), [3.0, 4.0]],
        ArrayOfMasked(),
    ],
    ids=["list of masked rows", "__array__ returning masked"],
)
def test_a_mask_is_never_dropped(value) -> None:
    rejected(value, "Masked arrays are not supported")


@pytest.mark.parametrize(
    ("element", "message"),
    [
        (np.array("1.5"), STRINGS),
        (zero_d("1.5"), STRINGS),
        (np.array(np.datetime64("2020-01-01")), DATES),
        (bytearray(b"1.5"), BYTES),
        (memoryview(b"1.5"), BYTES),
    ],
    ids=["0d string", "0d object string", "0d datetime", "bytearray", "memoryview"],
)
def test_nothing_in_an_object_array_is_parsed(element, message) -> None:
    rejected(holding(element), message)


@pytest.mark.parametrize(
    "value",
    [[bytearray(b"12"), bytearray(b"34")], memoryview(b"1234").cast("B", (2, 2))],
    ids=["bytearray rows", "memoryview of bytes"],
)
def test_bytes_do_not_become_their_codes(value) -> None:
    rejected(value, BYTES)


def test_a_polars_date_column_does_not_become_a_day_count() -> None:
    pl = optional("polars")
    frame = pl.DataFrame({"a": [datetime.date(2020, 1, 1)], "b": [1.0]})
    rejected(frame, DATES)


# --- The conversion must leave the caller's process as it was -------------------


def test_overlapping_conversions_leave_the_warning_filters(monkeypatch) -> None:
    # ``warnings.catch_warnings`` restores a process-wide list. Two threads
    # that enter in the order A, B and leave in the order A, B restore B's
    # copy, taken while A's "error" filter was in place.
    real = np.ascontiguousarray
    entered = {name: threading.Event() for name in "AB"}
    leave = {name: threading.Event() for name in "AB"}

    def held(*args: Any, **kwargs: Any) -> np.ndarray:
        name = threading.current_thread().name
        entered[name].set()
        assert leave[name].wait(10)
        return real(*args, **kwargs)

    with warnings.catch_warnings():
        before = list(warnings.filters)
        monkeypatch.setattr(_input.np, "ascontiguousarray", held)
        threads = {
            n: threading.Thread(target=as_f64, args=([[1.0]],), name=n) for n in "AB"
        }
        for name in "AB":
            threads[name].start()
            assert entered[name].wait(10)
        for name in "AB":
            leave[name].set()
            threads[name].join(10)
        assert list(warnings.filters) == before


def test_a_fit_does_not_make_the_callers_warnings_repeat() -> None:
    # A fresh interpreter: a warning with the default action shows once per
    # place, until something resets the registries.
    script = textwrap.dedent(
        """
        import warnings
        from raso import PCA
        def noisy():
            warnings.warn("careful", UserWarning)
        for _ in range(3):
            noisy()
            PCA(n_components=1).fit([[0.0, 1.0], [1.0, 0.0], [2.0, 2.0]])
        """
    )
    run = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    )
    assert run.stderr.count("UserWarning: careful") == 1
