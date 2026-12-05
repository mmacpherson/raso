"""Cases a mutation pass over raso._input found unpinned, and inputs that still
get past the stated boundary (strict expected failures).
"""

from __future__ import annotations

import array
import ctypes
import datetime
import importlib
import numbers
import os
import pickle
import sys
import types
from types import ModuleType

import numpy as np
import pytest

from raso._input import as_f64

BYTES = "Bytes and byte buffers are not supported"
COMPLEX = "Complex data is not supported"
DATES = "Datetime and timedelta data is not supported"
MASKED = "Masked arrays are not supported"
STRINGS = "String data is not supported"

ROWS = np.array([[1.0, 2.0], [3.0, 4.0]])
ROW = [3.0, 4.0]


def optional(module: str) -> ModuleType:
    if os.environ.get("RASO_REQUIRE_OPTIONAL") == "1":
        return importlib.import_module(module)
    return pytest.importorskip(module)


def as_view(value: object) -> memoryview:
    """A memoryview of an ndarray. NumPy's stubs for Python 3.11 do not
    declare the buffer protocol, which ndarray implements."""
    return memoryview(value)  # ty: ignore[invalid-argument-type]


def rejected(value: object, message: str) -> None:
    with pytest.raises(ValueError, match=message) as caught:
        as_f64(value)
    assert type(caught.value) is ValueError


def masked_row() -> np.ma.MaskedArray:
    return np.ma.masked_array([1.0, 999.0], mask=[False, True])


def object_pair(element: object) -> np.ndarray:
    out = np.empty(2, dtype=object)
    out[0], out[1] = element, 1.0
    return out


# --- Buffers -------------------------------------------------------------------


def test_buffers_with_a_byte_order_prefix_convert() -> None:
    values = (ctypes.c_double * 3)(1, 2, 3)
    assert memoryview(values).format[0] in "<>"
    np.testing.assert_array_equal(as_f64(values), [1.0, 2.0, 3.0])


@pytest.mark.parametrize("code", ["n", "N"])
def test_size_formats_convert_when_the_owner_is_numeric(code: str) -> None:
    raw = as_view(np.arange(3, dtype=np.int64)).cast("B")
    view = raw.cast(code)  # ty: ignore[no-matching-overload]
    np.testing.assert_array_equal(as_f64(view), [0.0, 1.0, 2.0])


@pytest.mark.parametrize(
    "make",
    [
        lambda: as_view(np.arange(3, dtype=np.uint8)).cast("c"),
        lambda: (ctypes.c_char * 2)(b"1", b"2"),
        lambda: ctypes.create_unicode_buffer("12"),
        # "w" arrived in Python 3.13; "u" is the same wide-character code
        # before it (deprecated in 3.13).
        lambda: array.array("w" if sys.version_info >= (3, 13) else "u", "12"),  # ty: ignore[deprecated]
    ],
    ids=["c-cast", "ctypes-char", "ctypes-wchar", "array-w"],
)
def test_text_formats_are_named_as_bytes(make) -> None:
    rejected(make(), BYTES)


@pytest.mark.parametrize("dtype", [np.complex64, np.clongdouble])
def test_every_complex_format_is_named_complex(dtype) -> None:
    rejected(as_view(np.ones(2, dtype=dtype)), COMPLEX)


def test_a_pointer_format_is_refused_as_a_format() -> None:
    rejected((ctypes.c_void_p * 2)(1, 2), "not a buffer of format")


def test_a_buffer_exporter_is_inspected_like_a_memoryview() -> None:
    rejected(pickle.PickleBuffer(b"12"), BYTES)
    rejected(pickle.PickleBuffer(masked_row()), MASKED)  # ty: ignore[invalid-argument-type]


def test_a_view_nested_behind_an_exporter_is_followed() -> None:
    # CPython 3.11 segfaults when the garbage collector frees a PickleBuffer
    # that wraps a memoryview as part of a reference cycle, without raso:
    # `c = [pickle.PickleBuffer(memoryview(b"12"))]; c.append(c); del c;
    # gc.collect()` crashed 3.11.14 and did not crash the 3.12.12, 3.13.11,
    # 3.14.3 or 3.15.0 builds tested (related report: CPython gh-122306). A
    # retained exception forms such a cycle: pytest.raises keeps raso's
    # ValueError, and its traceback frames, raso's included, hold the buffer.
    # So this test catches the error itself and lets it go: no cycle forms.
    buffer = pickle.PickleBuffer(memoryview(b"12"))
    try:
        as_f64(buffer)
    except ValueError as error:
        message = str(error)
    else:
        message = "accepted"
    del buffer
    assert message.startswith(BYTES), message


# --- Self-converting sequences and sparse names -------------------------------


@pytest.mark.parametrize("protocol", ["__array_interface__", "__array_struct__"])
def test_an_array_protocol_wins_over_the_sequence_protocol(protocol: str) -> None:
    data = ROWS.copy()

    class Both:
        def __len__(self) -> int:
            return 2

        def __getitem__(self, index):
            if index >= 2:
                raise IndexError
            return bytearray(b"12")

    setattr(Both, protocol, property(lambda _self: getattr(data, protocol)))
    np.testing.assert_array_equal(as_f64(Both()), ROWS)


def test_a_class_merely_named_like_a_sparse_base_converts() -> None:
    class sparray:  # noqa: N801
        def __array__(self, dtype=None, copy=None):
            return ROWS.copy()

    np.testing.assert_array_equal(as_f64(sparray()), ROWS)


def test_nested_lists_of_strings_are_named_strings() -> None:
    rejected([["1", "2"]], STRINGS)


# --- polars --------------------------------------------------------------------


def test_polars_booleans_convert() -> None:
    pl = optional("polars")
    np.testing.assert_array_equal(
        as_f64(pl.DataFrame({"a": [True, False], "b": [2.0, 4.0]})),
        [[1.0, 2.0], [0.0, 4.0]],
    )
    np.testing.assert_array_equal(as_f64(pl.Series([True, False])), [1.0, 0.0])


def test_every_polars_column_is_checked() -> None:
    pl = optional("polars")
    rejected(pl.DataFrame({"x": [1.0], "d": [datetime.date(2020, 1, 1)]}), DATES)
    rejected(pl.DataFrame({"n": [None, None], "x": [1.0, 2.0]}), "column of type Null")


def test_a_polars_frame_inside_a_list_is_checked() -> None:
    pl = optional("polars")
    rejected([pl.DataFrame({"d": [datetime.date(2020, 1, 1)], "x": [1.0]})], DATES)


def test_a_polars_nanosecond_series_inside_a_list_is_refused() -> None:
    pl = optional("polars")
    series = pl.Series([1, 2], dtype=pl.Int64).cast(pl.Datetime("ns"))
    rejected([series, ROW], DATES)


# --- Object elements -----------------------------------------------------------


def test_none_na_and_numpy_bools_are_judged_as_stated() -> None:
    np.testing.assert_array_equal(as_f64([[None, 1.0]]), [[np.nan, 1.0]])
    np.testing.assert_array_equal(as_f64(object_pair(np.True_)), [1.0, 1.0])
    pd = optional("pandas")
    np.testing.assert_array_equal(as_f64(object_pair(pd.NA)), [np.nan, 1.0])


def test_a_foreign_natype_is_not_missing() -> None:
    class NAType:
        pass

    rejected(object_pair(NAType()), "holds NAType values")


@pytest.mark.parametrize("error", [TypeError, ValueError])
def test_a_real_number_that_cannot_convert_raises_value_error(error) -> None:
    class Stubborn(numbers.Real):
        def __float__(self) -> float:
            raise error("no")

    Stubborn.__abstractmethods__ = frozenset()
    stubborn = Stubborn()  # ty: ignore[abstract-class-instantiation]
    rejected(object_pair(stubborn), "must be a numeric array: no")


def test_element_messages_name_what_was_found() -> None:
    class Complexish:
        pass

    numbers.Complex.register(Complexish)
    rejected(object_pair(Complexish()), COMPLEX)
    rejected(object_pair(datetime.time(1)), DATES)
    rejected(object_pair(np.ma.array(1.0, mask=True)), MASKED)
    rejected(object_pair(np.array([None, "a"], dtype=object)), STRINGS)


# --- Still accepted ------------------------------------------------------------

NANOSECONDS = np.array(["2020-01-01", "2020-01-02"], dtype="datetime64[ns]")
DURATIONS = np.array([5, 6], dtype="timedelta64[ns]")


class Converts:
    def __init__(self, data: np.ndarray) -> None:
        self.data = data

    def __array__(self, dtype=None, copy=None):
        return self.data


@pytest.mark.parametrize(
    "item",
    [NANOSECONDS, DURATIONS, Converts(NANOSECONDS), Converts(DURATIONS)],
    ids=["datetime-array", "timedelta-array", "datetime-array()", "timedelta-array()"],
)
def test_a_nanosecond_row_beside_a_float_row_is_refused(item) -> None:
    rejected([item, ROW], DATES)


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda: pickle.PickleBuffer(b"12"), BYTES),
        (lambda: pickle.PickleBuffer(masked_row()), MASKED),  # ty: ignore[invalid-argument-type]
    ],
    ids=["bytes", "masked"],
)
def test_a_buffer_exporter_inside_a_list_is_inspected(make, message: str) -> None:
    rejected([make(), ROW], message)


def test_an_instance_array_method_inside_a_list_is_inspected() -> None:
    item = types.SimpleNamespace()
    item.__array__ = lambda dtype=None, copy=None: masked_row()
    rejected([item, ROW], MASKED)


def test_a_self_referential_list_raises_value_error() -> None:
    loop: list[object] = []
    loop.append(loop)
    with pytest.raises(ValueError):
        as_f64(loop)
