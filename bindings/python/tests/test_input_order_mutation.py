"""Order and guard cases in the input classification that a mutation pass found
unpinned, and two faults still open (strict expected failures).
"""

import numbers
import sys

import numpy as np
import pytest

from raso._input import as_f64

ROW = [3.0, 4.0]


@pytest.mark.skipif(sys.version_info < (3, 12), reason="__buffer__ is 3.12")
def test_a_keyed_buffer_exporter_is_a_buffer_not_a_mapping() -> None:
    class Keyed:
        def keys(self):
            return [0]

        def __getitem__(self, key):
            return 7.0

        def __buffer__(self, flags):
            return np.array([1.0, 2.0]).data

    np.testing.assert_array_equal(as_f64(Keyed()), [1.0, 2.0])
    np.testing.assert_array_equal(as_f64([Keyed(), ROW]), [[1.0, 2.0], ROW])


@pytest.mark.parametrize("base", [list, tuple])
def test_a_list_or_tuple_subclass_that_converts_to_masked_is_refused(base) -> None:
    class Converts(base):
        def __array__(self, dtype=None, copy=None):
            return np.ma.masked_array([1.0, 9.0], mask=[False, True])

    with pytest.raises(ValueError, match="Masked arrays"):
        as_f64([Converts([9.0, 9.0]), ROW])


def test_a_subclass_row_cannot_hide_a_datetime_dtype() -> None:
    class Lie(np.ndarray):
        @property
        def dtype(self):
            return np.dtype("float64")

    row = np.array([1, 2], "datetime64[ns]").view(Lie)
    with pytest.raises(ValueError, match="Datetime"):
        as_f64([row, ROW])


@pytest.mark.parametrize("where", ["class", "instance"])
def test_a_sequence_with_a_keys_attribute_that_is_not_a_method_converts(where) -> None:
    class Rows:
        def __len__(self):
            return 2

        def __getitem__(self, index):
            return [1.0, 2.0][index]

    value = Rows()
    if where == "class":
        setattr(Rows, "keys", ("a",))  # noqa: B010 the attribute is the point
    else:
        setattr(value, "keys", lambda: [0])  # noqa: B010
    np.testing.assert_array_equal(as_f64(value), [1.0, 2.0])


def test_a_self_referential_list_gets_the_same_error_at_any_stack_depth() -> None:
    loop: list[object] = []
    loop.append(loop)

    def at(n: int) -> object:
        return at(n - 1) if n else as_f64(loop)

    for depth in range(8):
        with pytest.raises(ValueError, match="nested too deeply"):
            at(depth)


def test_a_registered_number_that_converts_to_masked_is_refused_in_a_list() -> None:
    class Converts:
        def __array__(self, dtype=None, copy=None):
            return np.ma.masked_array([1.0, 9.0], mask=[False, True])

    numbers.Number.register(Converts)
    with pytest.raises(ValueError, match="Masked arrays"):
        as_f64([Converts(), ROW])
