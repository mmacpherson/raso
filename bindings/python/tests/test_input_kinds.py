"""The input boundary by kind of input: containers, buffers, array subclasses,
dataframe libraries, and the numpy.ma import race (PR #34 review, F1 to F5).
"""

from __future__ import annotations

import array
import datetime
import importlib
import inspect
import os
import pickle
import subprocess
import sys
import textwrap
from collections import ChainMap, OrderedDict, UserDict, UserList, deque
from collections.abc import Mapping, Sequence
from decimal import Decimal
from types import MappingProxyType, ModuleType

import numpy as np
import pytest

from raso import PCA, TSNE, KMeans
from raso._input import as_2d_f64, as_f64

COMPLEX = "Complex data is not supported"
DATES = "Datetime and timedelta data is not supported"
MASKED = "Masked arrays are not supported"
BYTES = "Bytes and byte buffers are not supported"
SPARSE = "Sparse matrices are not supported"

ROWS = [[1.0, 2.0], [3.0, 4.0], [5.0, 7.0]]
EXPECTED = np.array(ROWS)


def optional(module: str) -> ModuleType:
    """Import ``module``, or skip; with RASO_REQUIRE_OPTIONAL=1 (make and CI),
    a missing optional library fails instead, so these cases keep running."""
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


# --- Containers: every sequence NumPy iterates is scanned like a list ---------------


class Rows(Sequence[object]):
    """A collections.abc.Sequence of its own."""

    def __init__(self, rows: Sequence[object]) -> None:
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


class DuckRows:
    """Only __len__ and __getitem__: NumPy still iterates it."""

    def __init__(self, rows: Sequence[object]) -> None:
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


CONTAINERS = {
    "list": list,
    "tuple": tuple,
    "UserList": UserList,
    "deque": deque,
    "Sequence": Rows,
    "duck-typed": DuckRows,
}


@pytest.mark.parametrize("kind", list(CONTAINERS))
def test_every_container_kind_converts_numbers(kind: str) -> None:
    wrap = CONTAINERS[kind]
    value = wrap([wrap(row) for row in ROWS])
    np.testing.assert_array_equal(as_f64(value), EXPECTED)


@pytest.mark.parametrize("kind", list(CONTAINERS))
def test_every_container_kind_is_scanned_for_masked_rows(kind: str) -> None:
    rejected(CONTAINERS[kind]([masked_row(), [3.0, 4.0]]), MASKED)


@pytest.mark.parametrize("kind", list(CONTAINERS))
def test_every_container_kind_is_scanned_for_byte_rows(kind: str) -> None:
    rejected(CONTAINERS[kind]([bytearray(b"12"), bytearray(b"34")]), BYTES)
    rejected(CONTAINERS[kind]([[1.0, 2.0], memoryview(b"34")]), BYTES)


def test_a_range_converts() -> None:
    np.testing.assert_array_equal(as_f64(range(4)), np.arange(4.0))


def test_masks_are_found_at_any_depth_and_through_array_protocols() -> None:
    rejected([[masked_row()]], MASKED)
    rejected(UserList([UserList([masked_row()])]), MASKED)

    class ReturnsMasked:
        def __array__(self, dtype=None, copy=None):
            return masked_row()

    rejected([ReturnsMasked(), [3.0, 4.0]], MASKED)
    rejected(ReturnsMasked(), MASKED)


def test_a_container_that_cannot_be_iterated_is_refused_by_name() -> None:
    class Broken:
        def __len__(self) -> int:
            return 2

        def __getitem__(self, index):
            raise RuntimeError("unreadable")

    with pytest.raises(ValueError, match="cannot inspect a Broken container"):
        as_f64(Broken())


# --- Buffers: numeric formats only, and the owner is checked ------------------------

NUMERIC_DTYPES = [
    np.bool_,
    np.int8,
    np.uint8,
    np.int16,
    np.uint16,
    np.int32,
    np.uint32,
    np.int64,
    np.uint64,
    np.float16,
    np.float32,
    np.float64,
    np.longdouble,
]


@pytest.mark.parametrize("dtype", NUMERIC_DTYPES, ids=lambda d: np.dtype(d).name)
def test_every_numeric_memoryview_format_converts(dtype) -> None:
    source = (np.arange(6).reshape(3, 2) % 2).astype(dtype)
    view = as_view(source)
    np.testing.assert_array_equal(as_f64(view), source.astype(np.float64))


def test_a_long_double_memoryview_converts() -> None:
    # F5: format "g" where the platform exports long double.
    view = as_view(np.ones((2, 2), dtype=np.longdouble))
    if view.format.lstrip("@=<>!") != "g":
        pytest.skip(f"this platform exports long double as {view.format!r}")
    np.testing.assert_array_equal(as_f64(view), np.ones((2, 2)))


@pytest.mark.parametrize("code", list("bBhHiIlLqQfd"))
def test_numeric_array_module_buffers_convert(code: str) -> None:
    np.testing.assert_array_equal(as_f64(array.array(code, [1, 2, 3])), [1.0, 2.0, 3.0])


def test_text_and_complex_buffers_are_refused() -> None:
    rejected(memoryview(b"1234"), BYTES)
    rejected(memoryview(bytearray(b"1234")).cast("B", (2, 2)), BYTES)
    rejected(as_view(np.ones(2, dtype=np.complex128)), COMPLEX)


def test_a_numeric_memoryview_of_a_masked_array_is_refused() -> None:
    # F1: the format is numeric; the owner is masked.
    owner = np.ma.masked_array([[1.0, 999.0], [3.0, 4.0]], mask=[[0, 1], [0, 0]])
    rejected(as_view(owner), MASKED)
    with pytest.raises(ValueError, match=MASKED):
        PCA(n_components=1).fit(as_view(owner))


# --- ndarray subclasses: the storage dtype decides ------------------------------------


class WrongDtype(np.ndarray):
    @property
    def dtype(self) -> np.dtype:
        return np.dtype("float64")


class WrongView(WrongDtype):
    def view(self, *_args, **_kwargs):
        return np.zeros((2, 2))


def test_a_subclass_cannot_misstate_its_dtype() -> None:
    # F3: complex storage behind a float64 dtype property, and a lying view().
    data = np.array([[1 + 2j, 2], [3, 4]])
    for cls in (WrongDtype, WrongView):
        rejected(data.view(cls), COMPLEX)
        with pytest.raises(ValueError, match=COMPLEX):
            PCA(n_components=1).fit(data.view(cls))


@pytest.mark.filterwarnings("ignore::PendingDeprecationWarning")  # np.matrix
def test_a_plain_float64_array_is_returned_without_a_copy() -> None:
    x = np.random.default_rng(0).normal(size=(100, 5))
    assert as_f64(x) is x
    matrix = np.asmatrix(x)
    out = as_f64(matrix)
    assert type(out) is np.ndarray
    assert np.shares_memory(out, x)


# --- Dataframe libraries, recognised through the class hierarchy ---------------------


def test_a_polars_subclass_with_a_date_column_is_refused() -> None:
    # F2.
    pl = optional("polars")

    class Frame(pl.DataFrame):
        pass

    frame = Frame({"date": [datetime.date(2020, 1, 1)] * 3, "x": [1.0, 2.0, 3.0]})
    rejected(frame, DATES)
    numeric = Frame({"a": [1.0, 3.0, 5.0], "b": [2.0, 4.0, 7.0]})
    np.testing.assert_array_equal(as_f64(numeric), EXPECTED)


def test_a_polars_string_column_is_refused() -> None:
    pl = optional("polars")
    frame = pl.DataFrame({"s": ["1", "2", "3"], "x": [1.0, 2.0, 3.0]})
    rejected(frame, "X has a column of type String, which is not numeric")


def test_numpy_variable_width_strings_get_the_string_message() -> None:
    string_dtype = getattr(np.dtypes, "StringDType", None)
    if string_dtype is None:
        pytest.skip("this NumPy has no StringDType")
    strings = np.array([["1.5", "2.0"]], dtype=string_dtype())
    assert strings.dtype.kind == "T"
    rejected(strings, "String data is not supported; convert it to numbers first")
    with pytest.raises(ValueError, match=r"String data .* \(in init\)"):
        as_f64(strings, "init")


def test_the_2d_shape_error_names_the_parameter() -> None:
    with pytest.raises(ValueError, match=r"^Expected a 2D array, got shape \(2,\)$"):
        as_2d_f64([1.0, 2.0])
    with pytest.raises(
        ValueError, match=r"^Expected a 2D array \(in init\), got shape \(2,\)$"
    ):
        as_2d_f64([1.0, 2.0], "init")
    with pytest.raises(ValueError, match=r"\(in init\)"):
        TSNE(init=[1.0, 2.0]).fit(EXPECTED)


def test_arrow_numeric_tables_convert_and_others_are_refused() -> None:
    pa = optional("pyarrow")
    table = pa.table({"a": [1.0, 3.0, 5.0], "b": [2, 4, 7]})
    np.testing.assert_array_equal(as_f64(table), EXPECTED)
    with pytest.raises(ValueError):
        as_f64(pa.table({"d": [datetime.date(2020, 1, 1)] * 3, "x": [1.0, 2.0, 3.0]}))
    with pytest.raises(ValueError):
        as_f64(pa.table({"s": ["1", "2", "3"], "x": [1.0, 2.0, 3.0]}))


def test_pandas_sparse_columns_are_densified_by_pandas_and_accepted() -> None:
    pd = optional("pandas")
    frame = pd.DataFrame(
        {
            "a": pd.arrays.SparseArray([1.0, 3.0, 5.0]),
            "b": pd.arrays.SparseArray([2.0, 4.0, 7.0]),
        }
    )
    np.testing.assert_array_equal(as_f64(frame), EXPECTED)


def test_sparse_is_recognised_by_class_not_by_module_name() -> None:
    sparse = optional("scipy.sparse")
    rejected(sparse.csr_matrix(EXPECTED), SPARSE)
    rejected(sparse.csr_array(EXPECTED), SPARSE)

    class Numeric:
        def __array__(self, dtype=None, copy=None):
            return EXPECTED.copy()

    Numeric.__module__ = "scipy.sparse.not_really"
    np.testing.assert_array_equal(as_f64(Numeric()), EXPECTED)


# --- numpy.ma's first import, in another thread ------------------------------------


def test_a_conversion_during_numpy_mas_first_import_succeeds() -> None:
    # F4: a fresh interpreter, numpy.ma paused mid-import in another thread
    # (after numpy.ma is in sys.modules, before numpy.ma.core defines
    # MaskedArray). Valid input converts; once the import completes, a masked
    # array is refused: nothing negative was cached.
    script = textwrap.dedent(
        """
        import importlib.abc, sys, threading
        import numpy as np
        from raso._input import as_f64
        assert "numpy.ma" not in sys.modules
        entered, release = threading.Event(), threading.Event()

        class Pause(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "numpy.ma.core":
                    entered.set()
                    assert release.wait(30)
                return None

        hook = Pause()
        sys.meta_path.insert(0, hook)
        thread = threading.Thread(target=lambda: __import__("numpy.ma"))
        thread.start()
        try:
            assert entered.wait(30)
            assert "numpy.ma" in sys.modules
            print("during", as_f64([[1.0, 2.0]]).tolist())
        finally:
            release.set()
            thread.join(30)
            sys.meta_path.remove(hook)
        try:
            as_f64(np.ma.masked_array([[1.0]]))
        except ValueError as e:
            print("after", str(e)[:31])
        """
    )
    run = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert run.returncode == 0, run.stderr
    assert run.stdout.splitlines() == [
        "during [[1.0, 2.0]]",
        "after Masked arrays are not supported",
    ]


def test_library_date_rows_beside_float_rows_are_refused() -> None:
    # NumPy would merge nanosecond dates with floats into plain integers.
    pd = optional("pandas")
    pa = optional("pyarrow")
    dates = pd.Series(pd.to_datetime(["2020-01-01", "2020-01-02"]))
    rejected([dates, [1.0, 2.0]], DATES)
    stamps = pa.chunked_array([pa.array([1, 2], type=pa.timestamp("ns"))])
    rejected([stamps, [1.0, 2.0]], DATES)


def test_mmap_rows_and_an_mmap_agree() -> None:
    import mmap  # noqa: PLC0415 only this test

    def region() -> mmap.mmap:
        memory = mmap.mmap(-1, 2)
        memory.write(bytes([1, 2]))
        return memory

    # A memory map exports unsigned bytes ("B") and is not bytes: its values
    # are numbers, at the top level and as rows alike.
    np.testing.assert_array_equal(as_f64(region()), [1.0, 2.0])
    np.testing.assert_array_equal(as_f64([region(), region()]), [[1.0, 2.0]] * 2)


# --- Mike's rulings: Decimal accepted, every mapping refused --------------------------


def _decimal_rows() -> list[list[object]]:
    return [[Decimal(str(v)) for v in row] for row in ROWS]


def test_decimals_convert_like_large_integers_on_every_route() -> None:
    rows = _decimal_rows()
    np.testing.assert_array_equal(as_f64(rows), EXPECTED)  # nested lists
    np.testing.assert_array_equal(as_f64(UserList(rows)), EXPECTED)
    np.testing.assert_array_equal(as_f64(np.array(rows, dtype=object)), EXPECTED)
    mixed = [[Decimal("1"), 2.0], [3, Decimal("4")], [Decimal("5"), 7.0]]
    np.testing.assert_array_equal(as_f64(mixed), EXPECTED)
    # Rounds to float64, as a large integer does.
    third = Decimal(1) / Decimal(3)
    assert as_f64([[third]])[0, 0] == float(third)
    pd = optional("pandas")
    frame = pd.DataFrame(
        {"a": [Decimal(1), Decimal(3), Decimal(5)], "b": [2.0, 4.0, 7.0]}
    )
    np.testing.assert_array_equal(as_f64(frame), EXPECTED)
    np.testing.assert_array_equal(
        PCA(n_components=1).fit_transform(rows),  # ty: ignore[invalid-argument-type]
        PCA(n_components=1).fit_transform(EXPECTED),
    )
    km = KMeans(2, init=[[Decimal(1), Decimal(2)], [Decimal(5), Decimal(7)]], n_init=1)
    km.fit(EXPECTED)
    np.testing.assert_array_equal(
        km.cluster_centers_,
        KMeans(2, init=[[1.0, 2.0], [5.0, 7.0]], n_init=1)
        .fit(EXPECTED)
        .cluster_centers_,
    )


@pytest.mark.parametrize("special", ["NaN", "sNaN", "Infinity", "-Infinity"])
def test_non_finite_decimals_end_as_value_errors(special: str) -> None:
    rows = _decimal_rows()
    rows[0][0] = Decimal(special)
    for value in (rows, np.array(rows, dtype=object)):
        est = PCA(n_components=1)
        with pytest.raises(ValueError) as caught:
            est.fit(value)  # ty: ignore[invalid-argument-type]
        assert type(caught.value) is ValueError
        assert not hasattr(est, "n_features_in_")


class DuckMapping:
    """keys() and __getitem__: NumPy would read it by key."""

    def __init__(self, data: dict[int, object]) -> None:
        self.data = data

    def keys(self) -> object:
        return self.data.keys()

    def __getitem__(self, key: int) -> object:
        return self.data[key]

    def __len__(self) -> int:
        return len(self.data)


MAPPINGS = {
    "dict": dict,
    "OrderedDict": OrderedDict,
    "UserDict": UserDict,
    "ChainMap": ChainMap,
    "MappingProxyType": MappingProxyType,
    "duck-typed": DuckMapping,
}


@pytest.mark.parametrize("kind", list(MAPPINGS))
def test_every_mapping_is_refused_by_type(kind: str) -> None:
    mapping = MAPPINGS[kind]({0: [1.0, 2.0], 1: [3.0, 4.0]})
    label = type(mapping).__name__
    with pytest.raises(ValueError, match=f"not a mapping \\({label}\\)") as caught:
        as_f64(mapping)
    assert type(caught.value) is ValueError
    # As a row, too: NumPy would read the keys 0 and 1 as the row.
    row = MAPPINGS[kind]({0: 1.0, 1: 2.0})
    with pytest.raises(ValueError, match="not a mapping"):
        as_f64([row, [3.0, 4.0]])
    est = PCA(n_components=1)
    with pytest.raises(ValueError, match="not a mapping"):
        est.fit(mapping)  # ty: ignore[invalid-argument-type]
    assert not hasattr(est, "n_features_in_")


def test_mapping_views_stay_refused() -> None:
    data = {0: 1.0, 1: 2.0}
    for view in (data.keys(), data.values(), data.items()):
        with pytest.raises(ValueError):
            as_f64(view)


# --- PR #34 re-review: the mapping order, and sequences with keys() ---------------


class ArrayMapping(UserDict[int, object]):
    """A real Mapping that also converts itself (F6)."""

    def __array__(self, dtype=None, copy=None):
        return EXPECTED.copy()


class BufferMapping(UserDict[int, object]):
    """A real Mapping that also exports a numeric buffer (F6)."""

    def __buffer__(self, flags: int) -> memoryview:
        return as_view(EXPECTED.copy())


class KeyedRows(list[object]):
    """A list with keys(): NumPy reads its values, never its keys (F7)."""

    def keys(self) -> object:
        raise AssertionError("keys() is not used to read a sequence")


class KeyedSequence(Rows):
    def keys(self) -> object:
        raise AssertionError("keys() is not used to read a sequence")


@pytest.mark.parametrize("cls", [ArrayMapping, BufferMapping], ids=lambda c: c.__name__)
def test_a_mapping_is_refused_whatever_else_it_offers(cls: type) -> None:
    if cls is BufferMapping and sys.version_info < (3, 12):
        pytest.skip("__buffer__ is a Python 3.12 protocol")
    mapping = cls({0: 123})
    with pytest.raises(ValueError, match=f"not a mapping \\({cls.__name__}\\)"):
        as_f64(mapping)
    with pytest.raises(ValueError, match=f"not a mapping \\({cls.__name__}\\)"):
        as_f64([cls({0: 1.0, 1: 2.0}), [3.0, 4.0]])
    est = PCA(n_components=1)
    with pytest.raises(ValueError, match="not a mapping"):
        est.fit(mapping)
    assert not hasattr(est, "n_features_in_")


def test_a_sequence_with_keys_is_read_by_its_values() -> None:
    np.testing.assert_array_equal(as_f64(KeyedRows(ROWS)), EXPECTED)
    np.testing.assert_array_equal(as_f64(KeyedSequence(ROWS)), EXPECTED)
    as_rows = [KeyedRows(row) for row in ROWS]
    np.testing.assert_array_equal(as_f64(as_rows), EXPECTED)
    np.testing.assert_array_equal(
        as_f64([KeyedSequence(row) for row in ROWS]), EXPECTED
    )
    np.testing.assert_array_equal(
        PCA(n_components=1).fit_transform(KeyedRows(ROWS)),  # ty: ignore[invalid-argument-type]
        PCA(n_components=1).fit_transform(EXPECTED),
    )


def test_dataframes_and_series_are_not_mappings() -> None:
    pd = optional("pandas")
    pl = optional("polars")
    frame = pd.DataFrame(EXPECTED, columns=["a", "b"])
    np.testing.assert_array_equal(as_f64(frame), EXPECTED)
    np.testing.assert_array_equal(
        as_f64([pd.Series(row) for row in EXPECTED]), EXPECTED
    )
    polars_frame = pl.DataFrame({"a": EXPECTED[:, 0], "b": EXPECTED[:, 1]})
    np.testing.assert_array_equal(as_f64(polars_frame), EXPECTED)
    np.testing.assert_array_equal(
        as_f64([pl.Series(row) for row in EXPECTED]), EXPECTED
    )


def test_an_xarray_dataset_is_a_mapping_and_a_data_array_is_not() -> None:
    # xarray is not a test dependency: run where it is installed.
    xr = pytest.importorskip("xarray")
    array_ = xr.DataArray(EXPECTED, dims=("row", "col"))
    np.testing.assert_array_equal(as_f64(array_), EXPECTED)
    with pytest.raises(ValueError, match="not a mapping \\(Dataset\\)"):
        as_f64(xr.Dataset({"v": array_}))


def test_a_self_referential_object_array_is_a_value_error() -> None:
    # N2.
    x = np.empty((1, 1), dtype=object)
    x[0, 0] = x
    for value in (x, [[x]]):
        est = PCA(n_components=1)
        with pytest.raises(ValueError) as caught:
            est.fit(value)
        assert type(caught.value) is ValueError
        assert not hasattr(est, "n_features_in_")


def test_a_failing_buffer_exporter_is_a_value_error() -> None:
    class Fails:
        def __buffer__(self, flags: int) -> memoryview:
            raise BufferError("busy")

    if sys.version_info < (3, 12):
        pytest.skip("__buffer__ is a Python 3.12 protocol")
    for value in (Fails(), [Fails(), [1.0]]):
        with pytest.raises(
            ValueError, match="its buffer could not be read: busy"
        ) as caught:
            as_f64(value)
        assert type(caught.value) is ValueError


# --- Codex re-review at 183d928: shortcuts admit exact types only ------------------
# Each shortcut that skips classification (the exact-ndarray path, the scan's
# whole-sequence type pass, its inline row pass, its per-item skip of plain
# numbers, strings and NumPy scalars) admits exact types only. A subclass of
# any of them that is also a registered Mapping is refused.


class MappingArray(np.ndarray):
    pass


class MappingFloat64(np.float64):
    pass


class MappingFloat(float):
    pass


class MappingStr(str):
    pass


class MappingList(list[object]):
    pass


class MappingTuple(tuple[object, ...]):
    pass


for _cls in (
    MappingArray,
    MappingFloat64,
    MappingFloat,
    MappingStr,
    MappingList,
    MappingTuple,
):
    Mapping.register(_cls)


def test_an_ndarray_subclass_that_is_a_mapping_is_refused() -> None:
    hybrid = EXPECTED.copy().view(MappingArray)
    with pytest.raises(ValueError, match="not a mapping \\(MappingArray\\)"):
        as_f64(hybrid)
    with pytest.raises(ValueError, match="not a mapping \\(MappingArray\\)"):
        as_f64([hybrid[0], [3.0, 4.0]])
    # The exact class keeps the identity path.
    plain = EXPECTED.copy()
    assert as_f64(plain) is plain


@pytest.mark.parametrize(
    "element",
    [MappingFloat64(1.0), MappingFloat(1.0), MappingStr("1")],
    ids=["numpy-scalar", "float", "str"],
)
def test_a_scalar_subclass_that_is_a_mapping_is_refused(element: object) -> None:
    label = type(element).__name__
    # In a row (the inline row pass and the per-item skip), in a flat list
    # (the whole-sequence pass) and in an object array (the element rule).
    for value in (
        [[element, 2.0], [3.0, 4.0]],
        [element, 2.0],
        np.array([[element, 2.0]], dtype=object),
    ):
        with pytest.raises(ValueError, match=f"not a mapping \\({label}\\)"):
            as_f64(value)


@pytest.mark.parametrize("cls", [MappingList, MappingTuple], ids=lambda c: c.__name__)
def test_a_row_subclass_that_is_a_mapping_is_refused(cls: type) -> None:
    row = cls([1.0, 2.0])
    with pytest.raises(ValueError, match=f"not a mapping \\({cls.__name__}\\)"):
        as_f64([row, [3.0, 4.0]])
    with pytest.raises(ValueError, match=f"not a mapping \\({cls.__name__}\\)"):
        as_f64(row)


def test_plain_scalar_subclasses_still_convert() -> None:
    class Plain(float):
        pass

    class PlainScalar(np.float64):
        pass

    np.testing.assert_array_equal(
        as_f64([[Plain(1.0), PlainScalar(2.0)], [3.0, 4.0]]), [[1.0, 2.0], [3.0, 4.0]]
    )


def test_a_recursion_error_from_an_exporter_is_a_value_error() -> None:
    # The rule: a RecursionError raised while classifying becomes ValueError.
    # Raised directly, so no platform's C stack is involved.
    class Raises:
        def __array__(self, dtype=None, copy=None):
            raise RecursionError("maximum recursion depth exceeded")

    with pytest.raises(ValueError, match="nested too deeply") as caught:
        as_f64(Raises())
    assert type(caught.value) is ValueError


def test_an_exporter_that_recurses_is_a_value_error() -> None:
    # A real recursion, through NumPy's C code: __array__ calls np.asarray on
    # itself, which plain np.asarray would do too, so raso is only at the top
    # of the loop. Unbounded, it overflowed the C stack on Windows with
    # Python 3.11 before the interpreter's limit (1000) was reached. The limit
    # is lowered for this test to 40 frames above the current depth, well
    # within any platform's C stack, and restored.
    class Recurses:
        def __array__(self, dtype=None, copy=None):
            return np.asarray(self)

    previous = sys.getrecursionlimit()
    sys.setrecursionlimit(len(inspect.stack(0)) + 40)
    try:
        with pytest.raises(ValueError, match="nested too deeply") as caught:
            as_f64(Recurses())
    finally:
        sys.setrecursionlimit(previous)
    assert type(caught.value) is ValueError


def test_a_list_nested_beyond_numpys_dimension_limit_is_refused_by_depth() -> None:
    deep: list[object] = [1.0]
    for _ in range(63):
        deep = [deep]
    assert as_f64(deep).ndim == 64
    for levels in (65, 100_000):
        deep = [1.0]
        for _ in range(levels - 1):
            deep = [deep]
        with pytest.raises(ValueError, match="more than 64 levels"):
            as_f64(deep)


# --- Codex's final check at 85065af ------------------------------------------------


def view_chain(base: object, depth: int) -> list[memoryview]:
    """``depth`` memoryviews, each of a PickleBuffer of the previous one."""
    views = [memoryview(base)]  # ty: ignore[invalid-argument-type]
    for _ in range(depth):
        views.append(memoryview(pickle.PickleBuffer(views[-1])))
    return views


def release(views: list[memoryview]) -> None:
    # Released in reverse, and no exception keeps them: a PickleBuffer over a
    # memoryview collected in a reference cycle crashes CPython 3.11.
    for view in reversed(views):
        view.release()


def test_a_deep_chain_of_view_owners_converts() -> None:
    plain = np.arange(4.0).reshape(2, 2)
    views = view_chain(plain, 1100)
    try:
        np.testing.assert_array_equal(as_2d_f64(views[-1]), plain)
    finally:
        release(views)


@pytest.mark.parametrize(
    ("base", "message"),
    [
        (np.ma.masked_array(np.ones((2, 2)), mask=[[0, 1], [0, 0]]), MASKED),
        (memoryview(bytearray(32)).cast("d", [2, 2]), "byte buffers"),
    ],
    ids=["masked", "bytes"],
)
def test_a_refused_owner_at_the_bottom_of_a_deep_chain_is_refused(
    base: object, message: str
) -> None:
    views = view_chain(base, 1100)
    caught = ""
    try:
        as_2d_f64(views[-1])
    except ValueError as error:
        caught = str(error)
    finally:
        release(views)
    assert message in caught


@pytest.mark.parametrize("ndim", [33, 64])
def test_an_object_array_beyond_32_dimensions_converts_or_is_a_value_error(
    ndim: int,
) -> None:
    ones = np.ones((1,) * ndim, dtype=object)
    assert as_f64(ones).ndim == ndim
    words = np.full((1,) * ndim, "x", dtype=object)
    with pytest.raises(ValueError, match="String data is not supported"):
        as_f64(words)
    holder = np.empty((1,) * ndim, dtype=object)
    holder[(0,) * ndim] = np.full((1,) * 33, "x", dtype=object)
    with pytest.raises(ValueError, match="String data is not supported"):
        as_f64(holder)
