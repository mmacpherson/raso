"""Input conversion shared by the estimators: the only place inputs become arrays.

Every array an estimator reads (``X``, the inputs of ``transform``,
``inverse_transform`` and ``observation_mean``, precomputed distances and
affinities, TSNE's ``init``, and the clusterers' initial arrays) is converted
here to a contiguous float64 array, by an allowlist:

- arrays of booleans, integers and floats convert as NumPy converts them to
  float64 (integers beyond 2**53 round to the nearest float64);
- object arrays convert only if every element is a real number (a Python or
  NumPy bool, integer or float, or another ``numbers.Real``), or a missing
  value (``None``, ``pd.NA``) that becomes NaN and is then rejected as
  non-finite;
- everything else raises ``ValueError`` naming what was found: complex
  numbers, masked arrays (anywhere, masked values or not), datetimes and
  timedeltas, strings, bytes and byte buffers, nested arrays, structured
  data, sparse matrices, and dataframe columns of those kinds.

Nothing here changes process state: no warning filters are touched.
"""

from __future__ import annotations

import datetime
import numbers
import sys
from typing import TypeVar

import numpy as np
from numpy.typing import ArrayLike, NDArray

_T = TypeVar("_T")
_MATRIX_DIMENSIONS = 2

_COMPLEX = "Complex data is not supported"
_STRINGS = "String data is not supported; convert it to numbers first"
_BYTES = "Bytes and byte buffers are not supported; convert them to numbers first"
_DATES = "Datetime and timedelta data is not supported; convert it to numbers first"
_MASKED = (
    "Masked arrays are not supported, whether or not any value is masked: the "
    "mask would be dropped. Fill or remove the masked values and pass a plain array"
)
_SPARSE = (
    "Sparse matrices are not supported; pass a dense array (for example "
    "X.toarray(), if it fits in memory)"
)

# Array kinds that convert to float64 without losing anything but precision.
_NUMERIC_KINDS = "biuf"
# memoryview formats of numbers (struct codes, after any byte-order prefix);
# characters ("c"), byte strings ("s", "p") and anything else are refused.
_NUMERIC_FORMATS = set("?bBhHiIlLqQnNefd")


def _where(name: str) -> str:
    return "" if name == "X" else f" (in {name})"


def _is_masked(value: object) -> bool:
    """Tell whether ``value`` is a masked array, without importing numpy.ma.

    NumPy imports ``numpy.ma`` lazily, and until something has imported it no
    value can be a masked array. Not importing it here keeps that import (about
    28M instructions) out of every process that never uses masked arrays.
    """
    ma = sys.modules.get("numpy.ma")
    return ma is not None and isinstance(value, ma.MaskedArray)


def _module(value: object) -> str:
    return type(value).__module__


def _is_byte_text(value: object) -> bool:
    """Bytes, a bytearray, or a memoryview of either, or of characters."""
    if isinstance(value, (bytes, bytearray)):
        return True
    if isinstance(value, memoryview):
        return isinstance(value.obj, (bytes, bytearray)) or (
            value.format.lstrip("@=<>!") not in _NUMERIC_FORMATS
        )
    return False


def _check_before(value: object, name: str) -> None:
    """Refuse what NumPy's conversion would drop or reinterpret without a trace.

    Called before conversion: masks inside sequences are flattened away, and
    bytes become byte codes, so neither can be seen afterwards.
    """
    if _module(value).startswith("scipy.sparse"):
        raise ValueError(_SPARSE + _where(name))
    if _is_masked(value):
        raise ValueError(_MASKED + _where(name))
    if _is_byte_text(value):
        raise ValueError(_BYTES + _where(name))
    if isinstance(value, (list, tuple)):
        for item in value:
            # Plain numbers are the common case; skip them without a call.
            if type(item) not in (float, int, bool):
                _check_before(item, name)
    elif _module(value).startswith("polars"):
        _check_polars(value, name)


def _check_polars(value: object, name: str) -> None:
    """Refuse non-numeric polars columns.

    Beside floats, polars turns dates into day counts itself, so the array
    would not show them.
    """
    dtypes = getattr(value, "dtypes", None)
    if dtypes is None:
        dtype = getattr(value, "dtype", None)
        dtypes = [] if dtype is None else [dtype]
    for dtype in dtypes:
        numeric = getattr(dtype, "is_numeric", None)
        if (callable(numeric) and numeric()) or str(dtype) == "Boolean":
            continue
        temporal = getattr(dtype, "is_temporal", None)
        if callable(temporal) and temporal():
            raise ValueError(_DATES + _where(name))
        raise ValueError(f"{name} has a column of type {dtype}, which is not numeric")


def _missing(element: object) -> bool:
    """``None``, or pandas' ``NA``, recognised without importing pandas."""
    return element is None or (
        type(element).__name__ == "NAType" and _module(element).startswith("pandas")
    )


def _kind_error(kind: str, name: str) -> ValueError:
    if kind == "c":
        return ValueError(_COMPLEX + _where(name))
    if kind == "U":
        return ValueError(_STRINGS + _where(name))
    if kind == "S":
        return ValueError(_BYTES + _where(name))
    if kind in "Mm":
        return ValueError(_DATES + _where(name))
    if kind == "V":
        return ValueError(f"{name} must be a numeric array, not structured data")
    return ValueError(f"{name} must be a numeric array, not dtype kind {kind!r}")


def _element_error(element: object, name: str) -> ValueError:  # noqa: PLR0911 one return per kind
    """Why an object-array element is not a real number."""
    if isinstance(element, (complex, np.complexfloating)) or (
        isinstance(element, numbers.Complex) and not isinstance(element, numbers.Real)
    ):
        return ValueError(_COMPLEX + _where(name))
    if isinstance(element, str):
        return ValueError(_STRINGS + _where(name))
    if _is_byte_text(element):
        return ValueError(_BYTES + _where(name))
    if _is_masked(element):
        return ValueError(_MASKED + _where(name))
    if isinstance(element, np.ndarray):
        if element.dtype.kind not in _NUMERIC_KINDS + "O":
            return _kind_error(element.dtype.kind, name)
        if element.dtype.kind == "O":
            # Name what the nested array holds, if it is not a number.
            for inner in element.flat:
                if not _is_real(inner) and not _missing(inner):
                    return _element_error(inner, name)
        return ValueError(f"{name} must be a numeric array: it holds arrays")
    # pandas' Timestamp and Timedelta subclass datetime's; NaT is pandas' own.
    if (
        isinstance(
            element,
            (
                np.datetime64,
                np.timedelta64,
                datetime.date,
                datetime.time,
                datetime.timedelta,
            ),
        )
        or type(element).__name__ == "NaTType"
    ):
        return ValueError(_DATES + _where(name))
    return ValueError(
        f"{name} must be a numeric array: it holds {type(element).__name__} values"
    )


def _is_real(element: object) -> bool:
    """Tell whether ``element`` is a real number.

    NumPy's datetime64 and timedelta64 count as integers, but are not.
    """
    return isinstance(element, (numbers.Real, np.bool_)) and not isinstance(
        element, (np.datetime64, np.timedelta64)
    )


def _real_objects(raw: NDArray[np.object_], name: str) -> NDArray[np.float64]:
    """Convert an object array of real numbers (and missing values) to float64."""
    out = np.empty(raw.shape, dtype=np.float64)
    flat = out.reshape(-1)
    for index, element in enumerate(raw.flat):
        if _is_real(element):
            try:
                flat[index] = float(element)
            except (TypeError, ValueError, OverflowError) as e:
                raise ValueError(f"{name} must be a numeric array: {e}") from e
        elif _missing(element):
            flat[index] = np.nan
        else:
            raise _element_error(element, name)
    return out


def as_f64(value: object, name: str = "X") -> NDArray[np.float64]:
    """Return ``value`` as a contiguous float64 array, or raise ``ValueError``."""
    _check_before(value, name)
    try:
        # Subclasses survive, so a masked array from __array__ is visible.
        raw = np.asanyarray(value)
    except (TypeError, ValueError, OverflowError) as e:
        raise ValueError(f"{name} must be a numeric array: {e}") from e
    if _is_masked(raw):
        raise ValueError(_MASKED + _where(name))
    kind = raw.dtype.kind
    if kind in _NUMERIC_KINDS:
        return np.ascontiguousarray(raw, dtype=np.float64)
    if kind == "O":
        return _real_objects(raw, name)
    raise _kind_error(kind, name)


def as_2d_f64(X: ArrayLike, name: str = "X") -> NDArray[np.float64]:
    """Return ``X`` as a contiguous 2-D float64 array, or raise ``ValueError``."""
    arr = as_f64(X, name)
    if arr.ndim != _MATRIX_DIMENSIONS:
        raise ValueError(f"Expected a 2D array, got shape {arr.shape}")
    return arr


def fitted_value(value: _T | None) -> _T:
    """Narrow a compiled model's attribute, which is set once the model is fitted."""
    if value is None:
        raise RuntimeError("the fitted model did not provide an attribute")
    return value
