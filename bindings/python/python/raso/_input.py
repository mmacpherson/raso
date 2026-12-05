"""Input conversion shared by the estimators: the only place inputs become arrays.

Every array an estimator reads (``X``, the inputs of ``transform``,
``inverse_transform`` and ``observation_mean``, precomputed distances and
affinities, TSNE's ``init``, and the clusterers' initial arrays) is converted
here to a contiguous float64 array. Data that would lose information in that
conversion is rejected with ``ValueError`` before or during it, never after a
silent cast: complex numbers (also inside object arrays), masked arrays,
datetimes and timedeltas, strings and bytes, and sparse matrices. Booleans,
integers and floats convert as NumPy converts them to float64; integers beyond
2**53 round to the nearest float64.
"""

from __future__ import annotations

import datetime
import warnings
from typing import TypeVar

import numpy as np
from numpy.typing import ArrayLike, NDArray

_T = TypeVar("_T")
_MATRIX_DIMENSIONS = 2

try:
    from numpy.exceptions import ComplexWarning as _ComplexWarning
except ImportError:  # numpy 1.24 has the warning at the top level
    from numpy import ComplexWarning as _ComplexWarning  # ty: ignore[missing-module-member]

_COMPLEX = "Complex data is not supported"
_STRINGS = "String data is not supported; convert it to numbers first"
_DATES = "Datetime and timedelta data is not supported; convert it to numbers first"
_MASKED = (
    "Masked arrays are not supported, whether or not any value is masked: the "
    "mask would be dropped. Fill or remove the masked values and pass a plain array"
)
_SPARSE = (
    "Sparse matrices are not supported; pass a dense array (for example "
    "X.toarray(), if it fits in memory)"
)


def _where(name: str) -> str:
    return "" if name == "X" else f" (in {name})"


def _is_sparse(value: object) -> bool:
    """Recognise a SciPy sparse matrix or array without importing SciPy."""
    return type(value).__module__.startswith("scipy.sparse")


def _reject_element(value: object, name: str) -> None:
    """Reject the objects that float64 conversion would cast or misread."""
    if isinstance(value, (complex, np.complexfloating)):
        raise ValueError(_COMPLEX + _where(name))
    if isinstance(value, (str, bytes, np.str_, np.bytes_)):
        raise ValueError(_STRINGS + _where(name))
    if isinstance(
        value, (np.datetime64, np.timedelta64, datetime.date, datetime.timedelta)
    ):
        raise ValueError(_DATES + _where(name))


def as_f64(value: object, name: str = "X") -> NDArray[np.float64]:
    """Return ``value`` as a contiguous float64 array, or raise ``ValueError``."""
    if _is_sparse(value):
        raise ValueError(_SPARSE + _where(name))
    if isinstance(value, np.ma.MaskedArray):
        raise ValueError(_MASKED + _where(name))
    try:
        raw = np.asarray(value)
    except (TypeError, ValueError, OverflowError) as e:
        raise ValueError(f"{name} must be a numeric array: {e}") from e
    kind = raw.dtype.kind
    if kind == "c":
        raise ValueError(_COMPLEX + _where(name))
    if kind in "US":
        raise ValueError(_STRINGS + _where(name))
    if kind in "Mm":
        raise ValueError(_DATES + _where(name))
    if kind == "V":
        raise ValueError(f"{name} must be a numeric array, not structured data")
    if kind == "O":
        for element in raw.flat:
            _reject_element(element, name)
    with warnings.catch_warnings():
        # Anything else that is complex would still be cast with a warning.
        warnings.simplefilter("error", _ComplexWarning)
        try:
            return np.ascontiguousarray(raw, dtype=np.float64)
        except _ComplexWarning:
            raise ValueError(_COMPLEX + _where(name)) from None
        except (TypeError, ValueError, OverflowError) as e:
            raise ValueError(f"{name} must be a numeric array: {e}") from e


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
