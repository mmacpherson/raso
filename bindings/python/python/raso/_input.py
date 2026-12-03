"""Input conversion shared by the estimators."""

from __future__ import annotations

from typing import TypeVar

import numpy as np
from numpy.typing import ArrayLike, NDArray

_T = TypeVar("_T")
_MATRIX_DIMENSIONS = 2


def as_2d_f64(X: ArrayLike) -> NDArray[np.float64]:
    """Return ``X`` as a contiguous 2-D float64 array, or raise ``ValueError``."""
    arr = np.ascontiguousarray(np.asarray(X, dtype=np.float64))
    if arr.ndim != _MATRIX_DIMENSIONS:
        raise ValueError(f"Expected a 2D array, got shape {arr.shape}")
    return arr


def fitted_value(value: _T | None) -> _T:
    """Narrow a compiled model's attribute, which is set once the model is fitted."""
    if value is None:
        raise RuntimeError("the fitted model did not provide an attribute")
    return value
