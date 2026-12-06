"""Input conversion shared by the estimators: the only place inputs become arrays.

Every array an estimator reads (``X``, the inputs of ``transform``,
``inverse_transform`` and ``observation_mean``, precomputed distances and
affinities, TSNE's ``init``, and the clusterers' initial arrays) is converted
here to a contiguous float64 array.

The boundary: raso inspects everything it can see before and after NumPy's
conversion, and accepts only real numbers. An object that converts its own
contents (``__array__``, ``__array_interface__``, or a buffer it exports) is
taken at its word about what it hands over: raso checks the result, but
cannot see what the object did before.

What is this, then one rule per kind:

- an ndarray, or a subclass: a masked array is refused; otherwise the storage
  dtype is read from the base array, never from an overridable attribute;
- SciPy sparse (recognised through the class hierarchy, without importing
  SciPy): refused;
- ``str``, ``bytes`` and ``bytearray``: refused;
- a ``memoryview``: numeric formats only, and its owner is checked by the
  same rules;
- a polars object (recognised through the class hierarchy, so subclasses
  count): every column must be numeric or boolean, then it converts itself;
- an object that converts itself: converted, then the ndarray rule;
- a buffer exporter: as a ``memoryview`` of it;
- a mapping: a registered ``Mapping`` is refused before anything else, even
  if it also offers an array protocol or a buffer; an object with ``keys()``
  and ``__getitem__`` that is not a sequence, does not convert itself and is
  not a buffer is refused too, since NumPy would read its keys;
- a sequence NumPy would iterate (``list``, ``tuple``, ``UserList``,
  ``deque``, ``range``, any ``collections.abc.Sequence``, or an object with
  ``__len__`` and ``__getitem__``): every element is scanned recursively for
  masked arrays, bytes, buffers and self-converting objects, which NumPy
  would flatten without a trace; then converted;
- after conversion: dtype kinds b, i, u and f convert to float64; an object
  array converts only if every element is a real number (``numbers.Real``, a
  ``Decimal``, or a NumPy bool, integer or float, but not datetime64 or
  timedelta64) or a
  missing value (``None``, ``pd.NA``) that becomes NaN and is rejected as
  non-finite. Everything else raises ``ValueError`` naming what was found.

Nothing here changes process state: no warning filters are touched, and no
optional library is imported.
"""

from __future__ import annotations

import datetime
import decimal
import numbers
import sys
from collections.abc import Iterable, Mapping, Sequence
from typing import TypeVar, cast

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
# memoryview formats (struct codes after any byte-order prefix): real numbers,
# including long double ("g") where the platform exports it, and complex ones.
_NUMERIC_FORMATS = frozenset("?bBhHiIlLqQnNefdg")
_COMPLEX_FORMATS = frozenset({"Zf", "Zd", "Zg"})
_TEXT_FORMATS = frozenset({"c", "s", "p", "u", "w"})
# The protocols by which an object converts itself to an array.
_ARRAY_PROTOCOLS = ("__array__", "__array_interface__", "__array_struct__")
# Element types a sequence may hold without a per-element look: their kind
# survives NumPy's conversion and is judged there.
_PLAIN = frozenset({float, int, bool, str, complex})
# NumPy's dimension limit (NPY_MAXDIMS): a deeper nesting cannot be an array.
# The scan refuses at this depth itself, so a self-containing list, or one
# nested 100,000 deep, never recurses as far as the interpreter's limits.
_MAX_DEPTH = 64
# Element types the scan's per-item check skips: exactly these classes, the
# plain Python ones and NumPy's own scalar types. A subclass of any of them
# takes the full classification, where a Mapping is refused first.
_SKIP = _PLAIN | frozenset(np.sctypeDict.values())
# SciPy's sparse base classes, in scipy.sparse.
_SPARSE_BASES = frozenset({"_spbase", "spmatrix", "sparray"})


def _where(name: str) -> str:
    return "" if name == "X" else f" (in {name})"


def _is_masked(value: object) -> bool:
    """Tell whether ``value`` is a masked array, without importing numpy.ma.

    NumPy imports ``numpy.ma`` lazily; the class is defined in
    ``numpy.ma.core``. Until that module has defined it, no value can be a
    masked array, and while another thread is still importing it the module
    may exist without the class: both read as "not masked", and nothing is
    cached, so the next call looks again.
    """
    core = sys.modules.get("numpy.ma.core")
    cls = getattr(core, "MaskedArray", None)
    return isinstance(cls, type) and isinstance(value, cls)


def _library(value: object) -> str | None:
    """Return the dataframe library a value's class comes from, through its MRO."""
    for cls in type(value).__mro__:
        root = cls.__module__.partition(".")[0]
        if root in ("polars", "pandas", "pyarrow"):
            return root
    return None


def _is_sparse(value: object) -> bool:
    """Tell whether ``value`` is a SciPy sparse matrix or array, by its bases."""
    return any(
        cls.__name__ in _SPARSE_BASES and cls.__module__.startswith("scipy.sparse")
        for cls in type(value).__mro__
    )


def _converts_itself(value: object) -> bool:
    """Whether ``value`` has an array protocol, on its class or itself."""
    return any(hasattr(value, protocol) for protocol in _ARRAY_PROTOCOLS)


def _check_kind(arr: np.ndarray, name: str) -> None:
    """Refuse an array whose kind would be lost in a merge with others.

    NumPy merges a nanosecond datetime row with float rows into plain
    integers, so a nested array's kind is checked before that happens.
    """
    if arr.dtype.kind not in _NUMERIC_KINDS + "O":
        raise _kind_error(arr.dtype.kind, name)


def _is_duck_mapping(value: object) -> bool:
    """Tell whether NumPy would read ``value`` by its keys.

    Only for an object that is not a registered ``Mapping``, not a
    ``Sequence`` (NumPy reads a sequence's values, whatever ``keys`` it has)
    and not self-converting or a buffer, which the caller has ruled out.
    """
    if isinstance(value, Sequence):
        return False
    cls = type(value)
    return callable(getattr(cls, "keys", None)) and hasattr(cls, "__getitem__")


def _mapping_error(value: object, name: str) -> ValueError:
    return ValueError(
        f"{name} must be a numeric array, not a mapping ({type(value).__name__}); "
        "NumPy would read its keys"
    )


def _is_sequence(value: object) -> bool:
    """Tell whether NumPy would iterate ``value`` as nested data."""
    if isinstance(value, Sequence):
        return True
    cls = type(value)
    return (
        hasattr(cls, "__len__")
        and hasattr(cls, "__getitem__")
        and not isinstance(value, Mapping)
    )


def _check_view(view: memoryview, name: str) -> None:
    """Accept numeric formats only, and check the owners of the memory too.

    A view's owner may itself be a view, to any depth (a view of a
    PickleBuffer of a view ...): the chain is walked in a loop, not by
    recursion, and an owner already seen ends it. Ownership depth is not
    dimensionality, so the scan's 64-level limit does not apply.
    """
    seen: set[int] = set()
    current: memoryview | None = view
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        fmt = current.format.lstrip("@=<>!")
        if fmt in _COMPLEX_FORMATS:
            raise ValueError(_COMPLEX + _where(name))
        if fmt in _TEXT_FORMATS:
            raise ValueError(_BYTES + _where(name))
        if fmt not in _NUMERIC_FORMATS:
            raise ValueError(
                f"{name} must be a numeric array, not a buffer of format {fmt!r}"
            )
        owner = current.obj
        if isinstance(owner, (bytes, bytearray)):
            raise ValueError(_BYTES + _where(name))
        if _is_masked(owner):
            raise ValueError(_MASKED + _where(name))
        current = owner if isinstance(owner, memoryview) else None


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


def _scan(sequence: object, name: str, depth: int = 1) -> None:
    """Refuse what NumPy would flatten out of a sequence without a trace.

    ``depth`` is this sequence's nesting level, the outermost being 1.
    """
    if depth > _MAX_DEPTH:
        raise ValueError(
            f"{name} is nested too deeply to be an array: more than "
            f"{_MAX_DEPTH} levels, NumPy's dimension limit (a container that "
            "contains itself?)"
        )
    try:
        items: Sequence[object] = (
            cast("Sequence[object]", sequence)
            if type(sequence) in (list, tuple)
            else list(cast("Iterable[object]", sequence))
        )
        # Rows of plain numbers (or strings, judged by their dtype later) are
        # the common case: one pass at C speed, no per-element Python.
        if set(map(type, items)) <= _PLAIN:
            return
    except RecursionError:
        raise  # the caller names it: nested too deeply
    except Exception as e:
        raise ValueError(
            f"{name}: cannot inspect a {type(sequence).__name__} container: {e}"
        ) from e
    inline = depth < _MAX_DEPTH
    for item in items:
        # A row of plain numbers needs nothing more: checked here, inline.
        if (
            inline
            and type(item) in (list, tuple)
            and set(map(type, cast("Sequence[object]", item))) <= _PLAIN
        ):
            continue
        _check_item(item, name, depth)


def _check_item(item: object, name: str, depth: int) -> None:  # noqa: PLR0912 one branch per kind
    """Refuse an element that NumPy would merge into its neighbours silently.

    ``depth`` is the nesting level of the sequence that holds ``item``.
    """
    # Rows: the common case, scanned without the classification below.
    if type(item) in (list, tuple):
        _scan(item, name, depth + 1)
        return
    # Plain numbers, NumPy scalars and strings keep their kind through the
    # conversion, where they are judged; skip them here. Other numbers (a
    # class registered as numbers.Number may also be a Mapping or convert
    # itself) take the classification below.
    if type(item) in _SKIP:
        return
    # Every mapping is refused, whatever protocols it also offers.
    if isinstance(item, Mapping):
        raise _mapping_error(item, name)
    if isinstance(item, (bytes, bytearray)):
        raise ValueError(_BYTES + _where(name))
    if _is_masked(item):
        raise ValueError(_MASKED + _where(name))
    if _is_sparse(item):
        raise ValueError(_SPARSE + _where(name))
    if isinstance(item, memoryview):
        _check_view(item, name)
        return
    if isinstance(item, np.ndarray):
        _check_kind(_base(item, name), name)
        return
    if _library(item) == "polars":
        _check_polars(item, name)
    if _converts_itself(item):
        _check_kind(_base(_asanyarray(item, name), name), name)
        return
    view = _memoryview(item, name)
    if view is not None:
        _check_view(view, name)
        return
    if _is_duck_mapping(item):
        raise _mapping_error(item, name)
    if _is_sequence(item):
        _scan(item, name, depth + 1)


def _memoryview(value: object, name: str) -> memoryview | None:
    """Return a memoryview of ``value``, or None if it exports no buffer.

    An exporter that fails in any other way is a ``ValueError``.
    """
    try:
        return memoryview(value)  # ty: ignore[invalid-argument-type]
    except TypeError:
        return None
    except RecursionError:
        raise
    except Exception as e:
        raise ValueError(f"{name}: its buffer could not be read: {e}") from e


def _asanyarray(value: object, name: str) -> np.ndarray:
    try:
        # Subclasses survive, so a masked array that comes back is visible.
        return np.asanyarray(value)
    except (TypeError, ValueError, OverflowError) as e:
        raise ValueError(f"{name} must be a numeric array: {e}") from e


def _base(arr: np.ndarray, name: str) -> np.ndarray:
    """Apply the ndarray rule: refuse a masked array, then take the base array.

    ``np.ndarray.view`` reads the storage dtype from the C level, so a
    subclass that overrides ``dtype`` or ``view`` cannot misstate it. It is a
    view: no data is copied.
    """
    if type(arr) is np.ndarray:
        return arr
    if _is_masked(arr):
        raise ValueError(_MASKED + _where(name))
    return np.ndarray.view(arr, np.ndarray)


def _to_array(value: object, name: str) -> np.ndarray:
    """Find what kind of thing ``value`` is, inspect it, return a base ndarray."""
    # The common case, exactly ndarray: no scan, no copy.
    if type(value) is np.ndarray:
        return value
    # Every mapping is refused, whatever protocols it also offers.
    if isinstance(value, Mapping):
        raise _mapping_error(value, name)
    if isinstance(value, np.ndarray):
        return _base(value, name)
    if _is_sparse(value):
        raise ValueError(_SPARSE + _where(name))
    if isinstance(value, str):
        raise ValueError(_STRINGS + _where(name))
    if isinstance(value, (bytes, bytearray)):
        raise ValueError(_BYTES + _where(name))
    if isinstance(value, memoryview):
        _check_view(value, name)
        return _base(_asanyarray(value, name), name)
    if _library(value) == "polars":
        _check_polars(value, name)
    if _converts_itself(value):
        return _base(_asanyarray(value, name), name)
    view = _memoryview(value, name)
    if view is not None:
        _check_view(view, name)
        return _base(_asanyarray(view, name), name)
    if _is_duck_mapping(value):
        raise _mapping_error(value, name)
    if _is_sequence(value):
        _scan(value, name)
    return _base(_asanyarray(value, name), name)


def _kind_error(kind: str, name: str) -> ValueError:
    if kind == "c":
        return ValueError(_COMPLEX + _where(name))
    if kind in "UT":  # T: NumPy 2's variable-width StringDType
        return ValueError(_STRINGS + _where(name))
    if kind == "S":
        return ValueError(_BYTES + _where(name))
    if kind in "Mm":
        return ValueError(_DATES + _where(name))
    if kind == "V":
        return ValueError(f"{name} must be a numeric array, not structured data")
    return ValueError(f"{name} must be a numeric array, not dtype kind {kind!r}")


def _is_real(element: object) -> bool:
    """Tell whether ``element`` is a real number.

    ``Decimal`` counts (it is not a ``numbers.Real``, but it rounds to float64
    like a large integer); NumPy's datetime64 and timedelta64 count as
    integers, but are not.
    """
    return isinstance(
        element, (numbers.Real, np.bool_, decimal.Decimal)
    ) and not isinstance(element, (np.datetime64, np.timedelta64))


def _missing(element: object) -> bool:
    """Tell whether ``element`` is ``None`` or pandas' ``NA``, without pandas."""
    return element is None or (
        type(element).__name__ == "NAType"
        and type(element).__module__.startswith("pandas")
    )


def _element_error(element: object, name: str) -> ValueError:  # noqa: PLR0911 one return per kind
    """Explain why an object-array element is not a real number."""
    if isinstance(element, (complex, np.complexfloating)) or (
        isinstance(element, numbers.Complex) and not isinstance(element, numbers.Real)
    ):
        return ValueError(_COMPLEX + _where(name))
    if isinstance(element, str):
        return ValueError(_STRINGS + _where(name))
    if isinstance(element, (bytes, bytearray, memoryview)):
        return ValueError(_BYTES + _where(name))
    if _is_masked(element):
        return ValueError(_MASKED + _where(name))
    if isinstance(element, np.ndarray):
        base = np.ndarray.view(element, np.ndarray)
        if base.dtype.kind not in _NUMERIC_KINDS + "O":
            return _kind_error(base.dtype.kind, name)
        if base.dtype.kind == "O":
            # Name what the nested array holds, if it is not a number.
            # One level only: an array inside it (even the array itself, in a
            # cycle) is reported as an array, not walked into.
            for inner in base.ravel():
                if isinstance(inner, np.ndarray):
                    break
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


def _real_objects(raw: np.ndarray, name: str) -> NDArray[np.float64]:
    """Convert an object array of real numbers (and missing values) to float64."""
    out = np.empty(raw.shape, dtype=np.float64)
    flat = out.reshape(-1)
    # ravel, not .flat: NumPy's flat iterator stops at 32 dimensions
    # (RuntimeError), and an array may have up to 64.
    for index, element in enumerate(raw.ravel()):
        # Every mapping is refused, even one that is also a number.
        if isinstance(element, Mapping):
            raise _mapping_error(element, name)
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
    try:
        raw = _to_array(value, name)
    except RecursionError:
        # A container that contains itself, or an exporter that recurses.
        raise ValueError(
            f"{name} is nested too deeply to be an array (a container that "
            "contains itself, or a conversion that recurses without end?)"
        ) from None
    kind = raw.dtype.kind
    if kind in _NUMERIC_KINDS:
        # A C-contiguous float64 array comes back as it is: no copy, no scan.
        return np.ascontiguousarray(raw, dtype=np.float64)
    if kind == "O":
        return _real_objects(raw, name)
    raise _kind_error(kind, name)


def as_2d_f64(X: ArrayLike, name: str = "X") -> NDArray[np.float64]:
    """Return ``X`` as a contiguous 2-D float64 array, or raise ``ValueError``."""
    arr = as_f64(X, name)
    if arr.ndim != _MATRIX_DIMENSIONS:
        raise ValueError(f"Expected a 2D array{_where(name)}, got shape {arr.shape}")
    return arr


def fitted_value(value: _T | None) -> _T:
    """Narrow a compiled model's attribute, which is set once the model is fitted."""
    if value is None:
        raise RuntimeError("the fitted model did not provide an attribute")
    return value
