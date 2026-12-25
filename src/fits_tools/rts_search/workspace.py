#  Copyright (C) 2026
#  Smithsonian Astrophysical Observatory, Cambridge, MA, USA
#  For conditions of distribution and use, see copyright notice in "copyright"

"""Work arrays kept from tile to tile.

A search runs the same steps on thousands of tiles of the same shape. Each
step that made a new tile-sized array would ask the memory allocator for
one per tile; on Windows every allocation of more than about half a
megabyte is fresh pages from the system, which page-fault on first touch
and go back on release, so a search spent much of its time there. A
``Workspace`` hands out named arrays that keep their memory: a step asks
for its array by name, and gets the same memory on the next tile.

A workspace belongs to one thread. The arrays it hands out are valid until
the same name is asked for again, so each step uses its own names. Passing
``None`` where a workspace is accepted allocates as before (one-off calls).
"""

from __future__ import annotations

import math

import numpy as np


class Workspace:
    """Named work arrays, Fortran-ordered (each column contiguous, as the
    models sort along frames), reused while the shape fits."""

    def __init__(self) -> None:
        self._raw: dict[str, np.ndarray] = {}

    def array(
        self, name: str, shape: tuple[int, ...], dtype: type | np.dtype = np.float64
    ) -> np.ndarray:
        """An uninitialized *shape* array of *dtype* under *name*."""
        dtype = np.dtype(dtype)
        nbytes = math.prod(shape) * dtype.itemsize
        raw = self._raw.get(name)
        if raw is None or raw.nbytes < nbytes:
            raw = np.empty(max(nbytes, 1), dtype=np.uint8)
            self._raw[name] = raw
        return raw[:nbytes].view(dtype).reshape(shape, order="F")

    @property
    def nbytes(self) -> int:
        return sum(raw.nbytes for raw in self._raw.values())


def array(
    ws: Workspace | None,
    name: str,
    shape: tuple[int, ...],
    dtype: type | np.dtype = np.float64,
    like: np.ndarray | None = None,
) -> np.ndarray:
    """``ws.array(...)``, or without a workspace a new array laid out as
    *like* (as NumPy's own temporaries would be, so sums add in the same order)."""
    if ws is None:
        c_order = (
            like is not None and like.flags.c_contiguous and not like.flags.f_contiguous
        )
        return np.empty(shape, dtype=dtype, order="C" if c_order else "F")
    return ws.array(name, shape, dtype)


def sorted_copy(values: np.ndarray, ws: Workspace | None, name: str) -> np.ndarray:
    """``np.sort(values, axis=0)`` into the work array *name*."""
    out = array(ws, name, values.shape, np.float64, like=values)
    np.copyto(out, values)
    out.sort(axis=0)
    return out


def smallest_gap(s: np.ndarray, ws: Workspace | None = None) -> np.ndarray:
    """Each sorted column's smallest gap between distinct values (inf when
    the column is constant): the quantization step."""
    n, pixels = s.shape
    if n < 2:
        return np.full(pixels, np.inf)
    gaps = array(ws, "gap", (n - 1, pixels), like=s)
    np.subtract(s[1:], s[:-1], out=gaps)
    positive = array(ws, "gap.positive", (n - 1, pixels), np.bool_, like=s)
    np.greater(gaps, 0, out=positive)
    return np.asarray(np.min(gaps, axis=0, where=positive, initial=np.inf))


def variance(values: np.ndarray, ddof: int = 0) -> float:
    """``np.var`` of one float64 series with more than *ddof* values, bit for
    bit, without its overhead (it is called several times for each pixel)."""
    deviation = values - np.add.reduce(values) / values.size
    return float(np.add.reduce(deviation * deviation) / (values.size - ddof))


def column_median(a: np.ndarray) -> np.ndarray:
    """``np.median(a, axis=0)`` of finite columns, partitioning *a* in place
    (``np.median`` copies along an axis even with ``overwrite_input``)."""
    n = a.shape[0]
    half = n // 2
    if n % 2:
        a.partition(half, axis=0)
        return np.array(a[half], dtype=np.float64)
    a.partition([half - 1, half], axis=0)
    return np.asarray((a[half - 1] + a[half]) / 2.0)
