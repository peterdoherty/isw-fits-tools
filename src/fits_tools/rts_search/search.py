#  Copyright (C) 2026
#  Smithsonian Astrophysical Observatory, Cambridge, MA, USA
#  For conditions of distribution and use, see copyright notice in "copyright"

"""Search a frame stack for RTS pixels with any ``RtsSearchParams`` (cube plan P6d1).

``search`` measures every pixel the screen passes with the chosen models,
in tiles that each hold every frame of the range, on up to ``workers``
threads, within a memory budget. ``sweep`` runs several parameter sets on
the same frames, reading each tile once. Neither copies the whole stack.

*frames* is a 3-D array (frames, rows, columns), or any object with
``shape`` and ``read(z_slice, y_slice, x_slice)`` returning that block.
"""

from __future__ import annotations

import builtins
import math
import os
import threading
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, fields, replace
from typing import Any

import numpy as np

from .calibration import mixture_threshold
from .defects import (
    DEFECT_RTS,
    POLARITY_DOWN,
    POLARITY_UP,
    assign_classes,
    excursion_sigma,
    pixel_measures,
    typical_rows,
    typical_sigma,
)
from .explain import (  # noqa: F401  (the codes are also the search's)
    KIND_NAMES,
    KIND_NONE,
    KIND_ONE_SIDED,
    KIND_PM,
    KIND_TWO_LEVEL,
    MIX_REASONS,
    REASON_IMPURE,
    REASON_LOW_OCCUPANCY,
    REASON_LOW_SEPARATION,
    REASON_NAMES,
    REASON_NONE,
    REASON_NOT_EXAMINED,
    REASON_ONE_SIDED,
    REASON_PM,
    REASON_SHORT_DWELL,
    REASON_SINGLE_STATE,
    REASON_STEP,
    REASON_TOO_FEW,
    REASON_TWO_LEVEL,
    refit_levels,
    without_hits,
)
from .mixture import (
    MIX_RTS,
    count_hits,
    mixture_tile,
    refit_without_hits,
)
from .params import COMBINED, RtsSearchParams
from .single_frame import (
    RTS_SPIKE_MIN_FRAMES,
    RTS_SPIKE_MIN_ONE_SIDED,
    _rts_baseline_sorted,
    rts_spikes,
)
from .split import (
    RTS_MIN_FRAMES,
    FrameRange,
    _rts_levels_sorted,
    rts_metrics,
)
from .workspace import Workspace, sorted_copy
from .workspace import array as work_array

DEFAULT_WORKING_BYTES = 256 * 1024 * 1024
# Working bytes per sample while measuring a tile: the float64 tile and the
# peak inside rts_levels (about 105 bytes; the mixture needs less), with room.
BYTES_PER_SAMPLE = 120
# The result: float64 score; float32 amplitude, confidence, occupancy;
# int32 events; int8 kind and reason; bool examined.
RESULT_BYTES_PER_PIXEL = 8 + 4 + 4 + 4 + 4 + 1 + 1 + 1
# With the classes, also: int8 defect and polarity, float32 sigma and std,
# int16 up and down, bool levels.
CLASS_BYTES_PER_PIXEL = 1 + 1 + 4 + 4 + 2 + 2 + 1
MAX_WORKERS = 4
# Vectorized screens may differ from the per-pixel calls in the last bits;
# pixels within this relative margin of a threshold are measured too.
_SCREEN_MARGIN = 1e-3


class SearchCancelled(Exception):
    """Raised when a search's ``should_cancel`` returns true; nothing partial is kept."""


@dataclass(frozen=True, eq=False)
class RtsSearchResult:
    """One search's verdict for every pixel of the frame.

    ``kind`` (``KIND_*``) and ``reason`` (``REASON_*``) say what was found
    and why. ``score`` is amplitude over noise (the two-level score or
    separation; A/σ for single-frame RTS), 0 where nothing was found;
    ``amplitude`` the level difference or A; ``events`` the transitions or
    the group's size; ``confidence`` the mixture's BIC improvement and
    ``occupancy`` its smaller state's fraction (NaN where not fitted);
    ``examined`` whether the screen passed the pixel.

    With the classes (``params.classes``; ``defects.py``): ``defect`` and
    ``polarity`` codes, the clipped ``sigma`` and standard deviation
    ``std``, the excursions ``up`` and ``down``, ``levels`` (distinct
    levels), and ``typical_sigma``, the median clipped σ. Without them
    those arrays are None.
    """

    params: RtsSearchParams
    frames: int
    kind: np.ndarray
    reason: np.ndarray
    score: np.ndarray
    amplitude: np.ndarray
    events: np.ndarray
    confidence: np.ndarray
    occupancy: np.ndarray
    examined: np.ndarray
    defect: np.ndarray | None = None
    polarity: np.ndarray | None = None
    sigma: np.ndarray | None = None
    std: np.ndarray | None = None
    up: np.ndarray | None = None
    down: np.ndarray | None = None
    levels: np.ndarray | None = None
    typical_sigma: float = math.nan

    @property
    def shape(self) -> tuple[int, int]:
        return tuple(self.kind.shape)  # type: ignore[return-value]

    def count(self, code: int | None = None) -> int:
        """Pixels of kind *code*, or of any RTS kind when None."""
        if code is None:
            return int(np.count_nonzero(self.kind))
        return int(np.count_nonzero(self.kind == code))

    def count_class(self, code: int | None = None) -> int:
        """Pixels of class *code* (``DEFECT_*``), or of any class when None
        (0 without the classes)."""
        if self.defect is None:
            return 0
        if code is None:
            return int(np.count_nonzero(self.defect))
        return int(np.count_nonzero(self.defect == code))

    @property
    def nbytes(self) -> int:
        return int(sum(a.nbytes for a in _arrays(self)))


@dataclass(frozen=True, eq=False)
class SweepResult:
    """Several searches of the same frames (``sweep``).

    ``found`` holds, per pixel, a bit per run that found RTS (bit *i* for
    run *i*); ``added[i]`` counts the pixels run *i* found that no earlier
    run did.
    """

    results: tuple[RtsSearchResult, ...]
    found: np.ndarray  # uint64

    @property
    def counts(self) -> tuple[int, ...]:
        return tuple(r.count() for r in self.results)

    @property
    def added(self) -> tuple[int, ...]:
        seen = np.zeros(self.found.shape, dtype=bool)
        out = []
        for result in self.results:
            hit = result.kind != KIND_NONE
            out.append(int(np.count_nonzero(hit & ~seen)))
            seen |= hit
        return tuple(out)

    @property
    def union(self) -> np.ndarray:
        """Pixels any run found."""
        return np.asarray(self.found != 0)

    def votes(self) -> np.ndarray:
        """How many runs found each pixel."""
        votes = np.zeros(self.found.shape, dtype=np.int16)
        for i in range(len(self.results)):
            votes += ((self.found >> np.uint64(i)) & np.uint64(1)).astype(np.int16)
        return votes


def default_workers() -> int:
    return max(1, min(MAX_WORKERS, os.cpu_count() or 1))


def plan_tiles(
    frame_shape: tuple[int, int],
    frames: int,
    working_bytes: int = DEFAULT_WORKING_BYTES,
    workers: int = 1,
    runs: int = 1,
    class_runs: int = 0,
) -> tuple[int, int, int]:
    """Return ``(rows, columns, workers)`` for a search within *working_bytes*.

    Every tile holds every frame of the range, and up to *workers* tiles are
    measured at once beside the *runs* full-frame results (*class_runs* of
    them with the classes). Whole rows are
    used when one fits; otherwise single rows split into columns. Fewer
    workers are used when a pixel each would not fit. Raises ``MemoryError``
    when not even one pixel's frames fit.
    """
    ny, nx = frame_shape
    available = working_bytes - ny * nx * (
        runs * RESULT_BYTES_PER_PIXEL + class_runs * CLASS_BYTES_PER_PIXEL
    )
    per_pixel = frames * BYTES_PER_SAMPLE
    fit = available // per_pixel if available > 0 else 0
    if fit < 1:
        raise MemoryError(
            f"an RTS search of {frames} frames of {nx} × {ny} needs more than the "
            f"{working_bytes / 2**20:.0f} MiB working budget"
        )
    workers = int(max(1, min(workers, fit, ny * nx)))
    pixels = fit // workers
    if pixels >= nx:
        return int(min(ny, pixels // nx)), nx, workers
    return 1, int(pixels), workers


def working_bytes_needed(
    frame_shape: tuple[int, int],
    frames: int,
    working_bytes: int = DEFAULT_WORKING_BYTES,
    workers: int = 1,
    runs: int = 1,
    class_runs: int = 0,
) -> int:
    """Upper estimate of the memory a search needs, including its results."""
    ny, nx = frame_shape
    rows, columns, workers = plan_tiles(
        frame_shape, frames, working_bytes, workers, runs, class_runs
    )
    return workers * rows * columns * frames * BYTES_PER_SAMPLE + ny * nx * (
        runs * RESULT_BYTES_PER_PIXEL + class_runs * CLASS_BYTES_PER_PIXEL
    )


def search(
    frames: Any,
    params: RtsSearchParams = COMBINED,
    *,
    z_range: builtins.slice | None = None,
    offsets: np.ndarray | None = None,
    master: np.ndarray | None = None,
    rms_map: np.ndarray | None = None,
    working_bytes: int = DEFAULT_WORKING_BYTES,
    workers: int | None = None,
    tile: tuple[int, int] | None = None,
    should_cancel: Callable[[], bool] | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> RtsSearchResult:
    """Search *frames* over *z_range* (all frames by default) with *params*.

    Level: ``frame_median`` subtracts *offsets* (one per frame of the whole
    stack) or, without them, each frame's finite median; ``master_and_frame``
    subtracts *master* and then each residual frame's finite median, as the
    analyzer does. The ``variance`` screens use *rms_map* when given, else
    each pixel's RMS over the range. *should_cancel* is checked before each
    frame or tile is read and raises ``SearchCancelled``; *progress(done,
    total)* reports pixels measured.
    """
    return _run(
        frames,
        [params],
        z_range=z_range,
        offsets=offsets,
        master=master,
        rms_map=rms_map,
        working_bytes=working_bytes,
        workers=workers,
        tile=tile,
        should_cancel=should_cancel,
        progress=progress,
    )[0]


def sweep(
    frames: Any,
    base: RtsSearchParams,
    variations: Sequence[RtsSearchParams | dict[str, Any]],
    **kwargs: Any,
) -> SweepResult:
    """Search *frames* once per variation of *base* (each a parameter set or a
    dict of fields to change), reading each tile once; *kwargs* as ``search``.

    The runs must share the level correction (``level``), since the tiles
    are corrected once. At most 64 runs.
    """
    runs = [
        v if isinstance(v, RtsSearchParams) else replace(base, **v) for v in variations
    ]
    if not runs:
        raise ValueError("a sweep needs at least one run")
    if len(runs) > 64:
        raise ValueError("a sweep holds at most 64 runs")
    if len({r.level for r in runs}) > 1:
        raise ValueError("the runs of a sweep must share the level correction")
    results = _run(frames, runs, **kwargs)
    found = np.zeros(results[0].shape, dtype=np.uint64)
    for i, result in enumerate(results):
        found |= (result.kind != KIND_NONE).astype(np.uint64) << np.uint64(i)
    return SweepResult(tuple(results), found)


# ---------------------------------------------------------------------------
# The engine
# ---------------------------------------------------------------------------


class _Reader:
    def __init__(self, frames: Any):
        self.frames = frames
        self.shape = tuple(int(v) for v in frames.shape)
        if len(self.shape) != 3:
            raise ValueError(
                f"frames must be 3-D (frames, rows, columns), not {self.shape}"
            )
        self._read = getattr(frames, "read", None)

    def read(
        self, zs: builtins.slice, ys: builtins.slice, xs: builtins.slice
    ) -> np.ndarray:
        if self._read is not None:
            return np.asarray(self._read(zs, ys, xs))
        return np.asarray(self.frames[zs, ys, xs])


def _run(
    frames: Any,
    runs: list[RtsSearchParams],
    *,
    z_range: builtins.slice | None = None,
    offsets: np.ndarray | None = None,
    master: np.ndarray | None = None,
    rms_map: np.ndarray | None = None,
    working_bytes: int = DEFAULT_WORKING_BYTES,
    workers: int | None = None,
    tile: tuple[int, int] | None = None,
    should_cancel: Callable[[], bool] | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> list[RtsSearchResult]:
    reader = _Reader(frames)
    nz, ny, nx = reader.shape
    zs = builtins.slice(*(z_range or builtins.slice(0, nz)).indices(nz))
    if zs.step != 1:
        raise ValueError("the frame range must be contiguous")
    n = zs.stop - zs.start
    if n < 2:
        raise ValueError("a search needs at least two frames")
    level = runs[0].level

    def check_cancel() -> None:
        if should_cancel is not None and should_cancel():
            raise SearchCancelled()

    # Level correction: (master, per-frame offsets over the range).
    master_f: np.ndarray | None = None
    frame_offsets: np.ndarray | None = None
    if level == "master_and_frame":
        if master is None:
            raise ValueError("level master_and_frame needs a master bias")
        master_f = np.asarray(master, dtype=np.float64)
        if master_f.shape != (ny, nx):
            raise ValueError(
                f"the master bias is {master_f.shape}, the frames {(ny, nx)}"
            )
        frame_offsets = _frame_medians(reader, zs, master_f, check_cancel)
    elif level == "frame_median":
        if offsets is not None:
            all_offsets = np.asarray(offsets, dtype=np.float64)
            if all_offsets.shape != (nz,):
                raise ValueError(
                    f"expected {nz} frame offsets, got shape {all_offsets.shape}"
                )
            frame_offsets = np.where(np.isfinite(all_offsets), all_offsets, 0.0)[zs]
        else:
            frame_offsets = _frame_medians(reader, zs, None, check_cancel)

    rows, columns, workers = plan_tiles(
        (ny, nx),
        n,
        working_bytes,
        default_workers() if workers is None else workers,
        runs=len(runs),
        class_runs=sum(r.classes for r in runs),
    )
    if tile is not None:
        rows, columns = tile
    if rows < 1 or columns < 1:
        raise ValueError("tile rows and columns must be at least 1")
    tiles = [
        (
            builtins.slice(y0, min(ny, y0 + rows)),
            builtins.slice(x0, min(nx, x0 + columns)),
        )
        for y0 in range(0, ny, rows)
        for x0 in range(0, nx, columns)
    ]

    quantum: list[float | None] = [
        None
    ]  # 1 once the frames are seen to be whole numbers

    # Tile buffers: each tile's samples go into a buffer from this list, which
    # comes back once the tile's results are stored (see Workspace).
    free: list[Workspace] = []

    def corrected(
        ys: builtins.slice, xs: builtins.slice
    ) -> tuple[np.ndarray, Workspace]:
        values = reader.read(zs, ys, xs)
        if np.issubdtype(values.dtype, np.integer):
            quantum[0] = 1.0
        holder = free.pop() if free else Workspace()
        # Each pixel's frames contiguous: the models sort along frames.
        flat = holder.array("flat", (n, values.size // n))
        np.copyto(flat, values.reshape(n, -1), casting="unsafe")
        del values
        if master_f is not None:
            flat -= master_f[ys, xs].reshape(1, -1)
        if frame_offsets is not None:
            flat -= frame_offsets[:, None]
        return flat, holder

    # The variance screen's RMS, from rms_map or a first pass.
    rms: np.ndarray | None = None
    if any(r.screen != "none" for r in runs):
        if rms_map is not None:
            rms = np.asarray(rms_map, dtype=np.float64)
            if rms.shape != (ny, nx):
                raise ValueError(f"the RMS map is {rms.shape}, the frames {(ny, nx)}")
        else:
            rms = np.empty((ny, nx))
            for ys, xs in tiles:
                check_cancel()
                flat, holder = corrected(ys, xs)
                rms[ys, xs] = _column_std(flat, holder).reshape(ys.stop - ys.start, -1)
                free.append(holder)
        valid = rms[np.isfinite(rms) & (rms >= 0)]
        median_rms = float(np.median(valid)) if valid.size else math.nan

    # The classes' typical σ (per excursion K), from evenly spaced rows.
    typicals: dict[float, float] = {}
    class_ks = sorted({r.excursion_k for r in runs if r.classes})
    if class_ks:
        sigmas: dict[float, list[np.ndarray]] = {k: [] for k in class_ks}
        for y in typical_rows(ny):
            check_cancel()
            flat, holder = corrected(
                builtins.slice(int(y), int(y) + 1), builtins.slice(0, nx)
            )
            for k, values in _row_sigmas(flat, class_ks).items():
                sigmas[k].append(values)
            free.append(holder)
        typicals = {k: typical_sigma(np.concatenate(v)) for k, v in sigmas.items()}
    results = [_empty_result(r, n, (ny, nx)) for r in runs]
    results = [
        replace(r, typical_sigma=typicals[r.params.excursion_k])
        if r.params.classes
        else r
        for r in results
    ]
    run_typicals = [
        typicals.get(r.excursion_k, math.nan) if r.classes else math.nan for r in runs
    ]
    total, done = ny * nx, 0

    def store(
        ys: builtins.slice, xs: builtins.slice, outs: list[tuple[np.ndarray, ...]]
    ) -> None:
        nonlocal done
        shape = (ys.stop - ys.start, xs.stop - xs.start)
        for result, out in zip(results, outs, strict=False):
            for image, values in zip(_arrays(result), out, strict=False):
                image[ys, xs] = values.reshape(shape)
        done += shape[0] * shape[1]
        if progress is not None:
            progress(done, total)

    def screens(ys: builtins.slice, xs: builtins.slice) -> list[np.ndarray | None]:
        out: list[np.ndarray | None] = []
        for r in runs:
            if r.screen == "none":
                out.append(None)
                continue
            assert rms is not None
            block = rms[ys, xs].ravel()
            out.append(
                np.isfinite(block) & (block > median_rms * math.sqrt(r.variance_factor))
            )
        return out

    running: deque[tuple[builtins.slice, builtins.slice, Future, Workspace]] = deque()

    def store_next() -> None:
        ys, xs, future, holder = running.popleft()
        store(ys, xs, future.result())
        free.append(holder)

    with ThreadPoolExecutor(
        max_workers=workers, thread_name_prefix="isw-rts-search"
    ) as pool:
        try:
            for ys, xs in tiles:
                check_cancel()
                flat, holder = corrected(ys, xs)
                running.append(
                    (
                        ys,
                        xs,
                        pool.submit(
                            _tile, flat, runs, screens(ys, xs), quantum[0], run_typicals
                        ),
                        holder,
                    )
                )
                del flat
                while len(running) >= workers:
                    store_next()
            while running:
                store_next()
        finally:
            for _, _, future, _ in running:
                future.cancel()
    return [_classify(r) if r.params.classes else r for r in results]


def _row_sigmas(flat: np.ndarray, ks: list[float]) -> dict[float, np.ndarray]:
    """Each column's clipped σ for each excursion K in *ks* (finite samples only)."""
    finite = np.isfinite(flat).all(axis=0)
    s = np.sort(flat[:, finite], axis=0)
    out = {
        k: _rts_baseline_sorted(s, k).sigma if s.shape[1] else np.empty(0) for k in ks
    }
    for c in np.flatnonzero(~finite):
        column = flat[:, c]
        values = column[np.isfinite(column)]
        for k in ks:
            out[k] = np.append(out[k], pixel_measures(values, k)[0])
    return out


def _column_std(flat: np.ndarray, ws: Workspace) -> np.ndarray:
    """``flat.std(axis=0, ddof=1)``, step by step in a work array."""
    n = flat.shape[0]
    work = ws.array("std", flat.shape)
    with np.errstate(divide="ignore", invalid="ignore"):  # non-finite columns: NaN
        np.subtract(flat, flat.sum(axis=0) / n, out=work)
        np.multiply(work, work, out=work)
        return np.asarray(np.sqrt(work.sum(axis=0) / max(n - 1, 0)))


def _frame_medians(
    reader: _Reader,
    zs: builtins.slice,
    master: np.ndarray | None,
    check_cancel: Callable[[], None],
) -> np.ndarray:
    """Each frame's finite median (of frame − *master* when given), 0 when none."""
    _, ny, nx = reader.shape
    medians = np.zeros(zs.stop - zs.start)
    everything = builtins.slice(0, None)
    ws = Workspace()  # one frame's values and mask, reused from frame to frame
    values = ws.array("frame", (ny * nx,))
    image = values.reshape(ny, nx)  # a view, in row order
    finite = ws.array("finite", (ny * nx,), np.bool_)
    for i, z in enumerate(range(zs.start, zs.stop)):
        check_cancel()
        np.copyto(
            image,
            reader.read(builtins.slice(z, z + 1), everything, everything)[0],
            casting="unsafe",
        )
        if master is not None:
            np.subtract(image, master, out=image)
        np.isfinite(values, out=finite)
        if finite.all():
            medians[i] = float(np.median(values, overwrite_input=True))
        else:
            kept = values[finite]
            medians[i] = float(np.median(kept)) if kept.size else 0.0
    return medians


def _empty_result(
    params: RtsSearchParams, frames: int, shape: tuple[int, int]
) -> RtsSearchResult:
    return RtsSearchResult(
        params=params,
        frames=frames,
        kind=np.zeros(shape, dtype=np.int8),
        reason=np.zeros(shape, dtype=np.int8),
        score=np.zeros(shape),
        amplitude=np.zeros(shape, dtype=np.float32),
        events=np.zeros(shape, dtype=np.int32),
        confidence=np.full(shape, np.nan, dtype=np.float32),
        occupancy=np.full(shape, np.nan, dtype=np.float32),
        examined=np.zeros(shape, dtype=bool),
        **(_class_arrays(shape) if params.classes else {}),
    )


def _class_arrays(shape: tuple[int, int]) -> dict[str, Any]:
    return {
        "defect": np.zeros(shape, dtype=np.int8),
        "polarity": np.zeros(shape, dtype=np.int8),
        "sigma": np.full(shape, np.nan, dtype=np.float32),
        "std": np.full(shape, np.nan, dtype=np.float32),
        "up": np.zeros(shape, dtype=np.int16),
        "down": np.zeros(shape, dtype=np.int16),
        "levels": np.zeros(shape, dtype=bool),
    }


# The result's per-pixel arrays, in the order _run_tile returns them (the
# classes' last).
_ARRAY_FIELDS = tuple(
    f.name
    for f in fields(RtsSearchResult)
    if f.name not in ("params", "frames", "typical_sigma")
)


def _arrays(result: RtsSearchResult) -> tuple[np.ndarray, ...]:
    """The result's arrays: without the classes, theirs are left out."""
    values = (getattr(result, name) for name in _ARRAY_FIELDS)
    return tuple(v for v in values if v is not None)


def _classify(result: RtsSearchResult) -> RtsSearchResult:
    """*result* with its classes assigned once every tile is measured (the
    tiles leave RTS in ``defect`` and the lean in ``polarity``)."""
    d, p, sigma, up, down, levels = (
        result.defect,
        result.polarity,
        result.sigma,
        result.up,
        result.down,
        result.levels,
    )
    assert (
        d is not None
        and p is not None
        and sigma is not None
        and up is not None
        and down is not None
        and levels is not None
    )
    typical = result.typical_sigma
    defect, polarity = assign_classes(
        d,
        result.kind,
        levels,
        sigma,
        up,
        down,
        p,
        noise_factor=result.params.noise_factor,
        typical=typical,
    )
    d[...] = defect
    p[...] = polarity
    return result


_THREAD = threading.local()


def _workspace() -> Workspace:
    """This thread's work arrays, kept from tile to tile."""
    ws = getattr(_THREAD, "workspace", None)
    if ws is None:
        ws = _THREAD.workspace = Workspace()
    return ws


def _tile(
    flat: np.ndarray,
    runs: list[RtsSearchParams],
    screens: list[np.ndarray | None],
    quantum: float | None = None,
    typicals: list[float] | None = None,
) -> list[tuple[np.ndarray, ...]]:
    """Each run's arrays (in ``_arrays`` order) for the columns of *flat*."""
    ws = _workspace()
    outs = []
    rounded: np.ndarray | None = None
    for i, (params, screen) in enumerate(zip(runs, screens, strict=False)):
        x = flat
        if params.float32_samples:
            if rounded is None:
                single = ws.array("float32", flat.shape, np.float32)
                np.copyto(single, flat, casting="same_kind")
                rounded = ws.array("rounded", flat.shape)
                np.copyto(rounded, single)
            x = rounded
        outs.append(
            _run_tile(
                x,
                params,
                screen,
                quantum,
                ws,
                math.nan if typicals is None else typicals[i],
            )
        )
    return outs


def _run_tile(
    flat: np.ndarray,
    params: RtsSearchParams,
    screen: np.ndarray | None,
    quantum: float | None = None,
    ws: Workspace | None = None,
    typical: float = math.nan,
) -> tuple[np.ndarray, ...]:
    """One run on a tile. *quantum* is the frames' quantization step when known
    (1 for whole-number frames), else each pixel's smallest gap is used. Work
    arrays come from *ws*. *typical* is the classes' typical σ."""
    n, pixels = flat.shape
    kind = np.zeros(pixels, dtype=np.int8)
    score = np.zeros(pixels)
    amplitude = np.zeros(pixels, dtype=np.float32)
    events = np.zeros(pixels, dtype=np.int32)
    confidence = np.full(pixels, np.nan, dtype=np.float32)
    occupancy = np.full(pixels, np.nan, dtype=np.float32)
    examined = np.ones(pixels, dtype=bool) if screen is None else screen.copy()
    defect = np.zeros(pixels, dtype=np.int8)
    polarity = np.zeros(pixels, dtype=np.int8)
    sigma = np.full(pixels, np.nan, dtype=np.float32)
    std = np.full(pixels, np.nan, dtype=np.float32)
    up = np.zeros(pixels, dtype=np.int16)
    down = np.zeros(pixels, dtype=np.int16)
    levels = np.zeros(pixels, dtype=bool)

    def arrays() -> tuple[np.ndarray, ...]:
        return (
            kind,
            reason,
            score,
            amplitude,
            events,
            confidence,
            occupancy,
            examined,
            defect,
            polarity,
            sigma,
            std,
            up,
            down,
            levels,
        )

    finite_samples = work_array(ws, "m1", flat.shape, np.bool_, like=flat)
    np.isfinite(flat, out=finite_samples)
    finite = finite_samples.all(axis=0)
    if params.screen == "variance_or_excursion":
        examined |= _excursion_screen(flat, finite, params, ws)
    reason = np.where(examined, REASON_NONE, REASON_NOT_EXAMINED).astype(np.int8)
    columns = np.flatnonzero(examined)
    if columns.size == 0:
        return arrays()
    settings = params.rts_settings
    full = FrameRange.full(n)
    # Columns with non-finite samples are measured one by one by Inspect's
    # metrics: they use only the finite frames, a count that differs.
    awkward = columns[~finite[columns]]
    clean = columns[finite[columns]]
    s: np.ndarray | None = None
    if clean.size and (
        params.single_frame or params.two_level == "split" or params.classes
    ):
        samples = flat if clean.size == pixels else np.asfortranarray(flat[:, clean])
        # One sort serves both screens; the baseline first, as the levels overwrite it.
        s = sorted_copy(samples, ws, "sorted")
    hits = np.zeros(pixels, dtype=np.int64)
    if params.two_level == "mixture" and params.hit_frames:
        if s is not None:
            hits[clean] = count_hits(s, params.hit_frames)
        elif clean.size:
            hits[clean] = count_hits(
                sorted_copy(np.asfortranarray(flat[:, clean]), ws, "sorted"),
                params.hit_frames,
            )
        for c in awkward:
            column = flat[:, c]
            values = np.sort(column[np.isfinite(column)])[:, None]
            hits[c] = count_hits(values, params.hit_frames)[0]
    k = settings.spike_k
    baseline_wanted = params.classes or (
        params.single_frame and n >= RTS_SPIKE_MIN_FRAMES
    )
    if s is not None and baseline_wanted:
        samples = flat if clean.size == pixels else flat[:, clean]
        fit = _rts_baseline_sorted(s, k, ws)
        deviation = work_array(ws, "a", samples.shape, like=samples)
        np.subtract(samples, fit.baseline, out=deviation)
        size = work_array(ws, "b", samples.shape, like=samples)
        np.abs(deviation, out=size)
        if params.classes:
            beyond = work_array(ws, "m1", samples.shape, np.bool_, like=samples)
            np.greater(size, k * excursion_sigma(fit.sigma, typical), out=beyond)
            side = work_array(ws, "m2", samples.shape, np.bool_, like=samples)
            np.greater(deviation, 0, out=side)
            np.logical_and(side, beyond, out=side)
            up[clean] = np.count_nonzero(side, axis=0)
            np.less(deviation, 0, out=side)
            np.logical_and(side, beyond, out=side)
            down[clean] = np.count_nonzero(side, axis=0)
            sigma[clean] = fit.sigma
            std[clean] = _column_std(samples, ws if ws is not None else Workspace())
            lean = samples.sum(axis=0) / n - fit.baseline
            polarity[clean] = np.where(lean >= 0, POLARITY_UP, POLARITY_DOWN)
    if params.classes:
        for c in awkward:
            column = flat[:, c]
            sigma[c], std[c], up[c], down[c], polarity[c] = pixel_measures(
                column[np.isfinite(column)], k, typical
            )
    if params.single_frame:
        spiky = list(awkward)
        if s is not None and n >= RTS_SPIKE_MIN_FRAMES:
            out = work_array(ws, "m1", samples.shape, np.bool_, like=samples)
            np.greater(
                size, settings.spike_k * fit.sigma * (1.0 - _SCREEN_MARGIN), out=out
            )
            side = work_array(ws, "m2", samples.shape, np.bool_, like=samples)
            np.greater(deviation, 0, out=side)
            np.logical_and(side, out, out=side)
            ups = np.count_nonzero(side, axis=0)
            np.less(deviation, 0, out=side)
            np.logical_and(side, out, out=side)
            downs = np.count_nonzero(side, axis=0)
            possible = (
                ((ups > 0) & (downs > 0) & (ups + downs >= params.min_group))
                | (ups >= RTS_SPIKE_MIN_ONE_SIDED)
                | (downs >= RTS_SPIKE_MIN_ONE_SIDED)
            )
            spiky += list(clean[possible])
        for c in spiky:
            spikes = rts_spikes(
                flat[:, c],
                analysis_range=full,
                settings=settings,
                min_events=params.min_group,
            )
            if spikes.kind == "rts" or (
                spikes.kind == "one-sided" and params.one_sided
            ):
                kind[c] = KIND_PM if spikes.kind == "rts" else KIND_ONE_SIDED
                reason[c] = REASON_PM if spikes.kind == "rts" else REASON_ONE_SIDED
                score[c] = spikes.score
                amplitude[c] = spikes.amplitude
                events[c] = int(np.count_nonzero(spikes.grouped))
            if (
                params.classes
                and spikes.kind == "rts"
                and min(spikes.grouped_positive, spikes.grouped_negative)
                >= params.min_events_each
            ):
                defect[c] = DEFECT_RTS
    if params.two_level == "split":
        two_level = list(awkward)
        if s is not None and n >= max(RTS_MIN_FRAMES, 2 * params.min_state_frames):
            level_score = _rts_levels_sorted(s, params.min_state_frames, ws).score
            two_level += list(
                clean[level_score >= settings.threshold(n) * (1.0 - _SCREEN_MARGIN)]
            )
        for c in two_level:  # after the single-frame metric: two-level wins
            metrics = rts_metrics(
                flat[:, c],
                analysis_range=full,
                settings=settings,
                min_state_frames=params.min_state_frames,
                min_dwell=params.min_dwell,
            )
            if metrics.kind == "rts":
                kind[c] = KIND_TWO_LEVEL
                reason[c] = REASON_TWO_LEVEL
                score[c] = metrics.score
                amplitude[c] = metrics.amplitude
                events[c] = metrics.transitions
            elif metrics.kind == "step" and kind[c] == KIND_NONE:
                reason[c] = REASON_STEP
    elif params.two_level == "mixture":
        if params.thresholds == "fixed":
            threshold: float | Callable[[int, np.ndarray], np.ndarray] = params.bic_min
        else:
            rate = params.false_alarm_rate
            threshold = lambda frames, ratio: mixture_threshold(frames, rate, ratio)  # noqa: E731
        sub = flat if columns.size == pixels else np.asfortranarray(flat[:, columns])
        limits: dict[str, Any] = {
            "bic_min": threshold,
            "min_separation_sigma": params.min_separation_sigma,
            "min_state_frames": params.min_state_frames,
            "min_state_fraction": params.min_state_fraction,
            "min_dwell": params.min_dwell,
            "purity": params.purity_max_sigma,
            "quantization_floor": params.quantization_floor,
            "quantum": quantum,
            "ws": ws,
        }
        mix = mixture_tile(sub, **limits)
        hits[columns[mix.verdict == MIX_RTS]] = 0  # two levels despite any hit
        again = np.flatnonzero(hits[columns])
        if again.size:
            refit_without_hits(sub, mix, again, hits[columns][again], **limits)
        confidence[columns] = mix.confidence
        occupancy[columns] = mix.minority
        rts = mix.verdict == MIX_RTS
        hit = columns[rts]  # two-level wins
        kind[hit] = KIND_TWO_LEVEL
        reason[hit] = REASON_TWO_LEVEL
        score[hit] = mix.separation[rts]
        amplitude[hit] = mix.amplitude[rts]
        events[hit] = mix.transitions[rts]
        unmarked = ~rts & (kind[columns] == KIND_NONE)
        reason[columns[unmarked]] = [MIX_REASONS[int(v)] for v in mix.verdict[unmarked]]
    if params.classes:
        for c in np.flatnonzero(kind == KIND_TWO_LEVEL):
            refit = refit_levels(
                without_hits(flat[:, c], int(hits[c])), params, quantum
            )
            levels[c] = refit is not None and refit.kind == KIND_TWO_LEVEL
    return arrays()


def _excursion_screen(
    flat: np.ndarray,
    finite: np.ndarray,
    params: RtsSearchParams,
    ws: Workspace | None = None,
) -> np.ndarray:
    """Columns with ``min_group`` finite samples beyond ``screen_excursion_k`` σ of
    their baseline (Inspect's clipped noise)."""
    passed = np.zeros(flat.shape[1], dtype=bool)
    clean = np.flatnonzero(finite)
    if clean.size:
        samples = flat if clean.size == flat.shape[1] else flat[:, clean]
        fit = _rts_baseline_sorted(
            sorted_copy(samples, ws, "sorted"), params.screen_excursion_k, ws
        )
        size = work_array(ws, "a", samples.shape, like=samples)
        np.subtract(samples, fit.baseline, out=size)
        np.abs(size, out=size)
        beyond = work_array(ws, "m1", samples.shape, np.bool_, like=samples)
        np.greater(size, params.screen_excursion_k * fit.sigma, out=beyond)
        passed[clean] = np.count_nonzero(beyond, axis=0) >= params.min_group
    for c in np.flatnonzero(~finite):
        x = flat[:, c][np.isfinite(flat[:, c])]
        if x.size:
            fit = _rts_baseline_sorted(np.sort(x)[:, None], params.screen_excursion_k)
            passed[c] = (
                np.count_nonzero(
                    np.abs(x - fit.baseline[0])
                    > params.screen_excursion_k * fit.sigma[0]
                )
                >= params.min_group
            )
    return passed
