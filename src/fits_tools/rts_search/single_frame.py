#  Copyright (C) 2026
#  Smithsonian Astrophysical Observatory, Cambridge, MA, USA
#  For conditions of distribution and use, see copyright notice in "copyright"

"""Inspect's single-frame (±A, one-sided) RTS metric (cube plan P6a2-P6a4), moved
here unchanged in P6d1. No Qt, and nothing else from isw-inspect.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np

from .split import (
    _MAD_SIGMA,
    DEFAULT_RTS_SETTINGS,
    FrameWindow,
    RtsSettings,
    purity_limit,
    robust_spread,
)
from .workspace import Workspace, column_median, smallest_gap
from .workspace import array as work_array

# ---------------------------------------------------------------------------
# Single-frame RTS (three levels, as correlated double sampling shows it)
# ---------------------------------------------------------------------------

# Bump when the single-frame RTS definition changes.
RTS_SPIKE_VERSION = 2
# A series needs this many finite frames. With fewer, a pure-noise series
# whose core happens to be tight shows matching excursions of both signs:
# per 4 M pixels, about 80 at 20 frames, 10 at 25, and up to 1 at 40 and 50;
# none from 60 (tools/rts_calibration.py, seeds 2026 and 99, 2026-12-17).
RTS_SPIKE_MIN_FRAMES = 60
# A frame is an excursion when it lies more than this many sigma from the baseline.
RTS_SPIKE_K = 5.0
# Excursions belong to one ±A group when their sizes lie within this many
# sigma of the group's size.
RTS_SPIKE_TOLERANCE = 3.0
# A ±A group needs at least this many excursions, with both signs present.
RTS_SPIKE_MIN_EVENTS = 3
# One-sided RTS needs at least this many excursions of one sign, all within
# the purity limit (RTS_PURITY).
RTS_SPIKE_MIN_ONE_SIDED = 4
RTS_SPIKE_KINDS = ("rts", "one-sided", "excursions", "none")
# A bound on the regrouping in spike_group (it settles in two or three steps).
_SPIKE_GROUP_ITERATIONS = 20
# The noise is the RMS of the frames within K sigma of the baseline (the
# excursion limit, RTS_SPIKE_K by default), iterated this many times from a
# median-absolute-deviation start.
RTS_SPIKE_ITERATIONS = 5


@lru_cache(maxsize=32)
def _clip_sigma(k: float) -> float:
    """Scale for a Gaussian clipped at *k*: 1 / sqrt(E[Z^2 | |Z| < k])."""
    normal = statistics.NormalDist()
    return 1.0 / math.sqrt(1.0 - 2.0 * k * normal.pdf(k) / (2.0 * normal.cdf(k) - 1.0))


@dataclass(frozen=True)
class RtsBaseline:
    """The baseline (median) and clipped noise of each column of a ``(frames, pixels)`` array."""

    baseline: np.ndarray
    sigma: np.ndarray


def rts_baseline(samples: np.ndarray, k: float = RTS_SPIKE_K) -> RtsBaseline:
    """The median and noise of each column of *samples* (frames × pixels, all finite).

    The noise starts as the scaled median absolute deviation (at least the
    floor below, so whole-number data whose median absolute deviation is 0
    starts at its quantization). It is then ``RTS_SPIKE_ITERATIONS`` times replaced by the RMS
    deviation of the frames within *k* sigma of it (the excursion limit),
    scaled for a clipped Gaussian, so excursions are left out however many there are,
    up to about half the frames. Sigma is floored at q/√12, where q is the smallest gap
    between distinct values, as for the two-level metric.
    """
    return _rts_baseline_sorted(
        np.sort(np.asarray(samples, dtype=np.float64), axis=0), k
    )


def _rts_baseline_sorted(
    s: np.ndarray, k: float = RTS_SPIKE_K, ws: Workspace | None = None
) -> RtsBaseline:
    """``rts_baseline`` of columns already sorted; *s* is not changed. Work
    arrays come from *ws* when given."""
    n = s.shape[0]
    if n == 0:
        raise ValueError("no frames")
    baseline = 0.5 * (s[(n - 1) // 2] + s[n // 2])
    deviation = work_array(ws, "a", s.shape, like=s)
    np.subtract(
        s, baseline, out=deviation
    )  # one subtraction: large offsets keep precision
    squared = work_array(ws, "b", s.shape, like=s)
    np.multiply(deviation, deviation, out=squared)
    step = smallest_gap(s, ws)
    floor = np.where(np.isfinite(step), step, 0.0) / math.sqrt(12.0)
    size = work_array(ws, "c", s.shape, like=s)
    np.abs(deviation, out=size)
    sigma = np.maximum(_MAD_SIGMA * column_median(size), floor)
    scale = _clip_sigma(k)
    inside = work_array(ws, "m1", s.shape, np.bool_, like=s)
    kept = work_array(ws, "d", s.shape, like=s)
    for _ in range(RTS_SPIKE_ITERATIONS):
        np.abs(deviation, out=size)
        np.less_equal(size, k * sigma, out=inside)
        count = np.count_nonzero(inside, axis=0)
        kept.fill(0.0)
        np.copyto(kept, squared, where=inside)
        rms = np.sqrt(kept.sum(axis=0) / np.maximum(count, 1))
        sigma = np.maximum(scale * rms, floor)
    return RtsBaseline(np.asarray(baseline), np.asarray(sigma))


def series_baseline(s: np.ndarray, k: float = RTS_SPIKE_K) -> tuple[float, float]:
    """``rts_baseline`` of one sorted series *s* (finite, not empty), as
    (baseline, sigma): the same numbers bit for bit, without the tile's work
    arrays. It stops once sigma repeats, as every later step would repeat it."""
    n = s.size
    baseline = 0.5 * (s[(n - 1) // 2] + s[n // 2])
    deviation = s - baseline
    squared = deviation * deviation
    gaps = s[1:] - s[:-1]
    gaps = gaps[gaps > 0]
    floor = float(gaps.min()) / math.sqrt(12.0) if gaps.size else 0.0
    size = np.abs(deviation)
    # The sizes fall and then rise, so sorting them is quick; the median is np.median's.
    ordered = np.sort(size)
    middle = ordered[n // 2] if n % 2 else (ordered[n // 2 - 1] + ordered[n // 2]) / 2.0
    sigma = max(float(_MAD_SIGMA * middle), floor)
    scale = _clip_sigma(k)
    for _ in range(RTS_SPIKE_ITERATIONS):
        inside = size <= k * sigma
        count = int(np.count_nonzero(inside))
        # Zeros stay in the sum, so it adds in the tile's order.
        rms = math.sqrt(float(np.add.reduce(squared * inside)) / max(count, 1))
        previous, sigma = sigma, max(scale * rms, floor)
        if sigma == previous:
            break
    return float(baseline), sigma


@dataclass(frozen=True, eq=False)
class RtsSpikes:
    """Single-frame (±A) RTS measurement of one series.

    ``excursion_frames`` holds the frame number of each excursion, in
    frame order, with its deviation from the baseline in ``deviations`` and whether it
    belongs to the group in ``grouped``. ``amplitude`` is the group's size
    (NaN without a group of at least two). ``kind`` is "rts" (a ±A group with
    both signs), "one-sided" (at least 4 excursions of one sign whose sizes
    spread no more than the noise; the group is those of one size),
    "excursions", or "none"; ``reason`` says why.
    """

    frames: int
    baseline: float
    sigma: float
    threshold: float
    amplitude: float
    excursion_frames: np.ndarray
    deviations: np.ndarray
    grouped: np.ndarray
    kind: str
    reason: str
    spread_limit: float = math.nan

    @property
    def spread(self) -> float:
        """The robust spread of sizes the purity limit applies to (NaN without a group).

        For one-sided RTS, every excursion of its sign (the set tested); for
        a ±A group, its members.
        """
        if not self.grouped.any():
            return math.nan
        if self.kind == "one-sided":
            sign = self.sides[0]
            return robust_spread(self.deviations[self.deviations * sign > 0])
        return robust_spread(self.deviations[self.grouped])

    @property
    def measured(self) -> bool:
        """Whether there were enough frames for a baseline and noise."""
        return math.isfinite(self.sigma)

    @property
    def limits(self) -> tuple[float, float]:
        """The excursion limits (below, above)."""
        return self.baseline - self.threshold, self.baseline + self.threshold

    @property
    def score(self) -> float:
        """The group's size in units of the noise (NaN without a group)."""
        return self.amplitude / self.sigma if self.sigma > 0 else math.nan

    @property
    def positive(self) -> int:
        return int(np.count_nonzero(self.deviations > 0))

    @property
    def negative(self) -> int:
        return int(np.count_nonzero(self.deviations < 0))

    @property
    def grouped_positive(self) -> int:
        return int(np.count_nonzero(self.grouped & (self.deviations > 0)))

    @property
    def grouped_negative(self) -> int:
        return int(np.count_nonzero(self.grouped & (self.deviations < 0)))

    @property
    def sides(self) -> tuple[int, ...]:
        """The signs (+1, -1) present in the group: where ±A is drawn."""
        return tuple(
            s for s, n in ((1, self.grouped_positive), (-1, self.grouped_negative)) if n
        )

    @property
    def group_name(self) -> str:
        """ "±A", "+A", or "−A": the group's sides, as STATS and the plots label it."""
        names: dict[tuple[int, ...], str] = {(1,): "+A", (-1,): "−A"}
        return names.get(self.sides, "±A")


def spike_group(deviations: np.ndarray, tolerance: float) -> tuple[float, np.ndarray]:
    """The best ±A group among excursion *deviations*: (A, member mask).

    Each excursion's size is tried as the centre; the members are the
    excursions whose size lies within *tolerance* of it. A is then the
    members' median size and the members are taken again about it, until
    they stop changing, so A is always the median of its own members. The
    best group has both signs, then the most members, then the smallest
    spread of sizes, then the smallest A. A is NaN, and no excursion a
    member, when no group has two members.

    Members are always a run of the sorted sizes, so every centre is
    followed at once with ``searchsorted``.
    """
    d = np.asarray(deviations, dtype=np.float64)
    if d.size < 2:
        return math.nan, np.zeros(d.size, dtype=bool)
    order = np.argsort(np.abs(d), kind="stable")
    size = np.abs(d)[order]
    up = np.concatenate([[0], np.cumsum(d[order] > 0)])
    down = np.concatenate([[0], np.cumsum(d[order] < 0)])
    centre = np.unique(size)
    lo = np.searchsorted(size, centre - tolerance, side="left")
    hi = np.searchsorted(size, centre + tolerance, side="right")
    for _ in range(_SPIKE_GROUP_ITERATIONS):
        amplitude = _run_median(size, lo, hi)
        new_lo = np.searchsorted(size, amplitude - tolerance, side="left")
        new_hi = np.searchsorted(size, amplitude + tolerance, side="right")
        if np.array_equal(new_lo, lo) and np.array_equal(new_hi, hi):
            break
        lo, hi = new_lo, new_hi
    amplitude = _run_median(size, lo, hi)
    count = hi - lo
    candidate = np.flatnonzero(count >= 2)
    members = np.zeros(d.size, dtype=bool)
    if candidate.size == 0:
        return math.nan, members
    lo, hi, amplitude, count = (
        lo[candidate],
        hi[candidate],
        amplitude[candidate],
        count[candidate],
    )
    both = ((up[hi] - up[lo]) > 0) & ((down[hi] - down[lo]) > 0)
    spread = size[hi - 1] - size[lo]
    # lexsort sorts by the last key first; the best group comes first.
    best = np.lexsort((amplitude, spread, -count, ~both))[0]
    members[order[lo[best] : hi[best]]] = True
    return float(amplitude[best]), members


def _run_median(size: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Median of each run ``size[lo:hi]`` of the sorted *size* (each run non-empty)."""
    n = hi - lo
    return np.asarray(0.5 * (size[lo + (n - 1) // 2] + size[lo + n // 2]))


def rts_spikes(
    series: np.ndarray,
    *,
    analysis_range: FrameWindow,
    settings: RtsSettings = DEFAULT_RTS_SETTINGS,
    min_events: int = RTS_SPIKE_MIN_EVENTS,
    baseline_sigma: tuple[float, float] | None = None,
) -> RtsSpikes:
    """Measure single-frame (±A) RTS in *series* over *analysis_range*.

    See isw-inspect's development plan's P6a2: the baseline and noise of the finite
    samples (``rts_baseline``, clipped at ``settings.spike_k``), the frames
    more than ``settings.spike_k`` sigma from the baseline (excursions), and the best group of excursions of one size
    (``spike_group``). Both signs in a group of ``RTS_SPIKE_MIN_EVENTS`` is
    RTS as correlated double sampling shows it. Otherwise at least
    ``RTS_SPIKE_MIN_ONE_SIDED`` excursions of one sign whose sizes spread
    within the purity limit (``purity_limit``) is one-sided RTS; its group
    is those within ``RTS_SPIKE_TOLERANCE`` sigma of their median size, and
    the reason names the others of that sign. Other excursions are reported
    as excursions. *min_events* replaces ``RTS_SPIKE_MIN_EVENTS``, and a
    ``settings.purity`` of None lets any spread of sizes pass (P6d1).
    *baseline_sigma* is the window's ``series_baseline`` when the caller has it.
    """
    values = np.asarray(series, dtype=np.float64)
    window = values[analysis_range.slice]
    finite = np.isfinite(window)
    x = window[finite]
    n = int(x.size)
    empty_i, empty_f = np.empty(0, dtype=np.int64), np.empty(0)
    if n < RTS_SPIKE_MIN_FRAMES:
        nan = math.nan
        return RtsSpikes(
            n,
            nan,
            nan,
            nan,
            nan,
            empty_i,
            empty_f,
            np.empty(0, dtype=bool),
            "none",
            f"too few frames ({n} finite, {RTS_SPIKE_MIN_FRAMES} needed)",
        )
    if baseline_sigma is None:
        baseline_sigma = series_baseline(np.sort(x), settings.spike_k)
    baseline, sigma = baseline_sigma
    k = settings.spike_k
    threshold = k * sigma
    deviation = x - baseline
    out = np.abs(deviation) > threshold if sigma > 0 else np.zeros(n, dtype=bool)
    frames_out = (np.flatnonzero(finite) + analysis_range.start)[out]
    deviations = deviation[out]
    amplitude, grouped = spike_group(deviations, RTS_SPIKE_TOLERANCE * sigma)
    limit = (
        math.inf if settings.purity is None else purity_limit(sigma, x, settings.purity)
    )
    result = RtsSpikes(
        n,
        baseline,
        sigma,
        threshold,
        amplitude,
        frames_out,
        deviations,
        grouped,
        "",
        "",
        limit,
    )
    pos, neg = result.positive, result.negative
    gpos, gneg = result.grouped_positive, result.grouped_negative
    if deviations.size == 0:
        return replace(result, kind="none", reason=f"no frame beyond {k:g}σ")
    if gpos and gneg and gpos + gneg >= min_events:
        return replace(
            result,
            kind="rts",
            reason=f"{gpos} up and {gneg} down by about {amplitude:.4g}",
        )
    # (events, spread, sign) of each sign with enough excursions for one-sided RTS.
    sets = [
        (
            int(np.count_nonzero(deviations * s > 0)),
            robust_spread(deviations[deviations * s > 0]),
            s,
        )
        for s in (1, -1)
        if np.count_nonzero(deviations * s > 0) >= RTS_SPIKE_MIN_ONE_SIDED
    ]
    pure = sorted((s for s in sets if s[1] <= limit), key=lambda s: (-s[0], s[1]))
    word = {1: "up", -1: "down"}
    sizes = np.abs(deviations)
    for _, _, sign in pure:
        # The robust spread passes a set in which up to half differ in size,
        # so the group is the excursions within the tolerance of A (P6a4);
        # the others of that sign are named, not counted in. Without the
        # purity limit a set's sizes may share no size at all: a group needs
        # two, or there is no amplitude.
        same_sign = deviations * sign > 0
        first = float(np.median(sizes[same_sign]))
        members = same_sign & (np.abs(sizes - first) <= RTS_SPIKE_TOLERANCE * sigma)
        if np.count_nonzero(members) >= 2:
            break
    else:
        members = None
    if members is not None:
        size = float(np.median(sizes[members]))
        others = same_sign & ~members
        reason = f"{int(members.sum())} {word[sign]} by about {size:.4g}"
        if others.any():
            n = int(others.sum())
            reason += (
                f"; {n} other{'s' if n > 1 else ''} {word[sign]} "
                f"(about {float(np.median(sizes[others])):.4g})"
            )
        return replace(
            result, kind="one-sided", grouped=members, amplitude=size, reason=reason
        )
    if neg == 0 or pos == 0:
        count_text = (
            "1 excursion"
            if deviations.size == 1
            else f"{deviations.size} excursions, all"
        )
        reason = f"{count_text} {word[1 if neg == 0 else -1]}"
    else:
        reason = (
            f"{deviations.size} excursions, no group of "
            f"{min_events} of one size in both directions"
        )
    if sets:
        count, spread, sign = max(sets, key=lambda s: s[0])
        reason += (
            f"; the {count} {word[sign]} spread {spread / sigma:.1f}σ, "
            f"more than the noise (random sizes)"
        )
    return replace(result, kind="excursions", reason=reason)
