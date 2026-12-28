#  Copyright (C) 2026
#  Smithsonian Astrophysical Observatory, Cambridge, MA, USA
#  For conditions of distribution and use, see copyright notice in "copyright"

"""The two-state mixture model of isw-characterize's RTS analyzer (cube plan P6d1).

``mixture_fit`` fits one series as ``rts_bias_analyzer._two_state_fit``
(1.0.0) does: two-means from the 25th and 75th percentiles (at most 30
iterations), a minimum occupancy, the BIC of one Gaussian against two, the
pooled sigma, and the separation of the centres in it. It adds two optional
limits the analyzer lacks, a minimum dwell and a purity limit, and an
optional floor on the variances: q²/12, where q is the smallest gap between
distinct values (the quantization step of whole-number data), as Inspect's
split metric floors its noise. Without it a quiet whole-number pixel whose
values take a few levels splits into states of zero variance and an
enormous BIC improvement (P6d1: 2% of noise pixels with σ 0.5 ADU).

``mixture_tile`` is the same fit vectorized over the columns of a
(frames × pixels) array. Columns whose fit could differ from the scalar
one in the last bits (labels that did not settle, a sample almost
equidistant from the centres, or a statistic within a relative 1e-3 of a
threshold) are refitted with ``mixture_fit``, so the verdicts are the
scalar fit's.

One cosmic-ray hit can hide two clear levels: it widens the single
Gaussian or its state's variance, or takes a state for itself. So a
series the fit rejects can be fitted again without its hits: at most a
few frames, each more than ``HIT_RATIO`` times as far from the median as
every frame kept (``count_hits``). Noise rarely has such frames, and
what is left must pass the same limits for its own number of frames.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from .split import _runs, purity_limit, robust_spread
from .workspace import Workspace, smallest_gap, sorted_copy, variance
from .workspace import array as work_array

MIXTURE_ITERATIONS = 30
MIXTURE_MIN_SAMPLES = 4  # the analyzer's minimum
_TINY = np.finfo(float).tiny
_MARGIN = 1e-3
# A hit is more than this many times as far from the median as any frame kept.
HIT_RATIO = 2.0

# Verdicts (and the reason codes of rts_search's results).
MIX_RTS = 0
MIX_TOO_FEW = 1
MIX_LOW_OCCUPANCY = 2
MIX_SINGLE_STATE = 3  # BIC improvement not above the threshold
MIX_LOW_SEPARATION = 4
MIX_SHORT_DWELL = 5
MIX_IMPURE = 6


@dataclass(frozen=True, eq=False)
class MixtureFit:
    """One series' two-state fit. Statistics are NaN when the fit stopped early."""

    verdict: int
    centers: tuple[float, float]
    occupancy: tuple[float, float]
    amplitude: float
    separation: float
    bic_single: float
    bic_two_state: float
    transitions: int
    labels: np.ndarray

    @property
    def is_rts(self) -> bool:
        return self.verdict == MIX_RTS

    @property
    def confidence(self) -> float:
        """BIC improvement of two states over one (the analyzer's confidence_score)."""
        return self.bic_single - self.bic_two_state

    @property
    def minority(self) -> float:
        return min(self.occupancy)


def min_state_count(n: int, min_state_frames: int, min_state_fraction: float) -> int:
    """Samples each state needs: as the analyzer, at least 2 and ceil(fraction × n)."""
    return max(2, min_state_frames, int(np.ceil(min_state_fraction * n)))


def mixture_fit(
    values: np.ndarray,
    *,
    bic_min: float,
    min_separation_sigma: float,
    min_state_frames: int = 2,
    min_state_fraction: float = 0.0,
    min_dwell: int = 1,
    purity: float | None = None,
    quantization_floor: bool = False,
    quantum: float | None = None,
    ordered: np.ndarray | None = None,
) -> MixtureFit:
    """Fit two states to the finite *values* (one series, in frame order).

    A NaN *bic_min* (no calibrated threshold for so few frames) gives
    ``MIX_TOO_FEW``. *quantum*, when known (1 for whole-number data), is the
    quantization step; otherwise it is the smallest gap between values.
    *ordered* is the finite values sorted, when the caller has them.
    """
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    n = values.size
    nan = math.nan
    empty = np.zeros(n, dtype=np.int8)
    if n < MIXTURE_MIN_SAMPLES or math.isnan(bic_min):
        return MixtureFit(
            MIX_TOO_FEW, (nan, nan), (nan, nan), nan, nan, nan, nan, 0, empty
        )
    if ordered is None:
        ordered = np.sort(values)
    # From here to the BIC, as rts_bias_analyzer._two_state_fit (with the floor).
    if not quantization_floor:
        floor = float(_TINY)
    elif quantum is not None:
        floor = max(quantum * quantum / 12.0, _TINY)
    else:
        floor = _quantization_floor(ordered)
    var = max(variance(values), floor)
    ll1 = -0.5 * n * (np.log(2.0 * np.pi * var) + 1.0)
    centers = np.array([sorted_percentile(ordered, 25), sorted_percentile(ordered, 75)])
    labels = np.zeros(n, dtype=np.int8)
    for _ in range(MIXTURE_ITERATIONS):
        new_labels = (np.abs(values - centers[1]) < np.abs(values - centers[0])).astype(
            np.int8
        )
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for state in (0, 1):
            members = values[labels == state]
            if members.size:
                centers[state] = np.add.reduce(members) / members.size
    counts = np.bincount(labels, minlength=2)
    occupancy = (float(counts[0] / n), float(counts[1] / n))
    transitions = int(np.count_nonzero(labels[1:] != labels[:-1]))
    if np.any(counts < min_state_count(n, min_state_frames, min_state_fraction)):
        return MixtureFit(
            MIX_LOW_OCCUPANCY,
            (float(centers[0]), float(centers[1])),
            occupancy,
            nan,
            nan,
            nan,
            nan,
            transitions,
            labels,
        )
    variances = np.array(
        [max(variance(values[labels == state]), floor) for state in (0, 1)]
    )
    weights = counts / n
    ll2 = float(
        np.sum(
            [
                -0.5 * counts[state] * (np.log(2.0 * np.pi * variances[state]) + 1.0)
                + counts[state] * np.log(weights[state])
                for state in (0, 1)
            ]
        )
    )
    bic1 = float(2.0 * np.log(n) - 2.0 * ll1)
    bic2 = float(5.0 * np.log(n) - 2.0 * ll2)
    pooled_sigma = float(np.sqrt(np.average(variances, weights=counts)))
    amplitude = float(abs(centers[1] - centers[0]))
    separation = amplitude / max(pooled_sigma, _TINY)
    if not (bic1 - bic2) > bic_min:
        verdict = MIX_SINGLE_STATE
    elif not separation >= min_separation_sigma:
        verdict = MIX_LOW_SEPARATION
    else:
        verdict = _dwell_and_purity(values, labels, pooled_sigma, min_dwell, purity)
    return MixtureFit(
        verdict,
        (float(centers[0]), float(centers[1])),
        occupancy,
        amplitude,
        separation,
        bic1,
        bic2,
        transitions,
        labels,
    )


def _quantization_floor(s: np.ndarray) -> float:
    """q²/12 for the sorted series *s* (q its smallest positive gap), at least tiny."""
    gaps = np.diff(s)
    gaps = gaps[gaps > 0]
    return max(float(gaps.min()) ** 2 / 12.0, _TINY) if gaps.size else _TINY


def _dwell_and_purity(
    values: np.ndarray,
    labels: np.ndarray,
    sigma: float,
    min_dwell: int,
    purity: float | None,
) -> int:
    """MIX_RTS, or the first of the optional limits the fitted pixel fails."""
    if min_dwell > 1:
        longest = {0: 0, 1: 0}
        for value, length in _runs(labels):
            longest[value] = max(longest[value], length)
        if min(longest.values()) < min_dwell:
            return MIX_SHORT_DWELL
    if purity is not None:
        limit = purity_limit(sigma, values, purity)
        if max(robust_spread(values[labels == state]) for state in (0, 1)) > limit:
            return MIX_IMPURE
    return MIX_RTS


@dataclass(frozen=True, eq=False)
class MixtureTile:
    """``mixture_fit`` of every column of a tile, as arrays (NaN where not fitted)."""

    verdict: np.ndarray  # int8
    amplitude: np.ndarray
    separation: np.ndarray
    confidence: np.ndarray
    minority: np.ndarray
    transitions: np.ndarray  # int32


# A threshold: a number, or a function of (finite frames, noise ratios σ/q)
# giving one per pixel (calibrated thresholds).
Threshold = float | Callable[[int, np.ndarray], np.ndarray]


def noise_ratio(
    values: np.ndarray, quantum: float | None = None, ordered: np.ndarray | None = None
) -> float:
    """σ/q of a series: its standard deviation over the quantization step
    *quantum*, or over its smallest gap between values when None (inf with a
    single distinct value). *ordered* is the values sorted, when the caller
    has them."""
    s = np.sort(np.asarray(values, dtype=np.float64)) if ordered is None else ordered
    if quantum is None:
        gaps = np.diff(s)
        gaps = gaps[gaps > 0]
        if gaps.size == 0:
            return math.inf
        quantum = float(gaps.min())
    return math.sqrt(variance(s)) / quantum if s.size else math.nan


def mixture_tile(
    flat: np.ndarray,
    *,
    bic_min: Threshold,
    min_separation_sigma: float,
    min_state_frames: int = 2,
    min_state_fraction: float = 0.0,
    min_dwell: int = 1,
    purity: float | None = None,
    quantization_floor: bool = False,
    quantum: float | None = None,
    ws: Workspace | None = None,
) -> MixtureTile:
    """``mixture_fit`` of each column of *flat* (frames × pixels, float64).

    *bic_min* is a number, or a function of a column's finite frame count
    and noise ratios (calibrated thresholds). Work arrays come from *ws*."""
    n, pixels = flat.shape
    threshold: Callable[[int, np.ndarray], np.ndarray]
    if callable(bic_min):
        threshold = bic_min
    else:
        value = float(bic_min)
        threshold = lambda _n, ratio: np.full(np.shape(ratio), value)  # noqa: E731
    kwargs: dict[str, Any] = {
        "min_separation_sigma": min_separation_sigma,
        "min_state_frames": min_state_frames,
        "min_state_fraction": min_state_fraction,
        "min_dwell": min_dwell,
        "purity": purity,
        "quantization_floor": quantization_floor,
        "quantum": quantum,
    }
    out = MixtureTile(
        np.full(pixels, MIX_TOO_FEW, dtype=np.int8),
        np.full(pixels, np.nan),
        np.full(pixels, np.nan),
        np.full(pixels, np.nan),
        np.full(pixels, np.nan),
        np.zeros(pixels, dtype=np.int32),
    )
    finite = np.isfinite(flat).all(axis=0)
    refit = list(np.flatnonzero(~finite))  # their sample counts differ
    clean = np.flatnonzero(finite)
    if clean.size and n >= MIXTURE_MIN_SAMPLES:
        x = flat if clean.size == pixels else np.asfortranarray(flat[:, clean])
        refit += list(
            clean[_vector_fit(x, out, clean, threshold=threshold, ws=ws, **kwargs)]
        )
    for c in refit:
        column = flat[:, c]
        finite_values = column[np.isfinite(column)]
        limit = float(
            threshold(
                finite_values.size, np.array([noise_ratio(finite_values, quantum)])
            )[0]
        )
        fit = mixture_fit(column, bic_min=limit, **kwargs)
        out.verdict[c] = fit.verdict
        out.amplitude[c] = fit.amplitude
        out.separation[c] = fit.separation
        out.confidence[c] = fit.confidence
        out.minority[c] = fit.minority
        out.transitions[c] = fit.transitions
    return out


def count_hits(s: np.ndarray, most: int) -> np.ndarray:
    """How many frames of each sorted, finite column of *s* are hits: the
    largest count up to *most* whose nearest hit lies more than ``HIT_RATIO``
    times as far from the median as the farthest other frame, else 0. (More
    than, so whole-number noise of 2 steps beside 1 is no hit.)"""
    n, pixels = s.shape
    count = np.zeros(pixels, dtype=np.int64)
    if most < 1 or n < 2 * (most + 1):
        return count
    half = n // 2
    median = s[half] if n % 2 else (s[half - 1] + s[half]) / 2.0
    # The farthest frames are among the lowest and the highest.
    far = np.concatenate([median - s[: most + 1], s[-(most + 1) :] - median])
    far.sort(axis=0)
    for hits in range(1, most + 1):
        count[far[-hits] > HIT_RATIO * far[-hits - 1]] = hits
    return count


def hit_mask(values: np.ndarray, hits: int) -> np.ndarray:
    """Which of one series' finite *values* are its *hits* (``count_hits``):
    the frames farthest from the median."""
    distance = np.abs(values - np.median(values))
    mask = np.zeros(values.size, dtype=bool)
    mask[np.argsort(distance, kind="stable")[values.size - hits :]] = True
    return mask


def refit_without_hits(
    flat: np.ndarray, out: MixtureTile, columns: np.ndarray, hits: np.ndarray, **kwargs
) -> None:
    """Fit *columns* of *flat* again without their *hits* frames each, and put
    those now two-level in *out* (as ``mixture_tile`` with *kwargs* fits
    their finite frames); the others keep their first fit."""
    frames = np.count_nonzero(np.isfinite(flat[:, columns]), axis=0) - hits
    for number in np.unique(frames):  # one tile holds series of one length
        same = np.flatnonzero(frames == number)
        for start in range(0, same.size, HIT_BATCH):
            chosen = same[start : start + HIT_BATCH]
            batch = columns[chosen]
            kept = np.empty((int(number), batch.size), order="F")
            for i, (c, count) in enumerate(zip(batch, hits[chosen], strict=True)):
                values = flat[:, c]
                values = values[np.isfinite(values)]
                kept[:, i] = values[~hit_mask(values, int(count))]
            fit = mixture_tile(kept, **kwargs)
            found = fit.verdict == MIX_RTS
            for name in ("verdict", "amplitude", "separation", "confidence"):
                getattr(out, name)[batch[found]] = getattr(fit, name)[found]
            out.minority[batch[found]] = fit.minority[found]
            out.transitions[batch[found]] = fit.transitions[found]


# Columns refitted at once, so the copies stay small beside a tile.
HIT_BATCH = 1024


def sorted_percentile(s: np.ndarray, q: float) -> np.ndarray:
    """``np.percentile(column, q)`` of each sorted column of *s*, bit for bit
    (NumPy's linear method and its interpolation), without sorting again."""
    n = s.shape[0]
    h = (n - 1) * (q / 100.0)
    lo = int(math.floor(h))
    hi = min(lo + 1, n - 1)
    t = h - lo
    a, b = s[lo], s[hi]
    diff = b - a
    return np.asarray(b - diff * (1 - t) if t >= 0.5 else a + diff * t)


def _vector_fit(
    x: np.ndarray,
    out: MixtureTile,
    columns: np.ndarray,
    *,
    threshold: Callable[[int, np.ndarray], np.ndarray],
    min_separation_sigma: float,
    min_state_frames: int,
    min_state_fraction: float,
    min_dwell: int,
    purity: float | None,
    quantization_floor: bool,
    quantum: float | None,
    ws: Workspace | None = None,
) -> np.ndarray:
    """Fit the columns of *x* (all finite) into *out* at *columns*; return the
    positions (in *x*) to refit one by one. Work arrays come from *ws*.

    With c0 < c1 a sample takes the high label when it is nearer c1, which
    on a sorted column makes the low state a prefix: each iteration counts
    the low samples and takes the centres from cumulative sums. The sums are
    of the raw values, so for whole-number data (exact in any order) the
    centres equal the scalar fit's bit for bit. A column is refitted when a
    sample lies within a hair of a midpoint (not exactly on it), when a
    sample exactly on it would be labelled high by the scalar rule, when it
    has not settled, or when a statistic is within a relative 1e-3 of its
    threshold.
    """
    n, pixels = x.shape
    column = np.arange(pixels)
    s = sorted_copy(x, ws, "sorted")
    csum = work_array(ws, "b", (n + 1, pixels), like=x)
    csum[0] = 0.0
    np.cumsum(s, axis=0, out=csum[1:])
    total = csum[-1]
    if quantum is not None:
        step = np.full(pixels, float(quantum))
    else:
        step = smallest_gap(s, ws)
    if quantization_floor:
        floor = np.maximum(np.where(np.isfinite(step), step * step / 12.0, 0.0), _TINY)
    else:
        floor = np.full(pixels, _TINY)
    work = work_array(ws, "a", (n, pixels), like=x)
    np.subtract(x, x.sum(axis=0) / n, out=work)  # x.var(axis=0), step by step
    np.multiply(work, work, out=work)
    raw_var = work.sum(axis=0) / n
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(np.isfinite(step), np.sqrt(raw_var) / step, np.inf)
    bic_min = np.asarray(threshold(n, ratio), dtype=np.float64)
    var = np.maximum(raw_var, floor)
    ll1 = -0.5 * n * (np.log(2.0 * np.pi * var) + 1.0)
    c0 = sorted_percentile(s, 25)
    c1 = sorted_percentile(s, 75)
    k0 = np.full(pixels, n)  # the analyzer starts with every sample low
    active = np.ones(pixels, dtype=bool)
    doubtful = np.zeros(pixels, dtype=bool)
    tolerance = 1e-9 * (np.maximum(np.abs(s[0]), np.abs(s[-1])) + 1.0)
    offset = work  # the variance is done with it
    flags = work_array(ws, "m1", (n, pixels), np.bool_, like=x)
    for _ in range(MIXTURE_ITERATIONS):
        ordered = c1 > c0
        mid = 0.5 * (c0 + c1)
        np.subtract(s, mid, out=offset)
        np.less_equal(offset, 0, out=flags)
        new = np.where(ordered, np.count_nonzero(flags, axis=0), n)
        np.abs(offset, out=offset)
        np.less_equal(offset, tolerance, out=flags)
        near = flags.any(axis=0) & active & ordered
        if near.any():  # usually only exact ties, which are checked below
            loose = work_array(
                ws, "m2", (n, pixels), np.bool_, like=x
            )  # free until the labels
            np.greater(offset, 0, out=loose)
            np.logical_and(loose, flags, out=loose)
            doubtful |= near & loose.any(axis=0)
        np.equal(offset, 0, out=flags)
        tied = flags.any(axis=0) & active & ordered
        if (
            tied.any()
        ):  # a sample exactly on the midpoint (so equal to it): the scalar rule decides
            doubtful |= tied & (np.abs(mid - c1) < np.abs(mid - c0))
        active &= new != k0
        if not active.any():
            break
        k0 = np.where(active, new, k0)
        low = csum[k0, column]
        with np.errstate(invalid="ignore", divide="ignore"):
            c0 = np.where(active & (k0 > 0), low / k0, c0)
            c1 = np.where(active & (k0 < n), (total - low) / (n - k0), c1)
    doubtful |= active  # still changing after the last iteration
    k1 = n - k0
    need = min_state_count(n, min_state_frames, min_state_fraction)
    calibrated = ~np.isnan(bic_min)
    occupied = (np.minimum(k0, k1) >= need) & calibrated
    minority = np.minimum(k0, k1) / n
    mid = 0.5 * (c0 + c1)
    labels = work_array(ws, "m2", (n, pixels), np.bool_, like=x)
    np.greater(x, mid, out=labels)  # frame order, for transitions and dwell
    np.logical_and(labels, c1 > c0, out=labels)
    np.not_equal(labels[1:], labels[:-1], out=flags[:-1])
    transitions = np.count_nonzero(flags[:-1], axis=0).astype(np.int32)
    verdict = np.where(calibrated, MIX_LOW_OCCUPANCY, MIX_TOO_FEW).astype(np.int8)
    amplitude = np.full(pixels, np.nan)
    separation = np.full(pixels, np.nan)
    confidence = np.full(pixels, np.nan)
    if occupied.any():
        safe0, safe1 = np.maximum(k0, 1), np.maximum(k1, 1)
        in_low = flags
        np.less(np.arange(n)[:, None], k0, out=in_low)
        m0 = csum[k0, column] / safe0
        m1 = (total - csum[k0, column]) / safe1
        squared = offset  # (s - its state's mean)², two-pass variances as np.var
        squared[...] = m1
        np.copyto(squared, np.broadcast_to(m0, squared.shape), where=in_low)
        np.subtract(s, squared, out=squared)
        np.square(squared, out=squared)
        part = s  # the sorted values are spent (csum holds their sums)
        part.fill(0.0)
        np.copyto(part, squared, where=in_low)
        v0 = np.maximum(part.sum(axis=0) / safe0, floor)
        np.logical_not(in_low, out=in_low)
        part.fill(0.0)
        np.copyto(part, squared, where=in_low)
        v1 = np.maximum(part.sum(axis=0) / safe1, floor)
        with np.errstate(divide="ignore", invalid="ignore"):
            ll2 = (
                -0.5 * k0 * (np.log(2.0 * np.pi * v0) + 1.0)
                + k0 * np.log(k0 / n)
                - 0.5 * k1 * (np.log(2.0 * np.pi * v1) + 1.0)
                + k1 * np.log(k1 / n)
            )
        bic1 = 2.0 * np.log(n) - 2.0 * ll1
        bic2 = 5.0 * np.log(n) - 2.0 * ll2
        pooled = np.sqrt((v0 * k0 + v1 * k1) / n)
        amp = np.abs(c1 - c0)
        sep = amp / np.maximum(pooled, _TINY)
        conf = bic1 - bic2
        good = occupied
        verdict[good] = np.where(
            ~(conf[good] > bic_min[good]),
            MIX_SINGLE_STATE,
            np.where(~(sep[good] >= min_separation_sigma), MIX_LOW_SEPARATION, MIX_RTS),
        )
        amplitude[good], separation[good], confidence[good] = (
            amp[good],
            sep[good],
            conf[good],
        )
        doubtful |= good & (
            (np.abs(conf - bic_min) <= _MARGIN * np.maximum(1.0, np.abs(bic_min)))
            | (
                np.abs(sep - min_separation_sigma)
                <= _MARGIN * max(1.0, min_separation_sigma)
            )
        )
        # The optional limits, on the few pixels that passed (scalar, as the fit).
        if min_dwell > 1 or purity is not None:
            for c in np.flatnonzero((verdict == MIX_RTS) & ~doubtful):
                verdict[c] = _dwell_and_purity(
                    x[:, c],
                    labels[:, c].astype(np.int8),
                    float(pooled[c]),
                    min_dwell,
                    purity,
                )
    out.verdict[columns] = verdict
    out.amplitude[columns] = amplitude
    out.separation[columns] = separation
    out.confidence[columns] = confidence
    # Not fitted (no calibrated threshold): NaN and none, as mixture_fit.
    out.minority[columns] = np.where(calibrated, minority, np.nan)
    out.transitions[columns] = np.where(calibrated, transitions, 0)
    return np.flatnonzero(doubtful)
