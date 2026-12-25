#  Copyright (C) 2026
#  Smithsonian Astrophysical Observatory, Cambridge, MA, USA
#  For conditions of distribution and use, see copyright notice in "copyright"

"""Inspect's two-level RTS metric (cube plan P6a-P6b3), moved here unchanged in P6d1.

A two-level split of each series minimizing the within-group sum of
squares, a noise-calibrated score threshold, Schmitt-trigger states, a
minimum dwell, and a purity limit. No Qt, and nothing else from isw-inspect.
"""

from __future__ import annotations

import builtins
import math
import statistics
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .workspace import Workspace, smallest_gap
from .workspace import array as work_array


class FrameWindow(Protocol):
    """A range of frames: ``start`` (0-based) and ``slice`` over a whole series.

    Inspect's ``AnalysisRange`` is one; ``FrameRange`` is the module's own.
    """

    @property
    def start(self) -> int: ...

    @property
    def slice(self) -> builtins.slice: ...


@dataclass(frozen=True)
class FrameRange:
    """Inclusive, 0-based frames ``start`` to ``end``: a ``FrameWindow``."""

    start: int
    end: int

    @classmethod
    def full(cls, frame_count: int) -> FrameRange:
        return cls(0, frame_count - 1)

    @property
    def slice(self) -> builtins.slice:
        return builtins.slice(self.start, self.end + 1)

    @property
    def frame_count(self) -> int:
        return self.end - self.start + 1


# ---------------------------------------------------------------------------
# Random telegraph signal (RTS)
# ---------------------------------------------------------------------------

# Bump when the RTS definition changes, so cached maps and loaded buffers
# say which definition produced them.
RTS_METRIC_VERSION = 2
# A series needs this many finite frames for an RTS measurement.
RTS_MIN_FRAMES = 20
# Each of the two levels needs at least this many samples.
RTS_MIN_STATE_FRAMES = 3
# Each state needs a dwell of at least this many consecutive frames.
RTS_MIN_DWELL = 2
# Schmitt-trigger thresholds, as fractions of the amplitude above the low level.
RTS_TRIGGER = (0.25, 0.75)
# The noise is a trimmed RMS of each sample's deviation from its own level:
# the largest RTS_TRIM fraction of squared deviations (hits, mostly) is left
# out. Unlike the median absolute deviation it averages many values, so it
# behaves the same on whole-number (quantized) data as on continuous data.
RTS_TRIM = 0.1
_TRIM_Q = statistics.NormalDist().inv_cdf(1.0 - RTS_TRIM / 2.0)
# Scale for a Gaussian: 1 / sqrt(E[Z^2 | |Z| < q]).
_TRIM_SIGMA = 1.0 / math.sqrt(
    1.0 - 2.0 * _TRIM_Q * statistics.NormalDist().pdf(_TRIM_Q) / (1.0 - RTS_TRIM)
)
# The lowest default score threshold. Version 1 used 6, above what the
# calibration asks for; version 2 follows it down to 4.5 (plan P6a3).
RTS_S_MIN_FLOOR = 4.5
# A trap gives one size: its events, or each of its levels, spread only by
# the noise. Their robust spread (1.4826 x the median absolute deviation)
# must be within this many sigma, or the pixel is spiky with random sizes.
# On discrete data the median absolute deviation moves in whole steps, and a
# pure level spread over three adjacent values has a median absolute
# deviation of one step q (the smallest gap between distinct values): the
# limit is max(RTS_PURITY * sigma, 1.4826 * q), which matters only when the
# noise is near the step.
RTS_PURITY = 1.5
_MAD_SIGMA = 1.0 / statistics.NormalDist().inv_cdf(0.75)
# (frames, threshold): the default threshold for series with at least that
# many finite frames. Each is the largest score of 4 M pure Gaussian noise
# pixels with that many frames, rounded up to 0.5, never below
# RTS_S_MIN_FLOOR, and never below the row for more frames
# (tools/rts_calibration.py, seed 2026, 2026-12-17).
RTS_S_MIN_TABLE: tuple[tuple[int, float], ...] = (
    (20, 12.5),
    (25, 10.0),
    (30, 7.5),
    (40, 7.0),
    (50, 7.0),
    (60, 5.5),
    (80, 4.5),
)
RTS_KINDS = ("rts", "step", "none")
# The fractions of pure Gaussian noise pixels at which RTS_NOISE_QUANTILES
# gives the two-level score; each row's last score is the largest of
# RTS_NOISE_PIXELS pixels.
RTS_NOISE_RATES = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6)
RTS_NOISE_PIXELS = 4_000_000
# (frames, scores): two-level scores of pure Gaussian noise with that many
# frames, exceeded by each rate of RTS_NOISE_RATES, then the largest
# (tools/rts_calibration.py, seed 2026, 2026-12-17).
RTS_NOISE_QUANTILES: tuple[tuple[int, tuple[float, ...]], ...] = (
    (20, (4.74, 5.75, 6.89, 8.17, 9.84, 12.27)),
    (25, (4.54, 5.40, 6.32, 7.41, 8.57, 9.82)),
    (30, (4.09, 4.75, 5.43, 6.04, 6.47, 7.29)),
    (40, (3.75, 4.25, 4.76, 5.37, 5.79, 6.15)),
    (50, (3.55, 3.95, 4.34, 4.81, 5.37, 6.90)),
    (60, (3.42, 3.75, 4.08, 4.42, 4.90, 5.29)),
    (80, (3.25, 3.51, 3.76, 4.01, 4.30, 4.45)),
    (100, (3.14, 3.37, 3.57, 3.74, 3.96, 4.17)),
    (150, (2.99, 3.16, 3.31, 3.47, 3.60, 3.68)),
    (200, (2.91, 3.05, 3.18, 3.31, 3.40, 3.46)),
)


def rts_threshold(frames: int) -> float:
    """The default RTS score threshold for a series with *frames* finite frames.

    NaN when *frames* is below ``RTS_MIN_FRAMES``. Between the table's rows the
    row for fewer frames applies, which is the stricter one.
    """
    if frames < RTS_MIN_FRAMES:
        return math.nan
    threshold = RTS_S_MIN_FLOOR
    for rows, value in RTS_S_MIN_TABLE:
        if frames >= rows:
            threshold = max(value, RTS_S_MIN_FLOOR)
    return threshold


# Bounds of the RTS settings (plan P6b3): a fixed S_min, the excursion
# limit K, and the purity limit, the last two in sigma.
RTS_S_MIN_BOUNDS = (3.5, 50.0)
RTS_SPIKE_K_BOUNDS = (3.5, 20.0)
RTS_PURITY_BOUNDS = (0.5, 10.0)


@dataclass(frozen=True)
class RtsSettings:
    """The tunable RTS thresholds (plan P6b3); the defaults are the metrics' own.

    ``s_min`` is the two-level score threshold, ``None`` for the default
    that depends on the number of frames (``rts_threshold``); ``spike_k``
    the single-frame excursion limit and ``purity`` the purity limit of
    both metrics, in sigma. The other constants define the metrics and are
    not settings.
    """

    s_min: float | None = None
    spike_k: float = 5.0  # RTS_SPIKE_K, defined with the single-frame metric
    purity: float | None = RTS_PURITY  # None: no purity limit (P6d1)

    def __post_init__(self) -> None:
        for name, value, (low, high) in (
            ("s_min", self.s_min, RTS_S_MIN_BOUNDS),
            ("spike_k", self.spike_k, RTS_SPIKE_K_BOUNDS),
            ("purity", self.purity, RTS_PURITY_BOUNDS),
        ):
            if value is not None and not low <= value <= high:
                raise ValueError(f"{name} must be within {low:g}-{high:g}, not {value}")

    def threshold(self, frames: int) -> float:
        """The two-level score threshold for *frames* finite frames (NaN below the minimum)."""
        if frames < RTS_MIN_FRAMES:
            return math.nan
        return rts_threshold(frames) if self.s_min is None else float(self.s_min)

    @property
    def is_default(self) -> bool:
        return self == DEFAULT_RTS_SETTINGS

    def describe(self) -> str:
        """The settings that differ from the defaults, such as "S_min 4, K 4σ" ("" if none)."""
        parts = []
        if self.s_min is not None:
            parts.append(f"S_min {self.s_min:g}")
        if self.spike_k != DEFAULT_RTS_SETTINGS.spike_k:
            parts.append(f"K {self.spike_k:g}σ")
        if self.purity is None:
            parts.append("purity off")
        elif self.purity != DEFAULT_RTS_SETTINGS.purity:
            parts.append(f"purity {self.purity:g}σ")
        return ", ".join(parts)


DEFAULT_RTS_SETTINGS = RtsSettings()


def rts_noise_rate(score: float, frames: int) -> tuple[str, float]:
    """How often pure Gaussian noise scores at least *score* with *frames* frames.

    Returns (relation, rate): "≈" with the rate interpolated in log rate
    between the rows of ``RTS_NOISE_QUANTILES`` (the row for the most frames
    not above *frames*, the stricter one), ">" with the table's highest
    rate when *score* is below its first quantile, "<" with 1 in
    ``RTS_NOISE_PIXELS`` above the largest score, and ("", NaN) for fewer
    frames than the table covers.
    """
    row = None
    for rows, quantiles in RTS_NOISE_QUANTILES:
        if frames >= rows:
            row = quantiles
    if row is None or not math.isfinite(score):
        return "", math.nan
    rates = (*RTS_NOISE_RATES, 1.0 / RTS_NOISE_PIXELS)
    if score < row[0]:
        return ">", rates[0]
    if score > row[-1]:
        return "<", rates[-1]
    for (s0, r0), (s1, r1) in zip(
        zip(row, rates, strict=False),
        zip(row[1:], rates[1:], strict=False),
        strict=False,
    ):
        if s0 <= score <= s1:
            if s1 == s0:
                return "≈", r1
            t = (score - s0) / (s1 - s0)
            return "≈", 10.0 ** (math.log10(r0) + t * (math.log10(r1) - math.log10(r0)))
    raise AssertionError("RTS_NOISE_QUANTILES rows must increase")  # pragma: no cover


def spike_noise_excursions(k: float, frames: int) -> float:
    """Expected excursions beyond *k* sigma per pure Gaussian noise pixel in *frames* frames."""
    return frames * 2.0 * statistics.NormalDist().cdf(-k)


@dataclass(frozen=True)
class RtsLevels:
    """The two-level split of each column of a ``(frames, pixels)`` array.

    ``low``/``high`` are the medians of the two groups, ``split`` lies between
    them, ``sigma`` is the trimmed RMS spread about the group medians, and
    ``score`` is ``(high - low) / sigma`` (0 when there is one distinct value).
    """

    low: np.ndarray
    high: np.ndarray
    split: np.ndarray
    sigma: np.ndarray
    score: np.ndarray

    @property
    def amplitude(self) -> np.ndarray:
        return np.asarray(self.high - self.low)


def rts_levels(
    samples: np.ndarray, *, min_state_frames: int = RTS_MIN_STATE_FRAMES
) -> RtsLevels:
    """Split each column of *samples* (frames × pixels, all finite) into two levels.

    The split minimizes the within-group sum of squares (Otsu's threshold)
    with at least *min_state_frames* samples in each group. The levels are
    the group medians. Sigma is the trimmed RMS of every sample's deviation
    from its own group's median (the largest ``RTS_TRIM`` of the squared
    deviations left out, scaled for a Gaussian), floored at q/√12 where q
    is the smallest gap between distinct values (the quantization step of
    whole-number data), so a pixel quieter than its quantization does not
    get an infinite score.
    """
    return _rts_levels_sorted(
        np.sort(np.asarray(samples, dtype=np.float64), axis=0), min_state_frames
    )


def _rts_levels_sorted(
    s: np.ndarray, min_state_frames: int, ws: Workspace | None = None
) -> RtsLevels:
    """``rts_levels`` of columns already sorted; *s* is overwritten."""
    n, pixels = s.shape
    if n < 2 * min_state_frames:
        raise ValueError(f"{n} frames cannot hold two groups of {min_state_frames}")
    # Center each column before the sums of squares, for precision.
    center = s[n // 2].copy()
    s -= center
    c1 = work_array(ws, "a", s.shape, like=s)
    np.cumsum(s, axis=0, out=c1)
    squares = work_array(ws, "b", s.shape, like=s)
    np.multiply(s, s, out=squares)
    c2 = work_array(ws, "c", s.shape, like=s)
    np.cumsum(squares, axis=0, out=c2)
    m = min_state_frames
    k = np.arange(m, n - m + 1)[:, None]  # low-group sizes
    rows = k.shape[0]
    lo1, lo2 = c1[m - 1 : n - m], c2[m - 1 : n - m]
    # within = (lo2 - lo1² / k) + (hi2 - hi1² / (n - k)), with hi = total - lo
    within = work_array(ws, "d", (rows, pixels), like=s)
    np.square(lo1, out=within)
    np.divide(within, k, out=within)
    np.subtract(lo2, within, out=within)
    high = work_array(ws, "e", (rows, pixels), like=s)
    np.subtract(c1[-1], lo1, out=high)
    np.square(high, out=high)
    np.divide(high, n - k, out=high)
    hi2 = squares[:rows]  # the squares are spent: reuse their memory
    np.subtract(c2[-1], lo2, out=hi2)
    np.subtract(hi2, high, out=hi2)
    np.add(within, hi2, out=within)
    low_size = k[np.argmin(within, axis=0), 0]
    column = np.arange(pixels)
    low_level = _sorted_median(s, 0, low_size, column)
    high_level = _sorted_median(s, low_size, np.full(pixels, n), column)
    split = 0.5 * (s[low_size - 1, column] + s[low_size, column])
    reference = work_array(ws, "a", s.shape, like=s)
    reference[...] = high_level
    np.copyto(
        reference,
        np.broadcast_to(low_level, s.shape),
        where=np.arange(n)[:, None] < low_size,
    )
    sigma = _trimmed_sigma(s, reference, ws)
    amplitude = high_level - low_level
    with np.errstate(divide="ignore", invalid="ignore"):
        score = np.where(sigma > 0, amplitude / sigma, 0.0)
    return RtsLevels(
        low_level + center, high_level + center, split + center, sigma, score
    )


def _trimmed_sigma(
    s: np.ndarray, reference: np.ndarray, ws: Workspace | None = None
) -> np.ndarray:
    """The RTS noise of each sorted column of *s* about *reference*.

    The trimmed RMS of the deviations (the largest ``RTS_TRIM`` of the squared
    deviations left out, scaled for a Gaussian), floored at q/√12 where q is
    the smallest gap between distinct values.
    """
    n = s.shape[0]
    kept = n - int(math.ceil(RTS_TRIM * n))
    squared = work_array(ws, "c", s.shape, like=s)
    np.subtract(s, reference, out=squared)
    np.square(squared, out=squared)
    squared.partition(kept - 1, axis=0)
    sigma = _TRIM_SIGMA * np.sqrt(squared[:kept].mean(axis=0))
    step = smallest_gap(s, ws)
    return np.asarray(
        np.maximum(sigma, np.where(np.isfinite(step), step, 0.0) / math.sqrt(12.0))
    )


def _sorted_median(s: np.ndarray, start, stop, column: np.ndarray) -> np.ndarray:
    """Median of ``s[start:stop, column]`` per column, for sorted columns."""
    start = np.broadcast_to(start, column.shape)
    size = stop - start
    a = s[start + (size - 1) // 2, column]
    b = s[start + size // 2, column]
    return np.asarray(0.5 * (a + b))


@dataclass(frozen=True, eq=False)
class RtsMetrics:
    """Two-level (random telegraph signal) measurement of one series.

    ``states`` has one entry per frame of the whole series: 1 high, 0 low,
    and -1 for invalid frames and frames outside the analysis range.
    ``kind`` is "rts", "step", or "none"; ``reason`` says why. Levels and
    scores are NaN, and the dwell values 0, when there were too few frames.
    """

    frames: int
    low: float
    high: float
    split: float
    sigma: float
    score: float
    threshold: float
    transitions: int
    high_fraction: float
    longest_low: int
    longest_high: int
    mean_dwell_low: float
    mean_dwell_high: float
    states: np.ndarray
    kind: str
    reason: str
    spread_low: float = math.nan
    spread_high: float = math.nan
    spread_limit: float = math.nan

    @property
    def amplitude(self) -> float:
        return self.high - self.low

    @property
    def measured(self) -> bool:
        """Whether there were enough frames for levels and a score."""
        return math.isfinite(self.score)

    @property
    def triggers(self) -> tuple[float, float]:
        """The Schmitt-trigger thresholds (down, up)."""
        a = self.amplitude
        return self.low + RTS_TRIGGER[0] * a, self.low + RTS_TRIGGER[1] * a


def rts_metrics(
    series: np.ndarray,
    *,
    analysis_range: FrameWindow,
    threshold: float | None = None,
    min_state_frames: int = RTS_MIN_STATE_FRAMES,
    settings: RtsSettings = DEFAULT_RTS_SETTINGS,
    min_dwell: int = RTS_MIN_DWELL,
) -> RtsMetrics:
    """Measure two-level switching in *series* over *analysis_range*.

    See isw-inspect's development plan's P6 for the definition: a two-level split of
    the finite samples (``rts_levels``), a Schmitt trigger at
    ``RTS_TRIGGER`` of the amplitude that assigns each frame a state, and a
    classification. *threshold* defaults to ``settings.threshold(frames)``;
    the purity limit is ``settings.purity`` (None: none); each level needs a
    run of *min_dwell* frames.
    """
    values = np.asarray(series, dtype=np.float64)
    states = np.full(values.size, -1, dtype=np.int8)
    window = values[analysis_range.slice]
    finite = np.isfinite(window)
    x = window[finite]
    n = int(x.size)
    if threshold is None:
        threshold = settings.threshold(n)
    if n < max(RTS_MIN_FRAMES, 2 * min_state_frames):
        nan = math.nan
        return RtsMetrics(
            n,
            nan,
            nan,
            nan,
            nan,
            nan,
            threshold,
            0,
            nan,
            0,
            0,
            nan,
            nan,
            states,
            "none",
            f"too few frames ({n} finite, {RTS_MIN_FRAMES} needed)",
        )
    levels = rts_levels(x[:, None], min_state_frames=min_state_frames)
    low, high, split = (
        float(levels.low[0]),
        float(levels.high[0]),
        float(levels.split[0]),
    )
    sigma, score = float(levels.sigma[0]), float(levels.score[0])
    amplitude = high - low
    down, up = low + RTS_TRIGGER[0] * amplitude, low + RTS_TRIGGER[1] * amplitude
    state = np.empty(n, dtype=np.int8)
    current = bool(x[0] > low + 0.5 * amplitude)
    for i, value in enumerate(x):
        if current and value < down:
            current = False
        elif not current and value > up:
            current = True
        state[i] = current
    states[np.flatnonzero(finite) + analysis_range.start] = state
    transitions = int(np.count_nonzero(state[1:] != state[:-1]))
    runs = _runs(state)
    low_runs = [length for value, length in runs if value == 0]
    high_runs = [length for value, length in runs if value == 1]
    longest_low, longest_high = max(low_runs, default=0), max(high_runs, default=0)
    spread_low, spread_high = (robust_spread(x[state == value]) for value in (0, 1))
    spread = max(spread_low, spread_high)
    limit = (
        math.inf if settings.purity is None else purity_limit(sigma, x, settings.purity)
    )
    impure = spread > limit
    impure_reason = (
        f"a level spreads {spread / sigma:.1f}σ, more than the noise (random sizes)"
        if impure
        else ""
    )
    if score < threshold:
        kind, reason = "none", f"score {score:.1f} below the threshold {threshold:g}"
    elif transitions == 1:  # a score above the threshold always gives at least one
        kind, reason = ("none", impure_reason) if impure else ("step", "one transition")
    elif min(longest_low, longest_high) < min_dwell:
        kind, reason = "none", "a level is visited only in single frames"
    elif impure:
        kind, reason = "none", impure_reason
    else:
        kind, reason = "rts", f"{transitions} transitions"
    return RtsMetrics(
        n,
        low,
        high,
        split,
        sigma,
        score,
        threshold,
        transitions,
        float(np.count_nonzero(state)) / n,
        longest_low,
        longest_high,
        float(np.mean(low_runs)) if low_runs else math.nan,
        float(np.mean(high_runs)) if high_runs else math.nan,
        states,
        kind,
        reason,
        spread_low,
        spread_high,
        limit,
    )


def purity_limit(
    sigma: float, samples: np.ndarray, purity: float = RTS_PURITY
) -> float:
    """The largest robust spread a trap's events may show (*purity* sigma).

    *samples* give the quantization step: a robust spread of one step is
    always allowed. A spread equal to the limit passes, though the step and
    the spread are each rounded (a relative 1e-9 on top).
    """
    distinct = np.unique(np.asarray(samples, dtype=np.float64))
    step = float(np.diff(distinct).min()) if distinct.size > 1 else 0.0
    return max(purity * sigma, _MAD_SIGMA * step) * (1.0 + 1e-9)


def robust_spread(values: np.ndarray) -> float:
    """1.4826 x the median absolute deviation of *values* (NaN when empty)."""
    v = np.asarray(values, dtype=np.float64)
    if v.size == 0:
        return math.nan
    return float(_MAD_SIGMA * np.median(np.abs(v - np.median(v))))


def _runs(state: np.ndarray) -> list[tuple[int, int]]:
    """(value, length) of each run of equal values in *state*."""
    if state.size == 0:
        return []
    edges = np.flatnonzero(state[1:] != state[:-1]) + 1
    starts = np.concatenate([[0], edges])
    lengths = np.diff(np.concatenate([starts, [state.size]]))
    return [(int(state[s]), int(n)) for s, n in zip(starts, lengths, strict=False)]
