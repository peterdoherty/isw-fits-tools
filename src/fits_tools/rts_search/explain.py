#  Copyright (C) 2026
#  Smithsonian Astrophysical Observatory, Cambridge, MA, USA
#  For conditions of distribution and use, see copyright notice in "copyright"

"""Why one pixel is, or is not, RTS under some ``RtsSearchParams`` (cube plan P6d2).

``explain`` runs the search's decision on one series, as ``search`` does
for each pixel, and keeps what the models measured: the mixture's fit and
threshold, the split metric, the single-frame metric. Its kind, reason,
score, amplitude, events, confidence, and occupancy equal the search's
for that pixel. The search's screen compares a pixel's RMS with the
median over the frame, which one series cannot know: the caller passes
whether the screen *examined* the pixel (True when there is no screen or
it is not known; the excursion part of ``variance_or_excursion`` is
measured here). With the classes (P6e) the frame's typical clipped σ is
another such number: the caller passes the map's (``typical_sigma``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from .calibration import mixture_threshold
from .defects import (
    DEFECT_NAMES,
    DEFECT_NONE,
    DEFECT_RTS,
    POLARITY_NAMES,
    POLARITY_NONE,
    assign_classes,
    drop_farthest,
    pixel_measures,
)
from .mixture import (
    MIX_IMPURE,
    MIX_LOW_OCCUPANCY,
    MIX_LOW_SEPARATION,
    MIX_RTS,
    MIX_SHORT_DWELL,
    MIX_SINGLE_STATE,
    MIX_TOO_FEW,
    MixtureFit,
    count_hits,
    hit_mask,
    mixture_fit,
    noise_ratio,
)
from .params import RtsSearchParams
from .single_frame import RTS_SPIKE_MIN_FRAMES, RtsSpikes, rts_spikes, series_baseline
from .split import FrameRange, RtsMetrics, rts_metrics

# The search's kind and reason codes (search.py imports them from here too).
KIND_NONE = 0
KIND_PM = 1
KIND_ONE_SIDED = 2
KIND_TWO_LEVEL = 3
KIND_NAMES = ("none", "±A", "one-sided", "two-level")

REASON_NOT_EXAMINED = 0  # the screen passed it by
REASON_NONE = 1  # examined; no model found RTS (no detail)
REASON_TOO_FEW = 2
REASON_LOW_OCCUPANCY = 3
REASON_SINGLE_STATE = 4
REASON_LOW_SEPARATION = 5
REASON_SHORT_DWELL = 6
REASON_IMPURE = 7
REASON_STEP = 8
REASON_TWO_LEVEL = 9
REASON_PM = 10
REASON_ONE_SIDED = 11
REASON_NAMES = (
    "not examined",
    "none",
    "too few frames",
    "low occupancy",
    "single state",
    "low separation",
    "short dwell",
    "impure",
    "step",
    "two-level",
    "±A",
    "one-sided",
)
# The reason for each of the mixture's verdicts other than RTS.
MIX_REASONS = {
    MIX_TOO_FEW: REASON_TOO_FEW,
    MIX_LOW_OCCUPANCY: REASON_LOW_OCCUPANCY,
    MIX_SINGLE_STATE: REASON_SINGLE_STATE,
    MIX_LOW_SEPARATION: REASON_LOW_SEPARATION,
    MIX_SHORT_DWELL: REASON_SHORT_DWELL,
    MIX_IMPURE: REASON_IMPURE,
}


@dataclass(frozen=True, eq=False)
class RtsExplanation:
    """One pixel's verdict and the measurements behind it (``explain``).

    The first fields are the search's for the pixel (``RtsSearchResult``).
    ``mixture`` is the two-state fit and ``bic_threshold`` the BIC
    improvement it had to exceed (with the mixture); ``hits`` the frames it
    left out as hits to find the two levels (positions in the series; empty
    when the first fit stands), whose ``mixture.labels`` repeat the state
    beside them; ``metrics`` the split
    metric (with split); ``spikes`` the single-frame metric (when on).
    Models not in the parameters are None. ``screened`` is True when the
    excursion screen of ``variance_or_excursion`` passed the series.
    With the classes: ``defect`` and ``polarity`` (``defects.py``), the
    clipped ``sigma``, standard deviation ``std``, excursions ``up`` and
    ``down``, ``levels`` (distinct levels), ``refit`` (the verdict without
    the outlier frames, for a two-level pixel) and the ``typical_sigma``
    it was compared with.
    """

    params: RtsSearchParams
    frames: int
    kind: int
    reason: int
    score: float
    amplitude: float
    events: int
    confidence: float
    occupancy: float
    examined: bool
    mixture: MixtureFit | None = None
    bic_threshold: float = math.nan
    noise_ratio: float = math.nan
    hits: tuple[int, ...] = ()
    metrics: RtsMetrics | None = None
    spikes: RtsSpikes | None = None
    screened: bool = False
    defect: int = DEFECT_NONE
    polarity: int = POLARITY_NONE
    sigma: float = math.nan
    std: float = math.nan
    up: int = 0
    down: int = 0
    levels: bool = False
    refit: RtsExplanation | None = None
    typical_sigma: float = math.nan

    @property
    def defect_name(self) -> str:
        return DEFECT_NAMES[self.defect]

    @property
    def polarity_name(self) -> str:
        return POLARITY_NAMES[self.polarity]

    @property
    def kind_name(self) -> str:
        return KIND_NAMES[self.kind]

    @property
    def reason_name(self) -> str:
        return REASON_NAMES[self.reason]

    @property
    def is_rts(self) -> bool:
        return self.kind != KIND_NONE

    @property
    def two_level_threshold(self) -> float:
        """What the two-level model compared: the mixture's BIC threshold or the split's S_min."""
        if self.params.two_level == "mixture":
            return self.bic_threshold
        if self.params.two_level == "split" and self.metrics is not None:
            return self.metrics.threshold
        return math.nan


def explain(
    series: np.ndarray,
    params: RtsSearchParams,
    *,
    quantum: float | None = None,
    examined: bool = True,
    typical_sigma: float | None = None,
) -> RtsExplanation:
    """The search's verdict for one pixel's *series* (its frames over the
    range, level already subtracted as *params* say) and why.

    *quantum* is the frames' quantization step when known (1 for
    whole-number frames, as the search sets it); *examined* whether the
    variance screen passed the pixel (see the module notes); *typical_sigma*
    the map's typical clipped σ for the classes (None: no pixel is Noisy,
    and excursions are measured in the pixel's own clipped σ).
    """
    x = np.asarray(series, dtype=np.float64).ravel()
    if params.float32_samples:
        x = x.astype(np.float32).astype(np.float64)
    n = x.size
    finite_mask = np.isfinite(x)
    finite = bool(finite_mask.all())
    values = x if finite else x[finite_mask]
    ordered = np.sort(values)  # one sort serves every model
    screened = False
    if params.screen == "variance_or_excursion":
        screened = _excursion_passes(values, params)
    examined = bool(examined) or params.screen == "none" or screened

    kind, reason = KIND_NONE, REASON_NONE
    score = amplitude = 0.0
    events = 0
    confidence = occupancy = math.nan
    settings = params.rts_settings
    full = FrameRange.full(n)

    # The ±A metric and the classes use the same clipped baseline.
    baseline_sigma: tuple[float, float] | None = None
    if values.size and (
        params.classes or (params.single_frame and values.size >= RTS_SPIKE_MIN_FRAMES)
    ):
        baseline_sigma = series_baseline(ordered, settings.spike_k)
    spikes: RtsSpikes | None = None
    if params.single_frame:
        spikes = rts_spikes(
            x,
            analysis_range=full,
            settings=settings,
            min_events=params.min_group,
            baseline_sigma=baseline_sigma,
        )
        if examined and (
            spikes.kind == "rts" or (spikes.kind == "one-sided" and params.one_sided)
        ):
            kind = KIND_PM if spikes.kind == "rts" else KIND_ONE_SIDED
            reason = REASON_PM if spikes.kind == "rts" else REASON_ONE_SIDED
            score, amplitude = spikes.score, spikes.amplitude
            events = int(np.count_nonzero(spikes.grouped))

    metrics: RtsMetrics | None = None
    mixture: MixtureFit | None = None
    bic_threshold = ratio = math.nan
    hits: tuple[int, ...] = ()
    if params.two_level == "split":
        metrics = rts_metrics(
            x,
            analysis_range=full,
            settings=settings,
            min_state_frames=params.min_state_frames,
            min_dwell=params.min_dwell,
        )
        # (The search skips finite series too short for both states; the metric
        # never classifies them either.)
        if examined:
            if metrics.kind == "rts":
                kind, reason = KIND_TWO_LEVEL, REASON_TWO_LEVEL
                score, amplitude = metrics.score, metrics.amplitude
                events = metrics.transitions
            elif metrics.kind == "step" and kind == KIND_NONE:
                reason = REASON_STEP
    elif params.two_level == "mixture":
        mixture, bic_threshold, ratio = _fit_mixture(values, ordered, params, quantum)
        count = int(count_hits(ordered[:, None], params.hit_frames)[0])
        if mixture.verdict != MIX_RTS and count:
            hit = hit_mask(values, count)
            again, limit, again_ratio = _fit_mixture(
                values[~hit], np.sort(values[~hit]), params, quantum
            )
            if again.verdict == MIX_RTS:
                mixture = replace(again, labels=_labels_with_hits(again.labels, hit))
                bic_threshold, ratio = limit, again_ratio
                hits = tuple(int(i) for i in np.flatnonzero(finite_mask)[hit])
        if examined:
            confidence, occupancy = mixture.confidence, mixture.minority
            if mixture.verdict == MIX_RTS:
                kind, reason = KIND_TWO_LEVEL, REASON_TWO_LEVEL
                score, amplitude = mixture.separation, mixture.amplitude
                events = mixture.transitions
            elif kind == KIND_NONE:
                reason = MIX_REASONS[int(mixture.verdict)]
    if not examined:
        reason = REASON_NOT_EXAMINED
    classes: dict = {}
    if params.classes:
        typical = math.nan if typical_sigma is None else float(typical_sigma)
        sigma, std, up, down, lean = pixel_measures(
            values, settings.spike_k, typical, baseline_sigma
        )
        rts = (
            spikes is not None
            and spikes.kind == "rts"
            and min(spikes.grouped_positive, spikes.grouped_negative)
            >= params.min_events_each
        )
        refit = (
            refit_levels(without_hits(x, len(hits)), params, quantum)
            if kind == KIND_TWO_LEVEL
            else None
        )
        levels = refit is not None and refit.kind == KIND_TWO_LEVEL
        defect, polarity = assign_classes(
            np.array([DEFECT_RTS if rts else DEFECT_NONE]),
            np.array([kind]),
            np.array([levels]),
            np.array([np.float32(sigma)], dtype=np.float64),
            np.array([up]),
            np.array([down]),
            np.array([lean]),
            noise_factor=params.noise_factor,
            typical=typical,
        )
        classes = {
            "defect": int(defect[0]),
            "polarity": int(polarity[0]),
            "sigma": float(np.float32(sigma)),
            "std": float(np.float32(std)),
            "up": up,
            "down": down,
            "levels": levels,
            "refit": refit,
            "typical_sigma": typical,
        }
    return RtsExplanation(
        params=params,
        frames=n,
        kind=kind,
        reason=reason,
        score=float(score),
        amplitude=float(np.float32(amplitude)),
        events=int(events),
        confidence=float(np.float32(confidence)),
        occupancy=float(np.float32(occupancy)),
        examined=examined,
        mixture=mixture,
        bic_threshold=bic_threshold,
        noise_ratio=ratio,
        hits=hits,
        metrics=metrics,
        spikes=spikes,
        screened=screened,
        **classes,
    )


def _fit_mixture(
    values: np.ndarray,
    ordered: np.ndarray,
    params: RtsSearchParams,
    quantum: float | None,
) -> tuple[MixtureFit, float, float]:
    """The mixture's fit of finite *values* (*ordered*: sorted), the BIC
    improvement it had to exceed, and the noise ratio that gave it."""
    ratio = noise_ratio(values, quantum, ordered)
    if params.thresholds == "fixed":
        limit = float(params.bic_min)
    else:
        limit = float(
            mixture_threshold(values.size, params.false_alarm_rate, np.array([ratio]))[
                0
            ]
        )
    fit = mixture_fit(
        values,
        bic_min=limit,
        min_separation_sigma=params.min_separation_sigma,
        min_state_frames=params.min_state_frames,
        min_state_fraction=params.min_state_fraction,
        min_dwell=params.min_dwell,
        purity=params.purity_max_sigma,
        quantization_floor=params.quantization_floor,
        quantum=quantum,
        ordered=ordered,
    )
    return fit, limit, ratio


def _labels_with_hits(labels: np.ndarray, hit: np.ndarray) -> np.ndarray:
    """*labels* with a label for each *hit* frame: the state of the last frame
    kept before it (the first kept, at the start), so it adds no transition."""
    before = np.cumsum(~hit) - 1
    return np.asarray(labels[np.maximum(before, 0)])


def without_hits(series: np.ndarray, hits: int) -> np.ndarray:
    """*series* without its *hits* hit frames (its finite frames farthest from
    the median)."""
    if not hits:
        return series
    finite = series[np.isfinite(series)]
    return np.asarray(finite[~hit_mask(finite, hits)])


def refit_levels(
    series: np.ndarray, params: RtsSearchParams, quantum: float | None = None
) -> RtsExplanation | None:
    """The two-level model's verdict on *series* without its ``outlier_frames``
    frames farthest from the median (None when too few frames remain): a
    pixel has distinct levels when it is still two-level. The caller leaves
    out the frames the verdict took for hits first (``without_hits``), and
    no more are looked for: a refit that needs one is not distinct."""
    reduced = drop_farthest(series, params.outlier_frames)
    if reduced is None:
        return None
    return explain(
        reduced,
        replace(params, classes=False, single_frame=False, hit_frames=0),
        quantum=quantum,
    )


def _excursion_passes(values: np.ndarray, params: RtsSearchParams) -> bool:
    """The excursion screen: ``min_group`` finite samples beyond
    ``screen_excursion_k`` σ of the baseline."""
    if values.size == 0:
        return False
    k = params.screen_excursion_k
    baseline, sigma = series_baseline(np.sort(values), k)
    beyond = np.abs(values - baseline) > k * sigma
    return int(np.count_nonzero(beyond)) >= params.min_group
