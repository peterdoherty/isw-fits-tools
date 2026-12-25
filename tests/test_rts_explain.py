#  Copyright (C) 2026
#  Smithsonian Astrophysical Observatory, Cambridge, MA, USA
#  For conditions of distribution and use, see copyright notice in "copyright"

"""P6d2: ``rts_search.explain`` gives each pixel the search's verdict."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
from test_rts_search import FAST, PM, SLOW, STEP, stack

from fits_tools.rts_search.explain import (
    KIND_NONE,
    KIND_ONE_SIDED,
    KIND_PM,
    KIND_TWO_LEVEL,
    MIX_REASONS,
    REASON_NAMES,
    REASON_NOT_EXAMINED,
    REASON_ONE_SIDED,
    REASON_SINGLE_STATE,
    REASON_STEP,
    RtsExplanation,
    explain,
)
from fits_tools.rts_search.mixture import MIX_RTS
from fits_tools.rts_search.params import COMBINED, INSPECT_P6B3, NOISE, PIPELINE_1_0
from fits_tools.rts_search.search import search

FIELDS = (
    "kind",
    "reason",
    "score",
    "amplitude",
    "events",
    "confidence",
    "occupancy",
    "examined",
)
# With the classes (P6e).
CLASS_FIELDS = ("defect", "polarity", "up", "down", "levels", "sigma", "std")
# Floating fields: float64 score, float32 amplitude, confidence, sigma and std.
RELATIVE = {
    "score": 1e-12,
    "amplitude": 1e-6,
    "confidence": 1e-6,
    "sigma": 1e-6,
    "std": 1e-6,
}


def corrected(data: np.ndarray, offsets: np.ndarray | None) -> np.ndarray:
    """The samples the search measures: float64, less each frame's offset."""
    flat = data.astype(np.float64)
    if offsets is not None:
        flat -= offsets[:, None, None]
    return flat


def assert_explained(data, params, *, offsets=None, variance=None):
    """explain equals the search at every pixel. *variance*: the variance
    screen's verdicts (from a run with screen="variance")."""
    if params.level == "frame_median" and offsets is None:
        offsets = np.array(
            [
                np.median(f[np.isfinite(f)]) if np.isfinite(f).any() else 0.0
                for f in data.astype(np.float64)
            ]
        )
    result = search(data, params, offsets=offsets)
    quantum = 1.0 if np.issubdtype(data.dtype, np.integer) else None
    flat = corrected(
        data, None if offsets is None else np.where(np.isfinite(offsets), offsets, 0.0)
    )
    if variance is None and params.screen != "none":
        variance = search(
            data, replace(params, screen="variance"), offsets=offsets
        ).examined
    for y in range(data.shape[1]):
        for x in range(data.shape[2]):
            examined = True if variance is None else bool(variance[y, x])
            got = explain(
                flat[:, y, x],
                params,
                quantum=quantum,
                examined=examined,
                typical_sigma=result.typical_sigma if params.classes else None,
            )
            for field in FIELDS + (CLASS_FIELDS if params.classes else ()):
                want = getattr(result, field)[y, x]
                value = getattr(got, field)
                if isinstance(value, float) and math.isnan(value):
                    assert np.isnan(want), (field, x, y)
                elif field in RELATIVE:
                    # The search's vectorized fit may differ from the scalar one in the
                    # last bits; verdicts near a threshold are the scalar fit's.
                    assert value == pytest.approx(
                        float(want), rel=RELATIVE[field], abs=1e-12
                    ), (field, x, y)
                else:
                    assert value == want, (field, x, y, value, want)
    return result


PARAMS = {
    "combined": COMBINED,
    "inspect": INSPECT_P6B3,
    "pipeline": replace(PIPELINE_1_0, level="frame_median"),
    "fixed bic": replace(COMBINED, thresholds="fixed", bic_min=12.0),
    "dwell and purity": replace(COMBINED, min_dwell=2, purity_max_sigma=1.5),
    "fraction": replace(COMBINED, min_state_fraction=0.2),
    "no single frame": replace(COMBINED, single_frame=False),
    "no one-sided": replace(COMBINED, one_sided=False, min_group=2),
    "no two-level": replace(COMBINED, two_level="off"),
    "split fixed": replace(
        INSPECT_P6B3, thresholds="fixed", s_min=4.0, excursion_k=4.0
    ),
    "variance": replace(COMBINED, screen="variance", variance_factor=1.2),
    "excursion": replace(
        COMBINED,
        screen="variance_or_excursion",
        variance_factor=1.2,
        screen_excursion_k=4.0,
    ),
    "float32": replace(COMBINED, float32_samples=True, quantization_floor=True),
    "noise": NOISE,
    "noise split": replace(INSPECT_P6B3, classes=True),
    "noise loose": replace(
        NOISE, outlier_frames=0, min_events_each=1, noise_factor=1.2
    ),
    "noise strict": replace(
        NOISE, outlier_frames=5, min_events_each=4, excursion_k=4.0
    ),
}


@pytest.mark.parametrize("name", list(PARAMS))
def test_explain_equals_the_search_on_whole_number_frames(name):
    assert_explained(stack(), PARAMS[name])


@pytest.mark.parametrize(
    "name", ["combined", "inspect", "fixed bic", "float32", "noise"]
)
def test_explain_equals_the_search_on_continuous_frames(name):
    data = stack(dtype=np.float64) + np.random.default_rng(3).normal(
        0, 0.3, stack().shape
    )
    assert_explained(data, PARAMS[name])


@pytest.mark.parametrize(
    "name", ["combined", "inspect", "excursion", "noise", "noise split"]
)
def test_explain_equals_the_search_with_non_finite_samples(name):
    data = stack().astype(np.float64)
    data[[3, 50], FAST[1], FAST[0]] = np.nan
    data[7, PM[1], PM[0]] = np.inf
    data[:, 0, 0] = np.nan  # nothing finite
    data[:-3, 1, 1] = np.nan  # too few finite frames
    assert_explained(data, PARAMS[name])


@pytest.mark.parametrize("frames", [3, 5, 6, 12, 20, 25])
@pytest.mark.parametrize("name", ["combined", "inspect", "noise"])
def test_explain_equals_the_search_with_few_frames(name, frames):
    assert_explained(stack()[:frames], PARAMS[name])


def test_explain_equals_the_search_with_frame_offsets():
    data = stack()
    offsets = np.linspace(-3.0, 4.0, data.shape[0])
    offsets[5] = np.nan
    assert_explained(data, COMBINED, offsets=offsets)
    assert_explained(data, INSPECT_P6B3, offsets=offsets)
    assert_explained(data, NOISE, offsets=offsets)


def test_the_explanation_keeps_the_models_measurements():
    data = stack().astype(np.float64)
    got = explain(data[:, FAST[1], FAST[0]], COMBINED, quantum=1.0)
    assert isinstance(got, RtsExplanation) and got.kind == KIND_TWO_LEVEL and got.is_rts
    assert got.kind_name == "two-level" and got.reason_name == "two-level"
    fit = got.mixture
    assert fit is not None and fit.verdict == MIX_RTS
    assert got.confidence == pytest.approx(fit.confidence, rel=1e-6)
    assert got.confidence > got.bic_threshold == got.two_level_threshold
    assert got.score == fit.separation and got.events == fit.transitions
    assert (
        got.metrics is None and got.spikes is not None and got.frames == data.shape[0]
    )
    assert got.noise_ratio > 0
    split = explain(data[:, SLOW[1], SLOW[0]], INSPECT_P6B3, quantum=1.0)
    assert split.mixture is None and split.metrics is not None
    assert (
        split.two_level_threshold == split.metrics.threshold
        and split.kind == KIND_TWO_LEVEL
    )
    pm = explain(data[:, PM[1], PM[0]], COMBINED, quantum=1.0)
    assert pm.kind == KIND_PM and pm.events == np.count_nonzero(pm.spikes.grouped) >= 4
    step = explain(data[:, STEP[1], STEP[0]], INSPECT_P6B3, quantum=1.0)
    assert step.kind == KIND_NONE and step.reason == REASON_STEP
    quiet = explain(data[:, 0, 0], COMBINED, quantum=1.0)
    assert quiet.kind == KIND_NONE and quiet.reason == REASON_SINGLE_STATE
    assert math.isnan(
        explain(data[:, 0, 0], replace(COMBINED, two_level="off")).two_level_threshold
    )
    assert {MIX_REASONS[v] for v in MIX_REASONS} <= set(range(len(REASON_NAMES)))


def test_a_pixel_the_screen_passed_by_is_not_examined_but_still_measured():
    data = stack().astype(np.float64)
    params = replace(COMBINED, screen="variance")
    got = explain(data[:, FAST[1], FAST[0]], params, quantum=1.0, examined=False)
    assert (
        got.kind == KIND_NONE and got.reason == REASON_NOT_EXAMINED and not got.examined
    )
    assert math.isnan(got.confidence) and got.mixture is not None and got.mixture.is_rts
    # No screen: always examined.
    assert explain(data[:, 0, 0], COMBINED, examined=False).examined
    # The excursion screen examines single-frame pixels whatever the variance said.
    excursion = replace(params, screen="variance_or_excursion")
    pm = explain(data[:, PM[1], PM[0]], excursion, quantum=1.0, examined=False)
    assert pm.screened and pm.examined and pm.kind == KIND_PM
    assert not explain(data[:, 0, 0], excursion, quantum=1.0, examined=False).screened
    assert not explain(np.full(10, np.nan), excursion, examined=False).examined


def test_explain_equals_the_search_when_states_need_many_frames():
    params = replace(INSPECT_P6B3, min_state_frames=15)
    assert_explained(stack()[:25], params)


def test_a_step_does_not_hide_a_single_frame_verdict():
    rng = np.random.default_rng(8)
    data = np.round(1000 + rng.normal(0, 2, (100, 3, 3))).astype(np.uint16)
    data[92:, 1, 1] += 40  # a late step: also a one-sided group of 8
    result = assert_explained(data, INSPECT_P6B3)
    assert (
        result.kind[1, 1] == KIND_ONE_SIDED and result.reason[1, 1] == REASON_ONE_SIDED
    )
    got = explain(
        np.round(rng.normal(0, 2, 100)) + 40 * (np.arange(100) >= 92),
        INSPECT_P6B3,
        quantum=1.0,
    )
    assert got.metrics.kind == "step" and got.reason == REASON_ONE_SIDED


def test_a_fixed_bic_threshold_is_the_parameter():
    got = explain(
        stack()[:, FAST[1], FAST[0]].astype(float), PARAMS["fixed bic"], quantum=1.0
    )
    assert got.bic_threshold == got.two_level_threshold == 12.0


def test_a_pixel_not_examined_is_not_single_frame_rts_either():
    data = stack().astype(np.float64)
    got = explain(
        data[:, PM[1], PM[0]],
        replace(COMBINED, screen="variance"),
        quantum=1.0,
        examined=False,
    )
    assert got.spikes.kind == "rts" and got.kind == KIND_NONE


def test_the_excursion_screen_needs_exactly_the_group():
    rng = np.random.default_rng(3)
    x = rng.normal(0, 1, 100)
    x[[10, 40]] += 30
    params = replace(COMBINED, screen="variance_or_excursion", min_group=3)
    assert not explain(x, params, examined=False).screened
    x[70] += 30
    assert explain(x, params, examined=False).screened


def test_the_calibrated_threshold_uses_the_finite_samples():
    from fits_tools.rts_search.calibration import mixture_threshold
    from fits_tools.rts_search.mixture import noise_ratio

    x = stack()[:, FAST[1], FAST[0]].astype(np.float64)
    x[[3, 50]] = np.nan
    got = explain(x, COMBINED, quantum=1.0)
    finite = x[np.isfinite(x)]
    want = mixture_threshold(
        finite.size, COMBINED.false_alarm_rate, np.array([noise_ratio(finite, 1.0)])
    )[0]
    assert got.bic_threshold == want and math.isfinite(got.noise_ratio)
