#  Copyright (C) 2026
#  Smithsonian Astrophysical Observatory, Cambridge, MA, USA
#  For conditions of distribution and use, see copyright notice in "copyright"

"""``hit_frames``: a cosmic-ray hit does not hide two clear levels."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from test_rts_explain import assert_explained

from fits_tools.rts_search.defects import DEFECT_ERRATIC, DEFECT_SINGLE
from fits_tools.rts_search.explain import (
    KIND_NONE,
    KIND_TWO_LEVEL,
    explain,
    without_hits,
)
from fits_tools.rts_search.mixture import HIT_RATIO, count_hits, hit_mask
from fits_tools.rts_search.params import (
    COMBINED,
    INSPECT_P6B3,
    NOISE,
    PIPELINE_1_0,
    RtsSearchParams,
)
from fits_tools.rts_search.search import search

FRAMES, SIGMA, LEVEL = 100, 2.8, 50.0
OFF = replace(NOISE, hit_frames=0)


def telegraph(hits=(), *, frames=FRAMES, seed=3, level=LEVEL):
    """A whole-number telegraph (runs of 7 frames), with (frame, ADU) *hits*."""
    rng = np.random.default_rng(seed)
    x = 1000 + rng.normal(0, SIGMA, frames) + level * ((np.arange(frames) // 7) % 2)
    for z, size in hits:
        x[z] += size
    return np.round(x)


def cube(columns: dict[int, np.ndarray], *, dtype=np.uint16) -> np.ndarray:
    """A 6 × 8 noise stack with *columns* at those flat positions."""
    rng = np.random.default_rng(8)
    data = np.round(1000 + rng.normal(0, SIGMA, (FRAMES, 48))).astype(dtype)
    for i, column in columns.items():
        data[:, i] = column
    return data.reshape(FRAMES, 6, 8)


def test_the_presets():
    assert COMBINED.hit_frames == NOISE.hit_frames == 2
    assert PIPELINE_1_0.hit_frames == INSPECT_P6B3.hit_frames == 0
    with pytest.raises(ValueError, match="hit_frames"):
        RtsSearchParams(hit_frames=-1)
    with pytest.raises(TypeError, match="hit_frames"):
        RtsSearchParams(hit_frames=True)


def test_parameters_saved_before_it_read_back_as_the_search_they_were():
    old = {k: v for k, v in NOISE.to_dict().items() if k != "hit_frames"}
    assert RtsSearchParams.from_dict({"version": 2, **old}) == OFF
    assert RtsSearchParams.from_dict({"version": 3, **old}) == NOISE
    assert RtsSearchParams.from_dict(old) == NOISE
    assert RtsSearchParams.from_json(OFF.to_json()) == OFF


@pytest.mark.parametrize("hits", [[(40, 637)], [(40, 637), (71, 300)], [(12, -700)]])
def test_a_hit_does_not_hide_a_telegraph(hits):
    data = cube({9: telegraph(hits), 10: telegraph()})
    hidden = search(data, replace(OFF, level="none"))
    assert hidden.kind[1, 1] == KIND_NONE and hidden.kind[1, 2] == KIND_TWO_LEVEL
    found = search(data, replace(NOISE, level="none"))
    assert found.kind[1, 1] == KIND_TWO_LEVEL
    assert found.amplitude[1, 1] == pytest.approx(LEVEL, rel=0.03)
    assert found.levels[1, 1] and found.defect[1, 1] == DEFECT_ERRATIC
    # Every other pixel is as it was.
    same = np.ones((6, 8), dtype=bool)
    same[1, 1] = False
    for name in ("kind", "reason", "score", "amplitude", "events", "defect"):
        np.testing.assert_array_equal(
            getattr(found, name)[same], getattr(hidden, name)[same]
        )


def test_more_hits_than_allowed_still_hide_it():
    data = cube({9: telegraph([(12, 500), (40, 600), (71, 700)])})
    assert search(data, NOISE).kind[1, 1] == KIND_NONE
    assert search(data, replace(NOISE, hit_frames=3)).kind[1, 1] == KIND_TWO_LEVEL


def test_a_hit_on_plain_noise_stays_a_single_event():
    x = np.round(1000 + np.random.default_rng(5).normal(0, SIGMA, FRAMES))
    x[40] += 637
    found = search(cube({9: x}), NOISE)
    assert found.kind[1, 1] == KIND_NONE and found.defect[1, 1] == DEFECT_SINGLE


def test_spikes_beside_a_hit_are_not_distinct_levels():
    """Four equal spikes pass the fit without the hit, but not the levels test,
    which leaves out two more frames: the hit does not count as one of them."""
    x = np.round(1000 + np.random.default_rng(6).normal(0, SIGMA, FRAMES))
    x[[10, 33, 58, 80]] += 50
    without = search(cube({9: x}), NOISE)
    x[40] += 1500
    found = search(cube({9: x}), NOISE)
    assert without.kind[1, 1] == found.kind[1, 1] == KIND_TWO_LEVEL
    assert not without.levels[1, 1] and not found.levels[1, 1]


@pytest.mark.parametrize(
    "params",
    [
        NOISE,
        COMBINED,
        replace(COMBINED, single_frame=False),
        replace(NOISE, hit_frames=5),
        replace(COMBINED, min_dwell=2, purity_max_sigma=1.5),
        replace(COMBINED, thresholds="fixed", bic_min=12.0),
        replace(COMBINED, float32_samples=True),
    ],
)
def test_explain_equals_the_search_with_hits(params):
    rng = np.random.default_rng(12)
    columns = {}
    for i in range(0, 48, 2):
        hits = [
            (int(z), float(rng.choice([-1, 1]) * rng.uniform(100, 3000)))
            for z in rng.choice(FRAMES, i // 2 % 4, replace=False)
        ]
        columns[i] = telegraph(hits, seed=i, level=rng.uniform(10, 80))
    data = cube(columns, dtype=np.float64)
    result = assert_explained(data, params)
    old = search(data, replace(params, hit_frames=0))
    assert result.count(KIND_TWO_LEVEL) > old.count(KIND_TWO_LEVEL)
    # Frames without a value: the counts, and so the thresholds, differ.
    data[5, 0, :] = np.nan
    data[60:70, 2, 2:6] = np.nan
    assert_explained(data, params)


def test_explain_names_the_hits_and_labels_every_frame():
    x = telegraph([(0, 900), (41, 637)])
    got = explain(x, NOISE, quantum=1.0)
    assert got.kind == KIND_TWO_LEVEL and got.hits == (0, 41)
    fit = got.mixture
    assert fit is not None and fit.labels.size == FRAMES
    np.testing.assert_array_equal(fit.labels, (np.arange(FRAMES) // 7) % 2)
    assert fit.transitions == got.events == np.count_nonzero(np.diff(fit.labels))
    assert got.refit is not None and got.refit.frames == FRAMES - 4
    # Positions count the frames without a value.
    y = np.insert(x, 10, np.nan)
    assert explain(y, NOISE, quantum=1.0).hits == (0, 42)
    # A hit that hides nothing is not left out.
    small = explain(telegraph([(41, 90)]), NOISE, quantum=1.0)
    assert small.kind == KIND_TWO_LEVEL and small.hits == ()


def test_count_hits():
    def count(values, most=2):
        return int(count_hits(np.sort(np.array(values, float))[:, None], most)[0])

    noise = [-2, -1, -1, 0, 0, 0, 1, 1]
    assert count([*noise, 9]) == 1
    assert count([*noise, 9, -8]) == 2
    assert count([*noise, 9, -8, 30]) == 1  # 30 stands out from 9; the third hides it
    assert count([*noise, 90, -80, 30], most=3) == 3
    # Exactly the ratio is no hit: whole-number noise often has 4 beside 2.
    assert count([*noise, 2 * HIT_RATIO]) == 0
    assert count([*noise, 2 * HIT_RATIO + 1]) == 1
    assert count([0] * 9) == 0 and count([0] * 9 + [5]) == 1
    assert count([0, 0, 0, 0, 50]) == 0  # too few frames to judge two
    assert count([*noise, 9], most=0) == 0


def test_hit_mask_and_without_hits():
    x = np.array([0.0, 1, 90, 0, -1, 1, np.nan, 0, -70, 0])
    np.testing.assert_array_equal(np.flatnonzero(hit_mask(x[:6], 1)), [2])
    np.testing.assert_array_equal(without_hits(x, 2), [0, 1, 0, -1, 1, 0, 0])
    assert without_hits(x, 0) is x


def test_the_refit_keeps_to_the_false_alarm_rate():
    """Noise with a hit in every pixel, so the refit judges them all."""
    rng = np.random.default_rng(21)
    pixels, rate = 100_000, 1e-4
    data = rng.normal(0, SIGMA, (FRAMES, pixels))
    data[rng.integers(FRAMES, size=pixels), np.arange(pixels)] += rng.uniform(
        60, 2000, pixels
    )
    params = replace(COMBINED, single_frame=False, false_alarm_rate=rate, level="none")
    found = search(np.round(data)[:, None, :].astype(np.int32), params).count()
    assert found <= 2 * rate * pixels + 5, found
