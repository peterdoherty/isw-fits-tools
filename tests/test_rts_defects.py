#  Copyright (C) 2026
#  Smithsonian Astrophysical Observatory, Cambridge, MA, USA
#  For conditions of distribution and use, see copyright notice in "copyright"

"""P6e1: the noisy-pixel classes and polarity (``rts_search.defects``)."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from fits_tools.rts_search.defects import (
    DEFECT_ERRATIC,
    DEFECT_NAMES,
    DEFECT_NOISY,
    DEFECT_NONE,
    DEFECT_RTS,
    DEFECT_SINGLE,
    POLARITY_BIPOLAR,
    POLARITY_DOWN,
    POLARITY_NAMES,
    POLARITY_NONE,
    POLARITY_RANDOM,
    POLARITY_UP,
    TYPICAL_ROWS,
    assign_classes,
    drop_farthest,
    excursion_sigma,
    pixel_measures,
    typical_rows,
    typical_sigma,
)
from fits_tools.rts_search.explain import KIND_PM, KIND_TWO_LEVEL, explain
from fits_tools.rts_search.params import (
    COMBINED,
    INSPECT_P6B3,
    NOISE,
    PIPELINE_1_0,
    PRESETS,
    SEARCH_VERSION,
    RtsSearchParams,
)
from fits_tools.rts_search.search import (
    CLASS_BYTES_PER_PIXEL,
    RESULT_BYTES_PER_PIXEL,
    plan_tiles,
    search,
    sweep,
    working_bytes_needed,
)

FRAMES, NY, NX = 100, 16, 16
SIGMA = 2.0

# The planted pixels: (x, y) -> (class, polarity).
SPIKES = (1, 1)  # +40 in frames 10, 40 and 60
TELEGRAPH = (2, 1)  # +20 in three runs of 10 frames
TELEGRAPH_DOWN = (3, 1)
HALF_TIME = (4, 1)  # +30 in 8 frames of every 20 (40% of the time)
NOISY = (5, 1)  # Gaussian σ 8
PM_RTS = (6, 1)  # ±30 in 4 frames of each sign
PM_TWO = (7, 1)  # ±30 in 2 frames of each sign
SINGLE_UP = (8, 1)  # +40 in frame 30
SINGLE_DOWN = (9, 1)  # −40 in frame 30
QUIET = (10, 1)  # σ 0.5 and +6 in frame 30: an excursion only in its own σ
EXPECTED = {
    SPIKES: (DEFECT_ERRATIC, POLARITY_UP),
    TELEGRAPH: (DEFECT_ERRATIC, POLARITY_UP),
    TELEGRAPH_DOWN: (DEFECT_ERRATIC, POLARITY_DOWN),
    HALF_TIME: (DEFECT_ERRATIC, POLARITY_UP),
    NOISY: (DEFECT_NOISY, POLARITY_RANDOM),
    PM_RTS: (DEFECT_RTS, POLARITY_BIPOLAR),
    PM_TWO: (DEFECT_ERRATIC, POLARITY_BIPOLAR),
    SINGLE_UP: (DEFECT_SINGLE, POLARITY_UP),
    SINGLE_DOWN: (DEFECT_SINGLE, POLARITY_DOWN),
    QUIET: (DEFECT_NONE, POLARITY_NONE),
}


def planted(seed: int = 11) -> np.ndarray:
    rng = np.random.default_rng(seed)
    data = 1000.0 + rng.normal(0.0, SIGMA, (FRAMES, NY, NX))

    def pixel(at):
        return data[:, at[1], at[0]]

    pixel(SPIKES)[[10, 40, 60]] += 40
    for start in (10, 40, 70):
        pixel(TELEGRAPH)[start : start + 10] += 20
        pixel(TELEGRAPH_DOWN)[start : start + 10] -= 20
    for start in range(0, FRAMES, 20):
        pixel(HALF_TIME)[start : start + 8] += 30
    pixel(NOISY)[:] = 1000.0 + rng.normal(0.0, 4 * SIGMA, FRAMES)
    pixel(PM_RTS)[[5, 25, 45, 65]] += 30
    pixel(PM_RTS)[[15, 35, 55, 75]] -= 30
    pixel(PM_TWO)[[5, 45]] += 30
    pixel(PM_TWO)[[25, 65]] -= 30
    pixel(SINGLE_UP)[30] += 40
    pixel(SINGLE_DOWN)[30] -= 40
    pixel(QUIET)[:] = 1000.0 + rng.normal(0.0, 0.5, FRAMES)
    pixel(QUIET)[30] += 6
    return np.round(data).astype(np.uint16)


@pytest.fixture(scope="module")
def result():
    data = planted()
    offsets = np.median(data.reshape(FRAMES, -1), axis=1).astype(np.float64)
    return data, offsets, search(data, NOISE, offsets=offsets)


def test_the_planted_pixels_get_their_classes(result):
    _, _, r = result
    for (x, y), (defect, polarity) in EXPECTED.items():
        got = (DEFECT_NAMES[r.defect[y, x]], POLARITY_NAMES[r.polarity[y, x]])
        assert got == (DEFECT_NAMES[defect], POLARITY_NAMES[polarity]), (x, y)
    # Nothing else in the Gaussian background is flagged.
    planted_mask = np.zeros((NY, NX), bool)
    for x, y in EXPECTED:
        planted_mask[y, x] = True
    assert not r.defect[~planted_mask].any()
    assert r.typical_sigma == pytest.approx(SIGMA, rel=0.05)


def test_the_reasons_behind_the_classes(result):
    data, offsets, r = result

    def at(p):
        return p[1], p[0]

    # Three spikes fit as two levels, but not without the two outlier frames.
    assert r.kind[at(SPIKES)] == KIND_TWO_LEVEL and not r.levels[at(SPIKES)]
    assert (r.up[at(SPIKES)], r.down[at(SPIKES)]) == (3, 0)
    # A telegraph keeps its levels; a half-time one too, though its σ is large.
    assert r.levels[at(TELEGRAPH)] and r.levels[at(HALF_TIME)]
    assert r.sigma[at(HALF_TIME)] > NOISE.noise_factor * r.typical_sigma
    # ±A with 4 events of each sign is RTS, with 2 it is ±A but not RTS.
    assert r.kind[at(PM_RTS)] == KIND_PM and r.kind[at(PM_TWO)] == KIND_PM
    # The quiet pixel's spike is beyond 5 of its own σ but not 5 typical σ.
    series = data[:, QUIET[1], QUIET[0]] - offsets
    assert pixel_measures(series, 5.0)[2] == 1
    assert r.up[at(QUIET)] == 0
    assert r.count_class() == len(EXPECTED) - 1
    assert r.count_class(DEFECT_ERRATIC) == 5 and r.count_class(DEFECT_SINGLE) == 2


def test_explain_gives_each_planted_pixel_its_class(result):
    data, offsets, r = result
    for x, y in EXPECTED:
        e = explain(
            data[:, y, x] - offsets, NOISE, quantum=1.0, typical_sigma=r.typical_sigma
        )
        assert (e.defect, e.polarity) == (r.defect[y, x], r.polarity[y, x])
        assert e.defect_name == DEFECT_NAMES[e.defect]
        assert e.polarity_name == POLARITY_NAMES[e.polarity]
        assert e.typical_sigma == r.typical_sigma
        assert (e.refit is not None) == (e.kind == KIND_TWO_LEVEL)
        if e.refit is not None:
            assert e.refit.frames == FRAMES - NOISE.outlier_frames
            assert e.levels == (e.refit.kind == KIND_TWO_LEVEL)


def test_without_a_typical_sigma_no_pixel_is_noisy(result):
    data, offsets, _ = result
    x, y = NOISY
    e = explain(data[:, y, x] - offsets, NOISE, quantum=1.0)
    assert math.isnan(e.typical_sigma) and e.defect != DEFECT_NOISY
    # Excursions are then measured in the pixel's own σ.
    x, y = QUIET
    assert explain(data[:, y, x] - offsets, NOISE, quantum=1.0).defect == DEFECT_SINGLE


def test_the_noise_factor_moves_pixels_into_noisy(result):
    data, offsets, r = result
    loose = search(data, replace(NOISE, noise_factor=1.05), offsets=offsets)
    assert loose.count_class(DEFECT_NOISY) > r.count_class(DEFECT_NOISY)
    strict = search(data, replace(NOISE, noise_factor=5.0), offsets=offsets)
    assert strict.defect[NOISY[1], NOISY[0]] != DEFECT_NOISY


def test_the_outlier_frames_and_events_each_are_the_parameters(result):
    data, offsets, _ = result
    r = search(data, replace(NOISE, outlier_frames=0), offsets=offsets)
    assert r.levels[SPIKES[1], SPIKES[0]]  # nothing removed: still two-level
    r = search(data, replace(NOISE, min_events_each=2), offsets=offsets)
    assert r.defect[PM_TWO[1], PM_TWO[0]] == DEFECT_RTS
    r = search(data, replace(NOISE, min_events_each=5), offsets=offsets)
    assert r.defect[PM_RTS[1], PM_RTS[0]] == DEFECT_ERRATIC


def test_the_classes_leave_the_verdicts_alone(result):
    data, offsets, r = result
    plain = search(data, COMBINED, offsets=offsets)
    for name in (
        "kind",
        "reason",
        "score",
        "amplitude",
        "events",
        "confidence",
        "occupancy",
        "examined",
    ):
        np.testing.assert_array_equal(getattr(plain, name), getattr(r, name))
    assert plain.defect is None and plain.sigma is None and plain.count_class() == 0
    assert math.isnan(plain.typical_sigma)
    assert r.nbytes == plain.nbytes + NY * NX * CLASS_BYTES_PER_PIXEL


def test_a_sweep_classifies_the_runs_that_ask(result):
    data, offsets, r = result
    s = sweep(
        data,
        COMBINED,
        [{}, {"classes": True}, {"classes": True, "excursion_k": 6.0}],
        offsets=offsets,
    )
    assert s.results[0].defect is None
    np.testing.assert_array_equal(s.results[1].defect, r.defect)
    assert s.results[1].typical_sigma == r.typical_sigma
    assert s.results[2].typical_sigma != r.typical_sigma  # clipped at another K


def test_a_screen_with_the_classes_is_refused():
    with pytest.raises(ValueError, match="screen none"):
        replace(NOISE, screen="variance")
    with pytest.raises(ValueError, match="outlier_frames"):
        replace(NOISE, outlier_frames=-1)
    with pytest.raises(ValueError, match="min_events_each"):
        replace(NOISE, min_events_each=0)
    with pytest.raises(ValueError, match="noise_factor"):
        replace(NOISE, noise_factor=1.0)
    with pytest.raises(ValueError, match="noise_factor"):
        replace(NOISE, noise_factor=100.5)
    assert replace(NOISE, noise_factor=100.0).noise_factor == 100.0
    with pytest.raises(TypeError):
        replace(NOISE, classes=1)
    with pytest.raises(TypeError):
        replace(NOISE, outlier_frames=2.0)
    with pytest.raises(TypeError):
        replace(NOISE, min_events_each=True)


def test_the_noise_preset_and_old_parameters():
    assert NOISE == replace(COMBINED, classes=True) and PRESETS["NOISE"] is NOISE
    assert NOISE.describe() == "NOISE"
    assert not any(p.classes for p in (COMBINED, PIPELINE_1_0, INSPECT_P6B3))
    assert (NOISE.outlier_frames, NOISE.min_events_each, NOISE.noise_factor) == (
        2,
        3,
        3.0,
    )
    assert SEARCH_VERSION == 2
    assert RtsSearchParams.from_json(NOISE.to_json()) == NOISE
    # Parameters written before the classes read back without them.
    old = {
        k: v
        for k, v in COMBINED.to_dict().items()
        if k not in ("classes", "outlier_frames", "min_events_each", "noise_factor")
    }
    assert RtsSearchParams.from_dict({"version": 1, **old}) == COMBINED
    with pytest.raises(ValueError, match="version 3"):
        RtsSearchParams.from_dict({"version": 3})


def test_the_class_results_count_in_the_memory_plan():
    shape, frames = (2048, 2048), 100
    plain = plan_tiles(shape, frames, 1 << 29, 4)
    classes = plan_tiles(shape, frames, 1 << 29, 4, class_runs=1)
    assert classes[0] < plain[0]
    assert working_bytes_needed(shape, frames, 1 << 29, 4, class_runs=1) <= 1 << 29
    budget = shape[0] * shape[1] * (RESULT_BYTES_PER_PIXEL + CLASS_BYTES_PER_PIXEL)
    with pytest.raises(MemoryError):
        plan_tiles(shape, frames, budget, 1, class_runs=1)
    assert plan_tiles(shape, frames, budget, 1)[0] >= 1


# -- the parts ---------------------------------------------------------------


def test_the_class_order():
    # RTS, distinct levels, Noisy, any verdict or 2 excursions, Single.
    rts = np.array([DEFECT_RTS, 0, 0, 0, 0, 0, 0, 0, 0])
    kind = np.array([KIND_TWO_LEVEL, KIND_TWO_LEVEL, 0, KIND_PM, 0, 0, 0, 0, 0])
    levels = np.array([True, True, False, False, False, False, False, False, False])
    sigma = np.array([9.0, 9.0, 9.0, 9.0, 9.0, 1.0, 1.0, 1.0, np.nan])
    up = np.array([1, 0, 5, 0, 1, 1, 1, 0, 0])
    down = np.array([1, 0, 0, 0, 0, 1, 0, 0, 0])
    lean = np.array([POLARITY_UP, POLARITY_DOWN] + [POLARITY_UP] * 7)
    defect, polarity = assign_classes(
        rts, kind, levels, sigma, up, down, lean, noise_factor=3.0, typical=1.0
    )
    assert defect.tolist() == [
        DEFECT_RTS,
        DEFECT_ERRATIC,
        DEFECT_NOISY,
        DEFECT_NOISY,
        DEFECT_NOISY,
        DEFECT_ERRATIC,
        DEFECT_SINGLE,
        DEFECT_NONE,
        DEFECT_NONE,
    ]
    assert polarity.tolist() == [
        POLARITY_BIPOLAR,
        POLARITY_DOWN,
        POLARITY_RANDOM,
        POLARITY_RANDOM,
        POLARITY_RANDOM,
        POLARITY_BIPOLAR,
        POLARITY_UP,
        POLARITY_NONE,
        POLARITY_NONE,
    ]
    assert defect.dtype == np.int8 and polarity.dtype == np.int8
    # Without a typical σ nothing is Noisy; a verdict is then Erratic.
    defect, _ = assign_classes(
        rts, kind, levels, sigma, up, down, lean, noise_factor=3.0, typical=math.nan
    )
    assert defect[2:5].tolist() == [DEFECT_ERRATIC, DEFECT_ERRATIC, DEFECT_SINGLE]
    # Just at the limit is not above it.
    defect, _ = assign_classes(
        np.zeros(1),
        np.zeros(1),
        np.zeros(1, bool),
        np.array([3.0]),
        np.zeros(1),
        np.zeros(1),
        np.array([POLARITY_UP]),
        noise_factor=3.0,
        typical=1.0,
    )
    assert defect[0] == DEFECT_NONE


def test_drop_farthest():
    x = np.array([0.0, 5.0, -1.0, 9.0, 1.0, -9.0, 0.0])
    np.testing.assert_array_equal(drop_farthest(x, 2), [0.0, 5.0, -1.0, 1.0, 0.0])
    assert drop_farthest(x, 0) is not None and np.array_equal(drop_farthest(x, 0), x)
    # On a tie the later frame goes; non-finite frames never do.
    np.testing.assert_array_equal(
        drop_farthest(np.array([3.0, 0.0, -3.0, 0.0]), 1), [3.0, 0.0, 0.0]
    )
    np.testing.assert_array_equal(
        drop_farthest(np.array([np.nan, 0.0, 7.0, 1.0, 0.5]), 1),
        [np.nan, 0.0, 1.0, 0.5],
    )
    assert drop_farthest(np.array([1.0, 2.0, 3.0, np.nan]), 2) is None
    assert drop_farthest(np.array([1.0, 2.0, 3.0, 4.0]), 2) is not None
    # Farthest from the median, not the mean.
    np.testing.assert_array_equal(
        drop_farthest(np.array([0.0, 0, 0, 0, 10, 4]), 2), [0.0, 0, 0, 0]
    )


def test_pixel_measures():
    v = np.zeros(50)
    v[::2] = 1.0
    v[[3, 7]] = 30.0
    v[11] = -30.0
    sigma, std, up, down, lean = pixel_measures(v, 5.0)
    assert (up, down, lean) == (2, 1, POLARITY_UP)
    assert std == pytest.approx(np.std(v, ddof=1))
    assert pixel_measures(v, 5.0, typical=10.0)[2:4] == (0, 0)  # beyond 5 × 10 only
    assert pixel_measures(-v, 5.0)[4] == POLARITY_DOWN
    s, d, u, dn, _ = pixel_measures(np.array([]), 5.0)
    assert math.isnan(s) and math.isnan(d) and (u, dn) == (0, 0)
    assert math.isnan(pixel_measures(np.array([2.0]), 5.0)[1])
    assert excursion_sigma(1.0, math.nan) == 1.0 and excursion_sigma(1.0, 2.0) == 2.0
    # Exactly at the limit is not beyond it.
    tie = np.zeros(41)
    tie[30:40] = 1.0
    tie[40] = 10.0
    assert pixel_measures(tie, 5.0, typical=2.0)[2] == 0
    assert pixel_measures(tie, 5.0, typical=1.99)[2] == 1


def test_typical_rows_and_sigma():
    assert typical_rows(10).tolist() == list(range(10))
    rows = typical_rows(2048)
    assert rows.size == TYPICAL_ROWS and rows[0] == 0 and rows[-1] == 2047
    assert typical_rows(1).tolist() == [0]
    assert typical_sigma(np.array([1.0, np.nan, 3.0, 2.0])) == 2.0
    assert math.isnan(typical_sigma(np.array([np.nan])))


def test_the_typical_sigma_comes_from_the_sampled_rows():
    rng = np.random.default_rng(2)
    data = np.round(1000 + rng.normal(0, 2.0, (FRAMES, 200, 8))).astype(np.uint16)
    rows = typical_rows(200)
    noisy_rows = np.setdiff1d(np.arange(200), rows)
    # Rows outside the sample are much noisier: the typical σ does not see them.
    data[:, noisy_rows] = np.round(
        1000 + rng.normal(0, 3.0, (FRAMES, noisy_rows.size, 8))
    )
    r = search(data, NOISE)
    assert r.typical_sigma == pytest.approx(2.0, rel=0.05)


def test_non_finite_pixels_use_the_typical_sigma_too(result):
    data, offsets, r = result
    data = data.astype(np.float64)
    data[3, QUIET[1], QUIET[0]] = np.nan
    with_nan = search(data, NOISE, offsets=offsets)
    assert with_nan.defect[QUIET[1], QUIET[0]] == DEFECT_NONE
    np.testing.assert_array_equal(with_nan.defect, r.defect)


def test_the_typical_sigma_with_no_whole_pixel():
    rng = np.random.default_rng(6)
    data = np.round(1000 + rng.normal(0, 2.0, (FRAMES, 8, 8)))
    data[0] = np.nan  # every pixel has a missing frame
    assert search(data, NOISE).typical_sigma == pytest.approx(2.0, rel=0.1)


def test_the_memory_plan_counts_the_classes():
    data = planted()
    budget = (
        NY * NX * (RESULT_BYTES_PER_PIXEL + CLASS_BYTES_PER_PIXEL) + FRAMES * 120 - 1
    )
    search(data, COMBINED, working_bytes=budget)
    with pytest.raises(MemoryError):
        search(data, NOISE, working_bytes=budget)


def test_explain_compares_the_stored_float32_sigma():
    rng = np.random.default_rng(8)
    for _ in range(20):
        series = rng.normal(0.0, 2.0, FRAMES)
        sigma64 = pixel_measures(series, 5.0)[0]
        if np.float32(sigma64) != sigma64:
            break
    f32 = float(np.float32(sigma64))
    typical = (sigma64 + f32) / (2 * NOISE.noise_factor)
    e = explain(series, NOISE, typical_sigma=typical)
    assert e.kind == 0
    assert (e.defect == DEFECT_NOISY) == (f32 > NOISE.noise_factor * typical)
