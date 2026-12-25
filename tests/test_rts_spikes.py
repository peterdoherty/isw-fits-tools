#  Copyright (C) 2026
#  Smithsonian Astrophysical Observatory, Cambridge, MA, USA
#  For conditions of distribution and use, see copyright notice in "copyright"

"""The single-frame metric: baseline, noise, excursions, groups."""

from __future__ import annotations

import math
import time

import numpy as np
import pytest

from fits_tools.rts_search.single_frame import (
    RTS_SPIKE_K,
    RTS_SPIKE_KINDS,
    RTS_SPIKE_MIN_EVENTS,
    RTS_SPIKE_MIN_FRAMES,
    RTS_SPIKE_MIN_ONE_SIDED,
    RTS_SPIKE_TOLERANCE,
    RTS_SPIKE_VERSION,
    rts_baseline,
    rts_spikes,
    spike_group,
)
from fits_tools.rts_search.split import (
    RTS_PURITY,
    FrameRange,
    purity_limit,
    robust_spread,
)

N = 100


def measure(series):
    series = np.asarray(series, dtype=np.float64)
    return rts_spikes(series, analysis_range=FrameRange.full(series.size))


def quiet(n=N, seed=0, sigma=1.0):
    """Seeded Gaussian noise with exactly zero median."""
    x = np.random.default_rng(seed).normal(0.0, sigma, n)
    return x - np.median(x)


def with_events(events, n=N, seed=0, sigma=1.0):
    """Quiet noise plus {frame: deviation} events."""
    x = quiet(n, seed, sigma)
    for frame, value in events.items():
        x[frame] += value
    return x


# The user's real pixel (X 1655, Y 1037 of a GSENSE6504BSI bias sequence,
# 2026-12-17): its excursion frames and sizes from a baseline of 0, on
# whole-number noise of sigma 2.1. 3 up and 1 down by about 38, and
# one-sided spikes of other sizes.
USER_EVENTS = {
    14: 38.0,
    37: 38.0,
    89: 38.0,
    16: -39.5,
    25: 27.0,
    32: 88.0,
    45: 47.0,
    47: 58.0,
    71: 13.0,
    97: 20.5,
}


def user_like():
    x = np.round(quiet(N, 7, 2.1) * 2) / 2
    for frame, value in USER_EVENTS.items():
        x[frame] = value
    return x


# ---------------------------------------------------------------------------
# Baseline and noise
# ---------------------------------------------------------------------------


def test_baseline_is_the_median_and_sigma_matches_gaussian_noise():
    x = np.random.default_rng(1).normal(5.0, 2.0, (500, 400))
    fit = rts_baseline(x)
    assert np.allclose(fit.baseline, np.median(x, axis=0))
    assert np.median(fit.sigma) == pytest.approx(2.0, rel=0.02)


def test_sigma_ignores_frequent_excursions():
    # 20% of frames at ±12σ: a 10% trim would be swamped; the clip is not.
    rng = np.random.default_rng(2)
    x = rng.normal(0.0, 1.0, (200, 300))
    events = rng.random(x.shape) < 0.2
    x += events * np.where(rng.random(x.shape) < 0.5, 12.0, -12.0)
    assert np.median(rts_baseline(x).sigma) == pytest.approx(1.0, rel=0.05)


def test_the_vectorized_baseline_matches_the_series_measure():
    x = np.random.default_rng(3).normal(0.0, 1.0, (N, 5))
    fit = rts_baseline(x)
    for column in range(5):
        m = measure(x[:, column])
        assert m.baseline == pytest.approx(fit.baseline[column])
        assert m.sigma == pytest.approx(fit.sigma[column])


def test_low_noise_whole_number_data():
    # Rounded noise of sigma 0.6 has a median absolute deviation of 0 in most
    # pixels; the clip starts at the quantization floor and recovers.
    x = np.round(np.random.default_rng(31).normal(0.0, 0.6, (N, 2000)))
    assert np.mean(np.median(np.abs(x - np.median(x, axis=0)), axis=0) == 0) > 0.9
    sigma = rts_baseline(x).sigma
    assert np.median(sigma) == pytest.approx(math.sqrt(0.36 + 1 / 12), rel=0.05)
    assert "rts" not in classify_all(x)


def test_data_quieter_than_its_quantization_is_floored():
    x = np.zeros(N)
    x[::25] = [1, -1, 1, -1]  # an RMS of 0.2, below 1/sqrt(12) = 0.289
    m = measure(x)
    assert m.sigma == pytest.approx(1 / math.sqrt(12))
    assert m.kind == "none"


def test_a_constant_series():
    m = measure(np.full(N, 7.0))
    assert m.baseline == 7.0 and m.sigma == 0.0
    assert m.kind == "none" and m.excursion_frames.size == 0
    assert math.isnan(m.score)


def test_large_offsets_keep_their_precision():
    x = with_events({10: 12.0, 20: -12.0, 30: 12.0})
    near, far = measure(x), measure(x + 1e12)
    assert far.sigma == pytest.approx(near.sigma, rel=1e-3)
    assert np.array_equal(far.excursion_frames, near.excursion_frames)


# ---------------------------------------------------------------------------
# The ±A group
# ---------------------------------------------------------------------------


def test_a_group_with_both_signs():
    amplitude, members = spike_group(np.array([10.0, -10.5, 9.5, 30.0]), 3.0)
    assert amplitude == 10.0
    assert members.tolist() == [True, True, True, False]


def test_the_group_settles_on_the_median_of_its_members():
    # Started at 47 the members are 39.5 and 47 (median 43.25), which pulls
    # in every 38; regrouped about the median of those, 47 drops out again.
    d = np.array([38.0, -38.0, 38.0, 38.0, 47.0, -39.5])
    amplitude, members = spike_group(d, 3 * 2.72)
    assert amplitude == 38.0
    assert members.tolist() == [True, True, True, True, False, True]


def test_both_signs_win_over_a_larger_one_sided_group():
    amplitude, members = spike_group(
        np.array([20.0, 20.0, 20.0, 20.0, 40.0, -40.0]), 3.0
    )
    assert amplitude == 40.0
    assert members.tolist() == [False, False, False, False, True, True]


def test_more_members_then_smaller_spread_then_smaller_amplitude():
    assert spike_group(np.array([10.0, -10.0, 10.0, 30.0, -30.0]), 3.0)[0] == 10.0
    assert spike_group(np.array([10.0, -12.0, 30.0, -30.5]), 3.0)[0] == 30.25
    assert spike_group(np.array([10.0, -10.0, 30.0, -30.0]), 3.0)[0] == 10.0


def test_no_group_without_two_members():
    for d in (np.empty(0), np.array([10.0]), np.array([10.0, 20.0, -40.0])):
        amplitude, members = spike_group(d, 3.0)
        assert math.isnan(amplitude)
        assert not members.any()


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------


def test_the_user_like_pixel_is_plus_or_minus_a_rts():
    m = measure(user_like())
    assert m.kind == "rts"
    assert m.reason == "3 up and 1 down by about 38"
    assert m.amplitude == 38.0
    assert m.grouped_positive == 3 and m.grouped_negative == 1
    grouped = set(m.excursion_frames[m.grouped].tolist())
    assert grouped == {14, 16, 37, 89}
    x = user_like()
    beyond = np.flatnonzero(np.abs(x - m.baseline) > 5 * m.sigma)
    assert m.excursion_frames.tolist() == beyond.tolist()
    assert set(beyond.tolist()) <= set(USER_EVENTS)  # the noise has no excursion
    assert m.score == pytest.approx(38.0 / m.sigma)


def test_three_events_with_both_signs_is_the_minimum():
    assert RTS_SPIKE_MIN_EVENTS == 3
    assert measure(with_events({10: 12.0, 50: -12.0, 80: 12.0})).kind == "rts"
    two = measure(with_events({10: 12.0, 50: -12.0}))
    assert two.kind == "excursions"
    assert two.reason == "2 excursions, no group of 3 of one size in both directions"


def test_fewer_than_four_one_sided_excursions_are_not_rts():
    up = measure(with_events({10: 12.0, 50: 12.0, 80: 12.0}))
    assert (up.kind, up.reason) == ("excursions", "3 excursions, all up")
    down = measure(with_events({10: -12.0, 50: -12.0}))
    assert (down.kind, down.reason) == ("excursions", "2 excursions, all down")
    one = measure(with_events({10: 300.0}))
    assert (one.kind, one.reason) == ("excursions", "1 excursion up")


# ---------------------------------------------------------------------------
# One-sided RTS (version 2)
# ---------------------------------------------------------------------------


def placed(events, n=N, seed=0):
    """Quiet noise with the {frame: value} events set exactly (not added)."""
    x = quiet(n, seed)
    for frame, value in events.items():
        x[frame] = value
    return x


def assert_one_sided(m, count_text, size):
    """One-sided with this count and direction, and A near *size* (the baseline is near 0)."""
    assert m.kind == "one-sided"
    assert m.reason == f"{count_text} by about {m.amplitude:.4g}"
    assert m.amplitude == pytest.approx(size, abs=0.3)


def test_version_two_constants():
    assert RTS_SPIKE_VERSION == 2
    assert RTS_SPIKE_MIN_ONE_SIDED == 4
    assert RTS_PURITY == 1.5
    assert RTS_SPIKE_KINDS == ("rts", "one-sided", "excursions", "none")


def test_one_sided_up_and_down():
    frames = [10, 30, 50, 70, 90]
    up = measure(placed(dict.fromkeys(frames, 12.0)))
    assert_one_sided(up, "5 up", 12)
    assert up.sides == (1,) and up.grouped.all()
    assert up.amplitude == pytest.approx(12.0 - up.baseline)
    assert up.score == pytest.approx(up.amplitude / up.sigma)
    down = measure(placed(dict.fromkeys(frames, -12.0)))
    assert_one_sided(down, "5 down", 12)
    assert down.sides == (-1,) and down.grouped_negative == 5


def test_one_sided_a_is_the_median_size():
    m = measure(placed({10: 12.0, 30: 12.0, 50: 12.0, 70: 12.5, 90: 14.0}))
    assert m.kind == "one-sided"
    assert m.amplitude == pytest.approx(12.0 - m.baseline)  # the mean would be 12.5


def test_a_one_sided_group_names_excursions_of_another_size():
    # Modelled on (1280, 83): three at +66, one at +19, one at -25.
    m = measure(placed({10: 66.0, 30: 67.0, 50: 66.0, 70: 19.0, 90: -25.0}))
    assert m.kind == "one-sided"
    assert m.excursion_frames[m.grouped].tolist() == [10, 30, 50]
    assert (
        m.reason
        == f"3 up by about {m.amplitude:.4g}; 1 other up (about {19.0 - m.baseline:.4g})"
    )
    assert m.amplitude == pytest.approx(66.0 - m.baseline)
    # The spread shown is that of every excursion up, the set the limit tests.
    assert m.spread == pytest.approx(robust_spread(m.deviations[m.deviations > 0]))
    # Modelled on (1710, 1936): three at +12, two at about +24.
    two = measure(placed({10: 12.0, 30: 12.4, 50: 24.0, 70: 25.0, 90: 12.0}))
    assert two.kind == "one-sided"
    assert two.excursion_frames[two.grouped].tolist() == [10, 30, 90]
    assert two.reason == (
        f"3 up by about {two.amplitude:.4g}; "
        f"2 others up (about {24.5 - two.baseline:.4g})"
    )


def test_one_sided_a_is_the_median_of_the_group_alone():
    # All five up have a median of 12.6; the four of one size, 12.3.
    m = measure(placed({10: 12.0, 30: 12.0, 50: 12.6, 70: 12.6, 90: 30.0}))
    assert m.kind == "one-sided" and int(m.grouped.sum()) == 4
    assert m.amplitude == pytest.approx(12.3 - m.baseline)


def test_the_one_sided_group_is_within_the_tolerance_of_a():
    x = placed(dict.fromkeys([10, 30, 50, 70, 90], 30.0))
    first = measure(x)
    b, sigma = first.baseline, first.sigma

    def fifth_at(offset):
        x[90] = 30.0 + offset * sigma
        m = measure(x)
        assert (m.baseline, m.sigma, m.kind) == (b, sigma, "one-sided")
        return int(m.grouped.sum())

    assert fifth_at(2.9) == 5
    assert fifth_at(3.1) == 4


def test_four_one_sided_excursions_is_the_minimum():
    four = measure(placed(dict.fromkeys([10, 30, 50, 70], 12.0)))
    assert_one_sided(four, "4 up", 12)
    three = measure(placed(dict.fromkeys([10, 30, 50], 12.0)))
    assert (three.kind, three.reason) == ("excursions", "3 excursions, all up")


def test_one_sided_sizes_must_spread_only_by_the_noise():
    m = measure(placed({10: 10.0, 30: 20.0, 50: 30.0, 70: 40.0, 90: 50.0}))
    assert m.kind == "excursions"
    spread = robust_spread(m.deviations)
    assert m.reason == (
        f"5 excursions, all up; the 5 up spread {spread / m.sigma:.1f}σ, "
        "more than the noise (random sizes)"
    )
    mixed = measure(placed({10: 10.0, 30: 20.0, 50: 30.0, 70: 40.0, 90: -50.0}))
    assert mixed.kind == "excursions"
    assert mixed.reason.endswith(
        "; the 4 up spread "
        f"{robust_spread(mixed.deviations[:4]) / mixed.sigma:.1f}σ, "
        "more than the noise (random sizes)"
    )


def test_the_one_sided_purity_boundary():
    # Sizes A-d, A-d, A, A+d, A+d: a robust spread of 1.4826 d. Events beyond
    # the clip leave the baseline and noise alone, so the limit is fixed.
    x = placed(dict.fromkeys([10, 30, 50, 70, 90], 30.0))
    first = measure(x)
    limit = purity_limit(first.sigma, x)

    def kind(d):
        x[[10, 30, 50, 70, 90]] = [30 - d, 30 - d, 30, 30 + d, 30 + d]
        m = measure(x)
        assert (m.baseline, m.sigma) == (first.baseline, first.sigma)
        assert robust_spread(m.deviations) == pytest.approx(1.4826 * d, rel=1e-4)
        return m.kind

    assert kind(0.99 * limit / 1.4826) == "one-sided"
    assert kind(1.01 * limit / 1.4826) == "excursions"


def test_the_sign_with_more_events_wins_then_the_smaller_spread():
    m = measure(
        placed(
            {
                **dict.fromkeys([5, 15, 25, 35, 45, 55], 12.0),
                **dict.fromkeys([10, 30, 60, 80], -30.0),
            }
        )
    )
    assert_one_sided(m, "6 up", 12)
    assert m.excursion_frames[m.grouped].tolist() == [5, 15, 25, 35, 45, 55]
    tied = measure(
        placed(
            {
                10: 12.0,
                30: 12.0,
                50: 12.0,
                70: 12.0,
                20: -30.0,
                40: -30.5,
                60: -29.5,
                80: -31.0,
            }
        )
    )
    assert_one_sided(tied, "4 up", 12)
    flipped = measure(
        placed(
            {
                10: 12.0,
                30: 12.5,
                50: 11.5,
                70: 13.0,
                20: -30.0,
                40: -30.0,
                60: -30.0,
                80: -30.0,
            }
        )
    )
    assert_one_sided(flipped, "4 down", 30)


def test_plus_or_minus_a_wins_over_a_larger_one_sided_set():
    m = measure(
        placed(
            {
                10: 12.0,
                20: -12.0,
                30: 12.0,
                **dict.fromkeys([40, 50, 60, 70, 80, 90], 30.0),
            }
        )
    )
    assert m.kind == "rts"
    assert m.reason.startswith("2 up and 1 down by about ")
    assert m.amplitude == pytest.approx(12.0, abs=0.3)


def test_the_group_tolerance_is_three_sigma():
    assert RTS_SPIKE_TOLERANCE == 3.0
    # Events beyond the clip do not move the baseline or the noise, so they
    # can be placed exactly in units of sigma.
    x = quiet()
    x[[10, 50, 80]] = [100.0, -100.0, 100.0]
    first = measure(x)
    b, sigma = first.baseline, first.sigma

    def third_at(size):
        x[[10, 50, 80]] = [b + 12 * sigma, b - 12 * sigma, b + size * sigma]
        m = measure(x)
        assert (m.baseline, m.sigma) == (b, sigma)
        return m.kind

    assert third_at(12 + 2.9) == "rts"
    assert third_at(12 + 3.1) == "excursions"


def test_many_excursions_are_measured_quickly():
    rng = np.random.default_rng(24)
    x = rng.normal(0.0, 1.0, 5000)
    events = rng.random(5000) < 0.45
    x[events] += rng.choice([-1, 1], events.sum()) * rng.uniform(10, 200, events.sum())
    start = time.perf_counter()
    m = measure(x)
    assert time.perf_counter() - start < 0.05  # well within the 50 ms selection budget
    assert m.deviations.size > 2000


def test_no_excursions():
    m = measure(quiet())
    assert (m.kind, m.reason) == ("none", f"no frame beyond {RTS_SPIKE_K:g}σ")
    assert m.limits == pytest.approx(
        (m.baseline - 5 * m.sigma, m.baseline + 5 * m.sigma)
    )


def test_too_few_frames():
    assert RTS_SPIKE_MIN_FRAMES == 60
    x = with_events({10: 12.0, 20: -12.0, 30: 12.0}, n=RTS_SPIKE_MIN_FRAMES)
    assert measure(x).kind == "rts"
    short = measure(x[:-1])
    assert (short.kind, short.reason) == (
        "none",
        "too few frames (59 finite, 60 needed)",
    )
    assert not short.measured
    assert math.isnan(short.sigma) and short.excursion_frames.size == 0


def test_shift_scale_negation_and_time_reversal():
    x = with_events({10: 12.0, 50: -12.0, 80: 12.5, 90: 30.0})
    base = measure(x)
    shifted, scaled = measure(x + 100.0), measure(3.0 * x)
    assert np.array_equal(shifted.excursion_frames, base.excursion_frames)
    assert shifted.amplitude == pytest.approx(base.amplitude)
    assert scaled.amplitude == pytest.approx(3 * base.amplitude)
    assert scaled.score == pytest.approx(base.score)
    negated = measure(-x)
    assert (negated.grouped_positive, negated.grouped_negative) == (
        base.grouped_negative,
        base.grouped_positive,
    )
    reversed_ = measure(x[::-1])
    assert (
        sorted((N - 1 - reversed_.excursion_frames).tolist())
        == base.excursion_frames.tolist()
    )
    assert reversed_.kind == base.kind and reversed_.amplitude == base.amplitude


def test_invalid_frames_and_the_range():
    x = with_events({10: 12.0, 50: -12.0, 80: 12.0}, n=120)
    x[[5, 60]] = [np.nan, np.inf]
    m = rts_spikes(x, analysis_range=FrameRange(0, 120))
    assert m.frames == 118
    assert m.excursion_frames.tolist() == [10, 50, 80]
    late = rts_spikes(x, analysis_range=FrameRange(40, 120))
    assert late.frames == 79  # one invalid frame inside
    assert late.excursion_frames.tolist() == [50, 80]  # numbered in the full series
    assert late.kind == "excursions"


# ---------------------------------------------------------------------------
# Null and other pixel types
# ---------------------------------------------------------------------------


def classify_all(samples: np.ndarray) -> list[str]:
    """rts_spikes kinds for each column, screening out columns that cannot be RTS."""
    fit = rts_baseline(samples)
    d = samples - fit.baseline
    out = np.abs(d) > RTS_SPIKE_K * fit.sigma
    up, down = (out & (d > 0)).sum(axis=0), (out & (d < 0)).sum(axis=0)
    kinds = np.where(up + down > 0, "excursions", "none").tolist()
    plus_minus = (up > 0) & (down > 0) & (up + down >= RTS_SPIKE_MIN_EVENTS)
    one_sided = (up >= RTS_SPIKE_MIN_ONE_SIDED) | (down >= RTS_SPIKE_MIN_ONE_SIDED)
    for column in np.flatnonzero(plus_minus | one_sided):
        kinds[column] = measure(samples[:, column]).kind
    return kinds


@pytest.mark.parametrize("frames", [60, 100, 500])
@pytest.mark.parametrize("whole", [False, True])
def test_pure_noise_is_never_rts(frames, whole):
    rng = np.random.default_rng([21, frames, whole])
    x = rng.normal(0.0, 2.3 if whole else 1.0, (frames, 20_000))
    if whole:
        x = np.round(x)
    kinds = classify_all(x)
    assert "rts" not in kinds and "one-sided" not in kinds


def test_hits_are_one_sided_excursions():
    rng = np.random.default_rng(22)
    for _ in range(50):
        x = quiet(N, int(rng.integers(1 << 30)))
        x[rng.choice(N, int(rng.integers(1, 4)), replace=False)] += rng.uniform(
            10, 300, 1
        )
        assert measure(x).reason.endswith("up")


def test_dwelling_two_level_pixels_and_ramps_are_never_single_frame_rts():
    rng = np.random.default_rng(23)
    for flip in (0.02, 0.1, 0.3):
        for _ in range(100):
            states = np.cumsum(rng.random(N) < flip) % 2
            assert measure(rng.normal(0, 1, N) + 8.0 * states).kind != "rts"
    for _ in range(100):
        assert measure(rng.normal(0, 1, N) + np.linspace(0, 20, N)).kind != "rts"
