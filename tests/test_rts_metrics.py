#  Copyright (C) 2026
#  Smithsonian Astrophysical Observatory, Cambridge, MA, USA
#  For conditions of distribution and use, see copyright notice in "copyright"

"""The two-level split metric: levels, noise, score, trigger, classification."""

from __future__ import annotations

import math

import numpy as np
import pytest

from fits_tools.rts_search.split import (
    RTS_METRIC_VERSION,
    RTS_MIN_FRAMES,
    RTS_PURITY,
    RTS_S_MIN_FLOOR,
    RTS_S_MIN_TABLE,
    RTS_TRIGGER,
    RTS_TRIM,
    FrameRange,
    purity_limit,
    robust_spread,
    rts_levels,
    rts_metrics,
    rts_threshold,
)


def full(series) -> FrameRange:
    return FrameRange.full(len(series))


def measure(series, **kwargs):
    series = np.asarray(series, dtype=np.float64)
    return rts_metrics(series, analysis_range=full(series), **kwargs)


JITTER = np.array([-0.1, 0.0, 0.1])
# E[Z^2 | |Z| < q] for the 10% trim: 1.6449 is the 95th percentile of a Gaussian.
TRIM_SIGMA = 1.0 / math.sqrt(
    1.0 - 2.0 * 1.6448536 * math.exp(-(1.6448536**2) / 2) / math.sqrt(2 * math.pi) / 0.9
)


def blocks(pattern, size, low=0.0, high=10.0):
    """Blocks of *size* frames at *low* (0) or *high* (1), plus a small jitter."""
    values = np.repeat([high if p else low for p in pattern], size)
    return values + np.resize(JITTER, values.size)


# ---------------------------------------------------------------------------
# Levels, noise, and score
# ---------------------------------------------------------------------------


def test_two_blocks_of_levels():
    x = blocks([0, 1, 0, 1, 0, 1], 5)
    m = measure(x)
    low_group, high_group = np.sort(x)[:15], np.sort(x)[15:]
    assert m.low == pytest.approx(np.median(low_group))
    assert m.high == pytest.approx(np.median(high_group))
    assert m.split == pytest.approx((low_group.max() + high_group.min()) / 2)
    squared = np.sort(
        np.concatenate([(low_group - m.low) ** 2, (high_group - m.high) ** 2])
    )
    kept = 30 - math.ceil(RTS_TRIM * 30)
    assert m.sigma == pytest.approx(TRIM_SIGMA * math.sqrt(squared[:kept].mean()))
    assert m.score == pytest.approx(m.amplitude / m.sigma)
    assert (m.kind, m.reason) == ("rts", "5 transitions")
    assert m.transitions == 5 and m.high_fraction == 0.5
    assert (m.longest_low, m.longest_high) == (5, 5)
    assert (m.mean_dwell_low, m.mean_dwell_high) == (5.0, 5.0)
    np.testing.assert_array_equal(m.states, np.repeat([0, 1, 0, 1, 0, 1], 5))
    assert m.triggers == pytest.approx(
        (m.low + RTS_TRIGGER[0] * m.amplitude, m.low + RTS_TRIGGER[1] * m.amplitude)
    )


def test_the_split_minimizes_the_within_group_sum_of_squares():
    rng = np.random.default_rng(3)
    for _ in range(20):
        x = np.concatenate([rng.normal(0, 1, 17), rng.normal(rng.uniform(2, 9), 1, 9)])
        s = np.sort(x)
        sums = [
            np.var(s[:k]) * k + np.var(s[k:]) * (s.size - k)
            for k in range(3, s.size - 2)
        ]
        k = 3 + int(np.argmin(sums))
        m = measure(x)
        assert m.low == pytest.approx(np.median(s[:k]))
        assert m.high == pytest.approx(np.median(s[k:]))


def test_each_group_holds_at_least_the_minimum():
    # One sample far above the rest: alone it would be the best split.
    x = np.concatenate([np.resize(JITTER, 29), [50.0]])
    m = measure(x)
    assert m.high == pytest.approx(np.median(np.sort(x)[-3:]))
    m = measure(x, min_state_frames=1)
    assert m.high == 50.0


def test_the_vectorized_levels_match_the_series_measure():
    rng = np.random.default_rng(4)
    samples = rng.normal(0, 1, (41, 30)) + 6 * (rng.random((41, 30)) < 0.3)
    samples[:, 0] = np.round(samples[:, 0])  # whole numbers
    levels = rts_levels(samples)
    for column in range(samples.shape[1]):
        m = measure(samples[:, column])
        assert (
            levels.low[column],
            levels.high[column],
            levels.split[column],
            levels.sigma[column],
            levels.score[column],
        ) == pytest.approx((m.low, m.high, m.split, m.sigma, m.score))
    np.testing.assert_allclose(levels.amplitude, levels.high - levels.low)


def test_levels_need_room_for_two_groups():
    with pytest.raises(ValueError):
        rts_levels(np.zeros((5, 2)))


def test_large_offsets_keep_their_precision():
    x = blocks([0, 1, 0, 1], 6)
    near = measure(x)
    far = measure(x + 1e9)
    assert far.score == pytest.approx(near.score, rel=1e-6)
    assert far.low - 1e9 == pytest.approx(near.low, abs=1e-6)


def test_shift_and_scale():
    rng = np.random.default_rng(5)
    x = rng.normal(0, 1, 80) + 9 * ((np.arange(80) // 9) % 2)
    m = measure(x)
    shifted, scaled = measure(x + 123.0), measure(4.0 * x)
    assert shifted.score == pytest.approx(m.score) and scaled.score == pytest.approx(
        m.score
    )
    assert shifted.amplitude == pytest.approx(m.amplitude)
    assert scaled.amplitude == pytest.approx(4.0 * m.amplitude)
    assert scaled.sigma == pytest.approx(4.0 * m.sigma)
    assert shifted.transitions == scaled.transitions == m.transitions


def test_time_reversal_keeps_the_score_and_transitions():
    # No samples between the triggers, where the state depends on the direction.
    rng = np.random.default_rng(6)
    x = rng.normal(0, 0.5, 70) + 9 * ((np.arange(70) // 6) % 2)
    m, r = measure(x), measure(x[::-1])
    assert r.score == pytest.approx(m.score)
    assert r.transitions == m.transitions
    np.testing.assert_array_equal(r.states, m.states[::-1])


def test_a_constant_series_scores_zero():
    m = measure(np.full(30, 7.0))
    assert (m.low, m.high, m.sigma, m.score) == (7.0, 7.0, 0.0, 0.0)
    assert m.kind == "none" and m.reason.startswith("score 0.0 below")


def test_whole_number_data_has_a_quantization_floor():
    # Mostly one value: the median absolute deviation is 0.
    x = np.full(40, 100.0)
    x[[5, 6, 7, 20, 21, 22]] = 103.0
    m = measure(x)
    assert m.sigma == pytest.approx(3.0 / math.sqrt(12.0))
    assert m.score == pytest.approx(3.0 / m.sigma)
    assert math.isfinite(m.score)


# ---------------------------------------------------------------------------
# Trigger, frames, and classification
# ---------------------------------------------------------------------------


def test_the_trigger_has_hysteresis():
    x = blocks([0, 1, 0, 1], 8)
    x[3] = 6.0  # above the split, below the upper trigger: stays low
    x[12] = 4.0  # below the split, above the lower trigger: stays high
    m = measure(x)
    assert m.states[3] == 0 and m.states[12] == 1
    assert m.transitions == 3


def test_the_first_frame_starts_at_the_nearer_level():
    x = blocks([1, 0, 1, 0], 8)
    x[0] = 5.5  # nearer high, between the triggers
    assert measure(x).states[0] == 1
    x[0] = 4.5
    assert measure(x).states[0] == 0


def test_invalid_frames_and_the_range():
    x = blocks([0, 1, 0, 1, 0], 6)
    x[[2, 14]] = [np.nan, np.inf]
    x[[20, 21]] = np.nan  # a gap inside the second high dwell (frames 18-23)
    m = rts_metrics(x, analysis_range=FrameRange(1, 28))
    assert m.frames == 28 - 4
    assert m.states[0] == -1 and m.states[29] == -1  # outside the range
    assert m.states[2] == m.states[14] == m.states[20] == m.states[21] == -1
    assert m.transitions == 4  # the gap is not a transition
    # The dwell continues across the gap: high dwells of 6 and 4 frames.
    assert (m.longest_high, m.mean_dwell_high) == (6, 5.0)
    # The fraction is of finite frames in the range, not of the series.
    assert m.high_fraction == 10 / 24


def test_dwells_of_different_lengths():
    lengths = [3, 4, 7, 2, 5, 9]  # low, high, low, high, low, high
    x = np.concatenate([np.full(n, 10.0 * (i % 2)) for i, n in enumerate(lengths)])
    m = measure(x + np.resize(JITTER, x.size))
    assert (m.longest_low, m.mean_dwell_low) == (7, 5.0)
    assert (m.longest_high, m.mean_dwell_high) == (9, 5.0)
    assert m.high_fraction == 15 / 30


def test_too_few_frames():
    x = blocks([0, 1, 0, 1], 5)
    x[0] = np.nan
    m = measure(x)
    assert m.frames == RTS_MIN_FRAMES - 1
    assert not m.measured and math.isnan(m.score) and math.isnan(m.threshold)
    assert m.kind == "none" and m.reason == "too few frames (19 finite, 20 needed)"
    assert (m.states == -1).all()
    m = measure(blocks([0, 1, 0, 1], 5))
    assert m.measured and m.kind == "rts"


# ---------------------------------------------------------------------------
# Purity (version 2): each level spreads only by the noise
# ---------------------------------------------------------------------------


def test_version_two_constants():
    assert RTS_METRIC_VERSION == 2
    assert RTS_PURITY == 1.5
    assert RTS_S_MIN_FLOOR == 4.5


def test_robust_spread():
    assert robust_spread(np.array([1.0, 2.0, 3.0, 4.0, 100.0])) == pytest.approx(
        1.4826, rel=1e-4
    )
    assert math.isnan(robust_spread(np.empty(0)))


def test_the_purity_limit_allows_one_quantization_step():
    whole = np.array([0.0, 1.0, 2.0, 5.0])
    assert purity_limit(2.0, whole) == pytest.approx(3.0)  # the noise dominates
    assert purity_limit(0.5, whole) == pytest.approx(1.4826, rel=1e-4)  # the step does
    assert purity_limit(2.0, np.full(5, 3.0)) == pytest.approx(3.0)
    # A pure level of jitter over three adjacent values passes.
    jitter = np.resize(JITTER, 30)
    assert robust_spread(jitter) <= purity_limit(np.std(jitter), jitter)


def two_level_with_high(high_values, n=40):
    """Low frames of jitter around 0, then the high frames in pairs (dwells of 2)."""
    x = np.resize(JITTER, n).astype(float)
    frames = [f for k in range(len(high_values) // 2) for f in (4 + 6 * k, 5 + 6 * k)]
    x[frames] = high_values
    return x


def test_a_high_level_of_random_sizes_is_not_rts():
    clean = measure(two_level_with_high(np.array([10.0, 10.1, 9.9, 10.0, 10.1, 9.9])))
    assert clean.kind == "rts"
    assert clean.spread_high <= purity_limit(
        clean.sigma, two_level_with_high(np.array([10.0, 10.1, 9.9, 10.0, 10.1, 9.9]))
    )
    spiky = measure(two_level_with_high(np.array([10.0, 14.0, 8.0, 19.0, 11.0, 25.0])))
    assert spiky.score >= spiky.threshold and spiky.longest_high == 2
    assert spiky.kind == "none"
    assert spiky.reason.startswith("a level spreads ")
    assert spiky.reason.endswith("σ, more than the noise (random sizes)")
    # Negated, the random sizes are in the low level: still not a trap.
    negated = measure(
        -two_level_with_high(np.array([10.0, 14.0, 8.0, 19.0, 11.0, 25.0]))
    )
    assert negated.spread_low > negated.spread_high
    assert negated.kind == "none" and negated.reason.startswith("a level spreads ")


def test_the_purity_boundary():
    # Gaussian low frames; the high level's sizes are A-d, A, A+d (in
    # pairs), a robust spread of 1.4826 d. The noise estimate depends a little
    # on d, so the limit is read from each series.
    low = np.random.default_rng(5).normal(0.0, 1.0, 60)

    def case(d):
        x = low.copy()
        x[[10, 11, 25, 26, 40, 41]] = [30 - d, 30 - d, 30.0, 30.0, 30 + d, 30 + d]
        m = measure(x)
        assert m.score >= m.threshold and m.longest_high == 2
        return m, max(m.spread_low, m.spread_high) / purity_limit(m.sigma, x)

    ratios = []
    for d in np.linspace(0.2, 4.0, 39):
        m, ratio = case(d)
        ratios.append(ratio)
        assert (m.kind == "rts") == (ratio <= 1.0), (d, ratio, m.kind)
    assert min(ratios) < 0.9 and max(ratios) > 1.1


def test_an_impure_step_is_not_a_step():
    x = blocks([0, 1], 15, high=40.0)
    assert measure(x).kind == "step"
    x[15:] += np.resize([0.0, 3.0, -3.0, 6.0], 15)
    m = measure(x)
    assert m.transitions == 1
    assert m.kind == "none" and "random sizes" in m.reason


def test_random_size_spikes_are_rarely_rts():
    # Without purity about half of these pass as RTS; with it a few do, when
    # the spike sizes happen to bunch together (P6a3 calibration: 3-7%).
    rng = np.random.default_rng(16)
    passed = 0
    for _ in range(300):
        x = rng.normal(0, 1, 100)
        hit = rng.random(100) < 0.1
        x[hit] += rng.uniform(6.0, 40.0, hit.sum())
        passed += measure(x).kind == "rts"
    assert passed <= 15


def test_a_single_change_is_a_step():
    m = measure(blocks([0, 1], 15))
    assert (m.kind, m.reason, m.transitions) == ("step", "one transition", 1)


def test_single_frame_visits_are_not_rts():
    x = np.resize(JITTER, 40)
    x[[5, 14, 22, 31]] = 10.0  # four hits
    m = measure(x)
    assert m.score >= m.threshold and m.transitions == 8
    assert m.longest_high == 1
    assert (m.kind, m.reason) == ("none", "a level is visited only in single frames")
    x[[15, 23]] = 10.0  # two of them now last two frames
    m = measure(x)
    assert m.longest_high == 2 and m.kind == "rts"
    y = 10.0 - x  # the low level visited in single frames
    assert measure(y.copy()).kind == "rts"
    y[[15, 23]] = y[[16, 24]]
    assert measure(y).reason == "a level is visited only in single frames"


def test_a_score_below_the_threshold():
    rng = np.random.default_rng(7)
    m = measure(rng.normal(0, 1, 100))
    assert m.score < m.threshold
    assert (m.kind, m.reason) == (
        "none",
        f"score {m.score:.1f} below the threshold 4.5",
    )


def test_an_explicit_threshold():
    x = blocks([0, 1, 0, 1], 8)
    m = measure(x)
    assert measure(x, threshold=m.score + 1).kind == "none"
    assert measure(x, threshold=m.score).kind == "rts"
    assert measure(x, threshold=m.score + 1).threshold == m.score + 1


# ---------------------------------------------------------------------------
# Threshold table and pure-noise calibration
# ---------------------------------------------------------------------------


def test_threshold_table():
    assert math.isnan(rts_threshold(RTS_MIN_FRAMES - 1))
    frames = [rows for rows, _ in RTS_S_MIN_TABLE]
    values = [value for _, value in RTS_S_MIN_TABLE]
    assert frames == sorted(frames) and frames[0] == RTS_MIN_FRAMES
    assert values == sorted(values, reverse=True)
    assert min(values) >= RTS_S_MIN_FLOOR
    for (rows, value), (next_rows, _) in zip(
        RTS_S_MIN_TABLE, RTS_S_MIN_TABLE[1:], strict=False
    ):
        assert rts_threshold(rows) == value
        assert rts_threshold(next_rows - 1) == value  # the stricter row between rows
    assert rts_threshold(100_000) == max(values[-1], RTS_S_MIN_FLOOR)


@pytest.mark.parametrize("frames", [20, 40, 60, 100])
def test_pure_noise_stays_below_the_threshold(frames):
    rng = np.random.default_rng([11, frames])
    scores = rts_levels(rng.normal(0, 1, (frames, 20_000))).score
    assert scores.max() < rts_threshold(frames)


@pytest.mark.parametrize("frames", [40, 60, 100])
def test_whole_number_noise_stays_below_the_threshold(frames):
    # uint16 data: a median absolute deviation of whole numbers jumps between
    # few values and once scored rounded noise up to 6.1 at 100 frames.
    rng = np.random.default_rng([15, frames])
    samples = np.round(rng.normal(1000.0, 5.0, (frames, 20_000)))
    assert rts_levels(samples).score.max() < rts_threshold(frames)


def test_one_hit_per_pixel_does_not_add_candidates():
    rng = np.random.default_rng(12)
    samples = rng.normal(0, 1, (60, 5000))
    samples[30] += rng.uniform(50, 300, 5000)
    assert rts_levels(samples).score.max() < rts_threshold(60)


def test_two_hits_score_high_but_are_not_rts():
    rng = np.random.default_rng(13)
    for _ in range(20):
        x = rng.normal(0, 1, 60)
        a, b = rng.choice(np.arange(1, 59), 2, replace=False)
        if abs(a - b) < 2:
            continue
        x[[a, b]] += 200.0
        x[rng.integers(60)] += 3.0
        m = measure(x)
        assert m.kind == "none"


def test_a_ramp_is_never_rts():
    rng = np.random.default_rng(14)
    kinds = {
        measure(rng.normal(0, 1, 100) + np.linspace(0, 20, 100)).kind
        for _ in range(300)
    }
    assert "rts" not in kinds
