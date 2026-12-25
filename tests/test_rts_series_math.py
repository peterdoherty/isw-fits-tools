#  Copyright (C) 2026
#  Smithsonian Astrophysical Observatory, Cambridge, MA, USA
#  For conditions of distribution and use, see copyright notice in "copyright"

"""The one-series shortcuts ``explain`` uses give the tile's and NumPy's numbers bit for bit."""

from __future__ import annotations

import numpy as np
import pytest

from fits_tools.rts_search.calibration import MIXTURE_RATIOS, mixture_threshold
from fits_tools.rts_search.mixture import noise_ratio, sorted_percentile
from fits_tools.rts_search.single_frame import rts_baseline, series_baseline
from fits_tools.rts_search.workspace import variance


def series(n: int, seed: int) -> np.ndarray:
    """Noise with excursions; whole numbers, half steps, or continuous."""
    rng = np.random.default_rng(seed)
    x = rng.normal(1000.0, (0.4, 3.0, 40.0)[seed % 3], n)
    out = rng.random(n) < 0.08
    x[out] += rng.choice([-60.0, 60.0], int(out.sum()))
    return (np.round(x), np.round(x) - 999.5, x)[seed // 3 % 3]


@pytest.mark.parametrize("n", [1, 2, 3, 7, 60, 100, 101, 300])
def test_series_match_the_tile_and_numpy(n):
    for seed in range(60):
        x = series(n, seed)
        s = np.sort(x)
        for k in (3.0, 5.0):
            fit = rts_baseline(x[:, None], k)
            assert series_baseline(s, k) == (fit.baseline[0], fit.sigma[0])
        assert variance(x) == np.var(x)
        if n > 1:
            assert variance(x, 1) == np.var(x, ddof=1)
        for q in (25, 75):
            assert float(sorted_percentile(s, q)) == np.percentile(x, q)
        assert noise_ratio(x, 1.0, s) == noise_ratio(x, 1.0) == np.std(s)


def test_a_constant_series_has_no_noise():
    assert series_baseline(np.full(100, 7.0)) == (7.0, 0.0)


def test_kept_threshold_rows_are_not_shared_with_callers():
    ratios = np.array(MIXTURE_RATIOS)
    first = mixture_threshold(100, 1e-5, ratios)
    expected = first.copy()
    first[...] = 0.0
    np.testing.assert_array_equal(mixture_threshold(100, 1e-5, ratios), expected)
