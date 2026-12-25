#  Copyright (C) 2026
#  Smithsonian Astrophysical Observatory, Cambridge, MA, USA
#  For conditions of distribution and use, see copyright notice in "copyright"

"""Mixture thresholds calibrated on pure Gaussian noise (cube plan P6d1).

The BIC improvement (``confidence``) of the two-state mixture on pure
noise depends on the frame count and on how coarse the data are: whole-
number noise of σ near one step scores much higher than continuous noise
(P6d1: at 100 frames the 1e-5 quantile is 13.2 at σ/q 0.5 and 1.3 for
continuous noise). So the table has a row per frame count and, in it, a
column per noise ratio σ/q (``MIXTURE_RATIOS``, q the quantization step,
inf for continuous data) holding the BIC improvements pure noise exceeds
at each rate of ``MIXTURE_NOISE_RATES``, then the largest of
``MIXTURE_NOISE_PIXELS``. Minimum occupancy 3 frames, no separation limit,
the quantization floor on (``tools/rts_calibration.py --mixture``). A
stricter occupancy, a separation limit, a dwell, or a purity limit only
removes detections, so the thresholds hold for them too.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

MIXTURE_NOISE_RATES = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6)
MIXTURE_NOISE_PIXELS = 4_000_000
# Noise ratios σ/q of the table's columns; inf is continuous noise.
MIXTURE_RATIOS = (0.5, 0.7, 1.0, 1.4, 2.0, 3.0, math.inf)
# The fewest frames a calibrated mixture threshold exists for.
MIXTURE_MIN_FRAMES = 20
# (frames, ((quantile at each rate..., largest) for each ratio)), frames increasing.
# From tools/rts_calibration.py --mixture (4 M whole-number noise pixels per
# entry, seed 2026; each quantile is the next sample up). Each value is the
# largest at its frame count or more, so a row holds until the next. -99
# stands for "noise does not fit at this rate": pixels the two-means cannot
# split (coarse noise, whose quartiles are equal, from 150 frames on) and
# BIC improvements that fall below it with many frames, where the
# separation limit does the work.
MIXTURE_BIC_QUANTILES: tuple[tuple[int, tuple[tuple[float, ...], ...]], ...] = (
    (
        20,
        (
            (-7.24, -1.13, 2.20, 8.28, 13.18, 17.52),
            (-4.00, -0.54, 4.34, 12.53, 20.95, 25.67),
            (-0.93, 4.16, 9.79, 14.44, 19.49, 24.08),
            (1.07, 6.91, 12.39, 16.89, 21.64, 24.59),
            (1.85, 7.81, 13.47, 18.28, 25.89, 30.69),
            (2.08, 8.27, 13.89, 18.96, 25.57, 29.14),
            (2.33, 8.55, 14.77, 20.32, 28.19, 32.02),
        ),
    ),
    (
        25,
        (
            (-7.24, -1.13, 2.20, 8.28, 13.18, 17.52),
            (-4.29, -1.07, 4.34, 12.53, 20.95, 25.67),
            (-1.58, 3.34, 8.62, 14.44, 19.49, 24.08),
            (-0.35, 5.44, 11.27, 16.89, 21.02, 24.59),
            (0.22, 6.41, 12.23, 17.20, 22.73, 27.67),
            (0.34, 6.62, 12.62, 18.71, 24.27, 29.14),
            (0.65, 6.90, 12.92, 18.31, 24.78, 30.13),
        ),
    ),
    (
        30,
        (
            (-7.24, -1.13, 2.20, 8.28, 13.18, 17.52),
            (-4.29, -1.07, 4.34, 12.53, 20.95, 25.67),
            (-2.22, 2.65, 7.51, 13.22, 19.49, 24.08),
            (-1.61, 4.22, 9.94, 15.74, 19.55, 23.99),
            (-1.31, 5.06, 10.99, 16.53, 22.67, 27.67),
            (-1.27, 5.17, 11.07, 16.71, 23.81, 29.14),
            (-0.90, 5.52, 11.29, 16.77, 23.22, 30.13),
        ),
    ),
    (
        40,
        (
            (-7.88, -1.13, 2.20, 8.28, 13.18, 17.52),
            (-4.70, -1.07, 4.34, 12.53, 20.95, 25.67),
            (-3.32, 1.72, 6.74, 12.17, 19.34, 24.08),
            (-3.57, 2.39, 8.07, 13.04, 18.49, 23.99),
            (-4.05, 2.51, 8.60, 13.78, 18.02, 26.88),
            (-4.31, 2.48, 8.69, 14.14, 21.13, 22.90),
            (-3.88, 2.80, 8.90, 14.48, 20.53, 24.03),
        ),
    ),
    (
        50,
        (
            (-9.14, -2.40, 2.20, 8.28, 13.18, 17.52),
            (-6.17, -1.28, 4.34, 12.53, 20.95, 25.67),
            (-4.19, 1.16, 6.27, 11.42, 19.14, 24.08),
            (-5.77, 0.50, 6.36, 11.82, 16.53, 19.18),
            (-6.73, 0.17, 6.33, 13.07, 18.02, 26.88),
            (-7.24, -0.04, 6.35, 12.35, 17.38, 21.96),
            (-6.78, 0.32, 6.76, 12.60, 17.90, 24.03),
        ),
    ),
    (
        60,
        (
            (-9.45, -2.42, 2.20, 8.28, 13.18, 17.52),
            (-6.34, -1.74, 4.34, 12.53, 20.95, 25.67),
            (-4.95, 0.66, 6.14, 11.42, 19.14, 22.76),
            (-7.71, -1.10, 4.93, 10.25, 15.87, 18.52),
            (-9.31, -2.06, 4.18, 10.30, 16.15, 21.13),
            (-10.09, -2.65, 4.07, 9.47, 15.65, 21.96),
            (-9.67, -2.14, 4.63, 10.54, 14.94, 23.66),
        ),
    ),
    (
        80,
        (
            (-13.24, -5.43, 1.98, 8.28, 13.18, 17.52),
            (-6.87, -2.70, 4.34, 12.53, 20.95, 25.67),
            (-6.80, -0.50, 5.20, 11.03, 19.14, 22.76),
            (-11.88, -4.75, 1.54, 7.45, 14.05, 17.40),
            (-14.45, -6.63, 0.27, 6.50, 12.85, 21.13),
            (-15.78, -7.63, -0.48, 6.55, 12.36, 21.96),
            (-15.54, -7.22, -0.13, 5.94, 14.35, 23.66),
        ),
    ),
    (
        100,
        (
            (-18.16, -7.15, 1.61, 8.28, 13.18, 17.52),
            (-7.14, -2.70, 4.34, 12.53, 20.95, 25.67),
            (-8.70, -1.71, 4.16, 10.27, 19.14, 22.76),
            (-16.13, -8.43, -1.56, 5.61, 13.89, 17.40),
            (-19.56, -11.15, -3.97, 2.50, 10.52, 21.13),
            (-21.45, -12.68, -4.91, 1.63, 8.03, 12.19),
            (-21.40, -12.52, -4.55, 2.44, 9.61, 12.08),
        ),
    ),
    (
        150,
        (
            (-99.00, -19.44, -6.81, 1.98, 12.24, 17.52),
            (-7.25, -2.70, 4.34, 12.53, 20.95, 25.67),
            (-14.11, -5.37, 2.47, 8.82, 14.39, 22.76),
            (-26.93, -17.85, -10.13, -3.20, 5.53, 11.72),
            (-32.65, -22.94, -14.53, -7.09, 1.12, 21.13),
            (-35.87, -25.65, -17.03, -9.28, -1.51, 1.25),
            (-36.55, -26.21, -17.24, -9.45, -1.23, 1.33),
        ),
    ),
    (
        200,
        (
            (-99.00, -32.64, -15.44, -1.57, 10.88, 11.87),
            (-7.77, -2.70, 4.34, 12.53, 20.95, 25.67),
            (-20.23, -10.11, -1.19, 5.67, 14.36, 22.76),
            (-37.93, -27.70, -18.89, -11.92, -2.72, 6.59),
            (-46.02, -34.96, -25.49, -16.72, -9.58, -7.55),
            (-50.53, -39.08, -29.27, -20.83, -14.55, -10.60),
            (-52.05, -40.49, -30.33, -21.95, -13.72, -10.85),
        ),
    ),
    (
        500,
        (
            (-99.00, -99.00, -99.00, -99.00, -99.00, -99.00),
            (-12.79, -2.70, 4.34, 12.53, 20.95, 25.67),
            (-63.17, -48.03, -34.57, -21.93, -4.79, 0.34),
            (-99.00, -92.46, -79.79, -68.41, -56.99, -44.89),
            (-99.00, -99.00, -98.78, -86.83, -79.77, -71.88),
            (-99.00, -99.00, -99.00, -98.54, -83.91, -72.24),
            (-99.00, -99.00, -99.00, -99.00, -95.90, -94.19),
        ),
    ),
    (
        1000,
        (
            (-99.00, -99.00, -99.00, -99.00, -99.00, -99.00),
            (-24.93, -8.82, 3.04, 12.53, 20.95, 25.67),
            (-99.00, -99.00, -99.00, -87.81, -76.41, -61.35),
            (-99.00, -99.00, -99.00, -99.00, -99.00, -99.00),
            (-99.00, -99.00, -99.00, -99.00, -99.00, -99.00),
            (-99.00, -99.00, -99.00, -99.00, -99.00, -99.00),
            (-99.00, -99.00, -99.00, -99.00, -99.00, -99.00),
        ),
    ),
)


def mixture_threshold(
    frames: int,
    rate: float,
    ratio: np.ndarray | float = math.inf,
    table: tuple | None = None,
) -> np.ndarray:
    """The BIC improvement pure noise exceeds at *rate* per pixel, for *frames*
    frames and noise ratios *ratio* (σ/q of each pixel; inf when continuous).

    The row for the most frames not above *frames* applies (the table never
    rises with frames, so it is the stricter one). Between two columns the
    larger of their thresholds applies, below the first column the first;
    between rates the threshold is interpolated linearly in log rate, and
    below the smallest rate the table's largest value applies. NaN below the
    table's first row.
    """
    rows = MIXTURE_BIC_QUANTILES if table is None else table
    if not rows:
        raise RuntimeError(
            "the mixture is not calibrated yet (MIXTURE_BIC_QUANTILES is empty)"
        )
    ratio = np.asarray(ratio, dtype=np.float64)
    row = None
    for count, columns in rows:
        if frames >= count:
            row = columns
    if row is None:
        return np.full(ratio.shape, np.nan)
    at_rate = _row_at_rate(row, rate)
    grid = _RATIO_GRID
    hi = np.clip(np.searchsorted(grid, ratio, side="left"), 0, grid.size - 1)
    lo = np.clip(np.searchsorted(grid, ratio, side="right") - 1, 0, grid.size - 1)
    return np.asarray(np.maximum(at_rate[lo], at_rate[hi]))


_RATIO_GRID = np.array(MIXTURE_RATIOS)


@lru_cache(maxsize=64)
def _row_at_rate(row: tuple[tuple[float, ...], ...], rate: float) -> np.ndarray:
    """A row's threshold at *rate* for each ratio (kept: pixels share it)."""
    values = np.array([_at_rate(quantiles, rate) for quantiles in row])
    values.setflags(write=False)
    return values


def _at_rate(quantiles: tuple[float, ...], rate: float) -> float:
    rates = (*MIXTURE_NOISE_RATES, 1.0 / MIXTURE_NOISE_PIXELS)
    if rate >= rates[0]:
        return quantiles[0]
    if rate <= rates[-1]:
        return quantiles[-1]
    for (r0, q0), (r1, q1) in zip(
        zip(rates, quantiles, strict=False),
        zip(rates[1:], quantiles[1:], strict=False),
        strict=False,
    ):
        if r1 <= rate <= r0:
            t = (math.log10(r0) - math.log10(rate)) / (math.log10(r0) - math.log10(r1))
            return q0 + t * (q1 - q0)
    raise AssertionError("MIXTURE_NOISE_RATES must decrease")  # pragma: no cover
