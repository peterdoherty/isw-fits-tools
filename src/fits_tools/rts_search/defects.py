#  Copyright (C) 2026
#  Smithsonian Astrophysical Observatory, Cambridge, MA, USA
#  For conditions of distribution and use, see copyright notice in "copyright"

"""Noisy-pixel classes and polarity (cube plan P6e).

With 100 frames a search shows that a pixel is temporally unstable but
rarely that it is a telegraph, so a flagged pixel gets the first class
that applies:

- **RTS**: ±A with ``min_events_each`` grouped events of each sign.
- **Erratic**: distinct levels, a two-level verdict that survives a refit
  without the ``outlier_frames`` frames farthest from the median.
- **Noisy**: clipped σ above ``noise_factor`` × the frame's median
  clipped σ (the typical σ).
- **Erratic**: any other verdict of the search, or excursions beyond
  ``excursion_k`` σ in at least 2 frames.
- **Single**: an excursion in exactly one frame.

The clipped σ is the single-frame model's noise (``rts_baseline``), so a
few excursions leave it alone. The typical σ is the median clipped σ of
``TYPICAL_ROWS`` evenly spaced rows (every row of a smaller frame), known
before the tiles are measured. An excursion is a frame beyond
``excursion_k`` × the larger of the pixel's clipped σ and the typical σ
from the median, so a quiet pixel is not flagged for what is normal noise
for most. Polarity: RTS is bipolar, Noisy
random; Erratic and Single take the sides of their excursions (both:
bipolar; one: unipolar+ or unipolar−), and without excursions the side
the mean leans to from the median (where a two-level pixel's minority
level lies).
"""

from __future__ import annotations

import math

import numpy as np

from .single_frame import series_baseline
from .workspace import variance

DEFECT_NONE = 0
DEFECT_RTS = 1
DEFECT_ERRATIC = 2
DEFECT_NOISY = 3
DEFECT_SINGLE = 4
DEFECT_NAMES = ("none", "RTS", "Erratic", "Noisy", "Single")

POLARITY_NONE = 0
POLARITY_UP = 1
POLARITY_DOWN = 2
POLARITY_BIPOLAR = 3
POLARITY_RANDOM = 4
POLARITY_NAMES = ("", "unipolar+", "unipolar−", "bipolar", "random")

# Erratic without a verdict needs excursions in this many frames.
MIN_ERRATIC_FRAMES = 2
# The typical σ is measured on this many evenly spaced rows.
TYPICAL_ROWS = 64


def typical_rows(rows: int) -> np.ndarray:
    """The rows of a frame of *rows* rows whose pixels give the typical σ."""
    return np.unique(
        np.linspace(0, rows - 1, min(rows, TYPICAL_ROWS)).round().astype(int)
    )


def pixel_measures(
    values: np.ndarray,
    k: float,
    typical: float = math.nan,
    baseline_sigma: tuple[float, float] | None = None,
) -> tuple[float, float, int, int, int]:
    """One pixel's (clipped σ, standard deviation, excursions up, excursions
    down, lean polarity) from its finite *values*: excursions lie beyond *k*
    × the larger of the clipped σ and *typical* (NaN: the clipped σ alone).
    NaN σ and no excursions when there are no values. *baseline_sigma* is
    the values' ``series_baseline`` at *k* when the caller has it."""
    v = np.asarray(values, dtype=np.float64).ravel()
    if v.size == 0:
        return math.nan, math.nan, 0, 0, POLARITY_UP
    if baseline_sigma is None:
        baseline_sigma = series_baseline(np.sort(v), k)
    baseline, sigma = baseline_sigma
    deviation = v - baseline
    beyond = np.abs(deviation) > k * excursion_sigma(sigma, typical)
    up = int(np.count_nonzero(beyond & (deviation > 0)))
    down = int(np.count_nonzero(beyond & (deviation < 0)))
    std = math.sqrt(variance(v, 1)) if v.size > 1 else math.nan
    lean = POLARITY_UP if v.sum() / v.size - baseline >= 0 else POLARITY_DOWN
    return sigma, std, up, down, lean


def excursion_sigma(sigma: np.ndarray | float, typical: float) -> np.ndarray | float:
    """The σ excursions are measured in: the larger of *sigma* and *typical*
    (NaN *typical*: *sigma*)."""
    return sigma if math.isnan(typical) else np.maximum(sigma, typical)


def drop_farthest(series: np.ndarray, count: int) -> np.ndarray | None:
    """*series* without the *count* finite frames farthest from its finite
    median (on a tie the later frame goes), in frame order; None when fewer
    than two finite frames would remain."""
    x = np.asarray(series, dtype=np.float64).ravel()
    finite = np.isfinite(x)
    if int(np.count_nonzero(finite)) - count < 2:
        return None
    if count == 0:
        return x
    distance = np.full(x.size, -1.0)
    distance[finite] = np.abs(x[finite] - np.median(x[finite]))
    order = np.argsort(distance, kind="stable")
    return np.delete(x, order[-count:])


def typical_sigma(sigma: np.ndarray) -> float:
    """The median of the finite clipped σ (NaN when there are none)."""
    s = np.asarray(sigma, dtype=np.float64)
    s = s[np.isfinite(s)]
    return float(np.median(s)) if s.size else math.nan


def assign_classes(
    defect: np.ndarray,
    kind: np.ndarray,
    levels: np.ndarray,
    sigma: np.ndarray,
    up: np.ndarray,
    down: np.ndarray,
    lean: np.ndarray,
    *,
    noise_factor: float,
    typical: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Each pixel's (class, polarity), as int8 arrays.

    *defect* is ``DEFECT_RTS`` where the ±A evidence holds (else anything
    other); *kind* the search's verdict; *levels* whether it has distinct
    levels (only where there is a verdict); *sigma* the clipped σ; *up* and *down* the excursions; *lean*
    ``POLARITY_UP`` or ``POLARITY_DOWN``. With a NaN *typical* no pixel is
    Noisy.
    """
    rts = np.asarray(defect) == DEFECT_RTS
    levels = np.asarray(levels, dtype=bool)
    up = np.asarray(up)
    down = np.asarray(down)
    excursions = up.astype(np.int64) + down
    with np.errstate(invalid="ignore"):
        high = np.asarray(sigma, dtype=np.float64) > noise_factor * typical
    # A pixel with levels has a verdict, so it is Erratic: never Noisy.
    noisy = ~rts & ~levels & high
    erratic = (
        ~rts & ~noisy & ((np.asarray(kind) != 0) | (excursions >= MIN_ERRATIC_FRAMES))
    )
    single = ~rts & ~noisy & ~erratic & (excursions == 1)
    sides = np.where(
        (up > 0) & (down > 0),
        POLARITY_BIPOLAR,
        np.where(
            up > 0, POLARITY_UP, np.where(down > 0, POLARITY_DOWN, np.asarray(lean))
        ),
    )
    out = np.zeros(rts.shape, dtype=np.int8)
    polarity = np.zeros(rts.shape, dtype=np.int8)
    out[rts], polarity[rts] = DEFECT_RTS, POLARITY_BIPOLAR
    out[erratic], polarity[erratic] = DEFECT_ERRATIC, sides[erratic]
    out[noisy], polarity[noisy] = DEFECT_NOISY, POLARITY_RANDOM
    out[single], polarity[single] = DEFECT_SINGLE, sides[single]
    return out, polarity
