#  Copyright (C) 2026
#  Smithsonian Astrophysical Observatory, Cambridge, MA, USA
#  For conditions of distribution and use, see copyright notice in "copyright"

"""The two-state fit of isw-characterize's RTS analyzer 1.0.0, unchanged.

A frozen reference: ``mixture_fit`` with ``PIPELINE_1_0`` must keep giving
its numbers. Not for use outside the tests.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def two_state_fit_1_0(
    values: np.ndarray, min_occupancy: float, min_separation_sigma: float
) -> dict[str, Any]:
    """Fit a conservative two-state model and return classification metrics."""
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    n = values.size
    if n < 4:
        return {"is_rts": False, "reason": "insufficient_samples"}

    float(np.mean(values))
    var = max(float(np.var(values)), np.finfo(float).tiny)
    ll1 = -0.5 * n * (np.log(2.0 * np.pi * var) + 1.0)

    centers = np.array([np.percentile(values, 25), np.percentile(values, 75)])
    labels = np.zeros(n, dtype=np.int8)
    for _ in range(30):
        new_labels = (np.abs(values - centers[1]) < np.abs(values - centers[0])).astype(
            np.int8
        )
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        if np.any(labels == 0):
            centers[0] = np.mean(values[labels == 0])
        if np.any(labels == 1):
            centers[1] = np.mean(values[labels == 1])

    counts = np.bincount(labels, minlength=2)
    if np.any(counts < max(2, int(np.ceil(min_occupancy * n)))):
        return {"is_rts": False, "reason": "insufficient_state_occupancy"}
    variances = np.array(
        [
            max(float(np.var(values[labels == state])), np.finfo(float).tiny)
            for state in (0, 1)
        ]
    )
    weights = counts / n
    ll2 = float(
        np.sum(
            [
                -0.5 * counts[state] * (np.log(2.0 * np.pi * variances[state]) + 1.0)
                + counts[state] * np.log(weights[state])
                for state in (0, 1)
            ]
        )
    )
    bic1 = 2.0 * np.log(n) - 2.0 * ll1
    bic2 = 5.0 * np.log(n) - 2.0 * ll2
    pooled_sigma = float(np.sqrt(np.average(variances, weights=counts)))
    amplitude = float(abs(centers[1] - centers[0]))
    separation_sigma = amplitude / max(pooled_sigma, np.finfo(float).tiny)
    is_rts = bool((bic1 - bic2) > 10.0 and separation_sigma >= min_separation_sigma)
    return {
        "is_rts": is_rts,
        "reason": "two_state_model" if is_rts else "single_state_preferred",
        "state_centers_adu": [float(centers[0]), float(centers[1])],
        "state_occupancy": [float(weights[0]), float(weights[1])],
        "switching_amplitude_adu": amplitude,
        "separation_sigma": separation_sigma,
        "bic_single": float(bic1),
        "bic_two_state": float(bic2),
        "labels": labels,
    }
