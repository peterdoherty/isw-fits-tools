#  Copyright (C) 2026
#  Smithsonian Astrophysical Observatory, Cambridge, MA, USA
#  For conditions of distribution and use, see copyright notice in "copyright"

"""Every flagged pixel's diagnostics, for the noise report (cube plan P6e3).

``diagnostic_row`` turns one pixel's ``explain`` into a row of
``DIAGNOSTIC_COLUMNS``; ``write_diagnostics`` writes the rows as CSV and
the parameters beside them (``<stem>.params.json``, as ``catalog`` does).
Numbers the pixel has no value for (no fit, no verdict) are left blank.
"""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from .explain import RtsExplanation
from .params import RtsSearchParams
from .workspace import variance

DIAGNOSTIC_COLUMNS = (
    "row",
    "column",
    "class",
    "polarity",
    "kind",
    "reason",
    "score",
    "amplitude_adu",
    "events",
    "separation_sigma",
    "bic_improvement",
    "bic_threshold",
    "minority_frames",
    "dwell_low",
    "dwell_high",
    "level_sigma_ratio",
    "sigma_over_q",
    "levels_kept",
    "sigma_adu",
    "std_adu",
    "sigma_ratio",
    "std_ratio",
    "excursions_up",
    "excursions_down",
    "n_samples",
)


def longest_runs(labels: np.ndarray) -> tuple[int, int]:
    """The longest run of label 0 and of label 1 in *labels* (0 when absent)."""
    labels = np.asarray(labels).ravel()
    best = [0, 0]
    if labels.size == 0:
        return 0, 0
    edges = np.flatnonzero(labels[1:] != labels[:-1]) + 1
    starts = np.concatenate(([0], edges))
    ends = np.concatenate((edges, [labels.size]))
    for start, end in zip(starts.tolist(), ends.tolist(), strict=False):
        state = int(labels[start])
        best[state] = max(best[state], end - start)
    return best[0], best[1]


def _number(value: float) -> float | None:
    value = float(value)
    return value if math.isfinite(value) else None


def _ratio(value: float, typical: float) -> float | None:
    if not (math.isfinite(typical) and typical > 0):
        return None
    return _number(value / typical)


def diagnostic_row(
    row: int, column: int, expl: RtsExplanation, values: np.ndarray
) -> dict[str, Any]:
    """The diagnostics of pixel (*column*, *row*) from its explanation *expl*
    of the finite frames *values* (those the fit's labels describe)."""
    values = np.asarray(values, dtype=np.float64).ravel()
    fit = expl.mixture
    separation = improvement = threshold = level_ratio = None
    minority = dwell_low = dwell_high = None
    if fit is not None and fit.labels.size == values.size and values.size:
        labels = fit.labels.astype(np.int8)
        low = 0 if not fit.centers[1] < fit.centers[0] else 1  # the lower level's label
        counts = np.bincount(labels, minlength=2)
        if counts.min() > 0:
            minority = int(counts.min())
            runs = longest_runs(labels)
            dwell_low, dwell_high = runs[low], runs[1 - low]
            sigmas = [math.sqrt(variance(values[labels == state])) for state in (0, 1)]
            small, large = (0, 1) if counts[0] <= counts[1] else (1, 0)
            if counts.min() >= 2 and sigmas[large] > 0:  # one frame has no spread
                level_ratio = _number(sigmas[small] / sigmas[large])
        separation = _number(fit.separation)
        improvement = _number(fit.confidence)
        threshold = _number(expl.bic_threshold)
    verdict = expl.kind != 0
    typical = expl.typical_sigma
    return {
        "row": row,
        "column": column,
        "class": expl.defect_name,
        "polarity": expl.polarity_name,
        "kind": expl.kind_name,
        "reason": expl.reason_name,
        "score": _number(expl.score) if verdict else None,
        "amplitude_adu": _number(expl.amplitude) if verdict else None,
        "events": int(expl.events) if verdict else None,
        "separation_sigma": separation,
        "bic_improvement": improvement,
        "bic_threshold": threshold,
        "minority_frames": minority,
        "dwell_low": dwell_low,
        "dwell_high": dwell_high,
        "level_sigma_ratio": level_ratio,
        "sigma_over_q": _number(expl.noise_ratio),
        "levels_kept": bool(expl.levels),
        "sigma_adu": _number(expl.sigma),
        "std_adu": _number(expl.std),
        "sigma_ratio": _ratio(expl.sigma, typical),
        "std_ratio": _ratio(expl.std, typical),
        "excursions_up": int(expl.up),
        "excursions_down": int(expl.down),
        "n_samples": int(expl.frames),
    }


def write_params(
    path: str | Path, params: RtsSearchParams, frames: int, **extra: Any
) -> Path:
    """Write *params* (and *extra* entries) as ``<stem>.params.json`` beside
    *path*; return the JSON file's path."""
    path = Path(path)
    sidecar = path.with_name(path.stem + ".params.json")
    sidecar.write_text(
        json.dumps(
            {
                "params": json.loads(params.to_json()),
                "frames": frames,
                "describe": params.describe(),
                **extra,
            },
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )
    return sidecar


def write_diagnostics(
    path: str | Path,
    rows: Iterable[dict[str, Any]],
    params: RtsSearchParams,
    frames: int,
    **extra: Any,
) -> Path:
    """Write *rows* as CSV at *path* and the parameters beside it; return the
    JSON file's path."""
    path = Path(path)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=DIAGNOSTIC_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)  # csv writes None as a blank
    return write_params(path, params, frames, **extra)
