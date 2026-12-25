#  Copyright (C) 2026
#  Smithsonian Astrophysical Observatory, Cambridge, MA, USA
#  For conditions of distribution and use, see copyright notice in "copyright"

"""A search's result as an RTS catalog (cube plan P6d1).

The columns are those of isw-characterize's ``rts_bias_catalog.csv`` that
a search measures, plus ``kind``; ``write_catalog`` puts the parameters in
a JSON file beside the CSV (``<stem>.params.json``).
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import numpy as np

from .report import write_params
from .search import (
    KIND_NAMES,
    KIND_TWO_LEVEL,
    REASON_IMPURE,
    REASON_LOW_OCCUPANCY,
    REASON_LOW_SEPARATION,
    REASON_ONE_SIDED,
    REASON_PM,
    REASON_SHORT_DWELL,
    REASON_SINGLE_STATE,
    REASON_STEP,
    REASON_TOO_FEW,
    REASON_TWO_LEVEL,
    RtsSearchResult,
)

CATALOG_COLUMNS = (
    "row",
    "column",
    "is_rts",
    "kind",
    "classification_reason",
    "confidence_score",
    "switching_amplitude_adu",
    "separation_sigma",
    "transitions",
    "state_occupancy",
    "n_samples",
)
# classification_reason as the analyzer words it, where it has a word.
_REASON_WORDS = {
    REASON_TWO_LEVEL: "two_state_model",
    REASON_PM: "single_frame_pm",
    REASON_ONE_SIDED: "single_frame_one_sided",
    REASON_SINGLE_STATE: "single_state_preferred",
    REASON_LOW_SEPARATION: "single_state_preferred",
    REASON_LOW_OCCUPANCY: "insufficient_state_occupancy",
    REASON_TOO_FEW: "insufficient_samples",
    REASON_SHORT_DWELL: "short_dwell",
    REASON_IMPURE: "impure",
    REASON_STEP: "step",
}
# Reasons that mean a model was fitted and rejected the pixel.
_REJECTED = (
    REASON_SINGLE_STATE,
    REASON_LOW_SEPARATION,
    REASON_LOW_OCCUPANCY,
    REASON_SHORT_DWELL,
    REASON_IMPURE,
    REASON_STEP,
)


def catalog_rows(
    result: RtsSearchResult, *, include_rejected: bool = False
) -> list[dict[str, Any]]:
    """One row per RTS pixel (any kind), in frame order; with *include_rejected*
    also the examined pixels a model fitted and rejected."""
    wanted = result.kind != 0
    if include_rejected:
        wanted |= result.examined & np.isin(result.reason, _REJECTED)
    ys, xs = np.nonzero(wanted)
    rows = []
    for y, x in zip(ys.tolist(), xs.tolist(), strict=False):
        kind = int(result.kind[y, x])
        reason = int(result.reason[y, x])
        rows.append(
            {
                "row": y,
                "column": x,
                "is_rts": kind != 0,
                "kind": KIND_NAMES[kind],
                "classification_reason": _REASON_WORDS.get(reason, "none"),
                "confidence_score": _number(result.confidence[y, x]),
                "switching_amplitude_adu": _number(result.amplitude[y, x])
                if kind
                else None,
                "separation_sigma": _number(result.score[y, x])
                if kind == KIND_TWO_LEVEL
                else None,
                "transitions": int(result.events[y, x])
                if kind == KIND_TWO_LEVEL
                else None,
                "state_occupancy": _number(result.occupancy[y, x]),
                "n_samples": result.frames,
            }
        )
    return rows


def write_catalog(
    path: str | Path, result: RtsSearchResult, *, include_rejected: bool = False
) -> Path:
    """Write the catalog CSV at *path* and its parameters beside it; return the
    JSON file's path."""
    path = Path(path)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CATALOG_COLUMNS)
        writer.writeheader()
        for row in catalog_rows(result, include_rejected=include_rejected):
            writer.writerow({k: "" if v is None else v for k, v in row.items()})
    return write_params(path, result.params, result.frames)


def _number(value: Any) -> float | None:
    value = float(value)
    return value if math.isfinite(value) else None
