#  Copyright (C) 2026
#  Smithsonian Astrophysical Observatory, Cambridge, MA, USA
#  For conditions of distribution and use, see copyright notice in "copyright"

"""The diagnostic rows of flagged pixels, and the files they are written to."""

from __future__ import annotations

import csv
import json
from dataclasses import replace

import numpy as np
import pytest

from fits_tools.rts_search.explain import explain
from fits_tools.rts_search.mixture import MixtureFit
from fits_tools.rts_search.params import NOISE, RtsSearchParams
from fits_tools.rts_search.report import (
    DIAGNOSTIC_COLUMNS,
    diagnostic_row,
    longest_runs,
    write_diagnostics,
)


@pytest.mark.parametrize(
    "labels, runs",
    [
        ([], (0, 0)),
        ([0, 0, 0], (3, 0)),
        ([1], (0, 1)),
        ([0, 1, 1, 0, 0, 0, 1, 1, 1, 1, 0], (3, 4)),
        ([1, 1, 0, 1, 1, 1], (1, 3)),
    ],
)
def test_longest_runs(labels, runs):
    assert longest_runs(np.array(labels, int)) == runs


def planted_fit(labels, centers):
    labels = np.array(labels, np.int8)
    return MixtureFit(
        verdict=0,
        centers=centers,
        occupancy=(0.5, 0.5),
        amplitude=10.0,
        separation=4.5,
        bic_single=30.0,
        bic_two_state=12.0,
        transitions=3,
        labels=labels,
    )


def test_a_row_reads_the_dwells_and_the_levels_noise_from_the_fit():
    # Label 1 is the lower level and the minority: three frames, two in a row.
    labels = [0, 0, 0, 1, 1, 0, 0, 0, 0, 1]
    values = np.array([10, 11, 9, 0, 2, 12, 8, 10, 10, 1], np.float64)
    base = explain(values, NOISE, typical_sigma=2.0)
    expl = replace(base, mixture=planted_fit(labels, (10.0, 1.0)))
    row = diagnostic_row(4, 7, expl, values)
    assert (row["row"], row["column"]) == (4, 7)
    assert (row["minority_frames"], row["dwell_low"], row["dwell_high"]) == (3, 2, 4)
    minority, majority = values[[3, 4, 9]], np.delete(values, [3, 4, 9])
    assert row["level_sigma_ratio"] == pytest.approx(
        np.std(minority) / np.std(majority)
    )
    assert (row["separation_sigma"], row["bic_improvement"]) == (4.5, 18.0)
    # The lower level as label 0: the dwells swap.
    row = diagnostic_row(
        4, 7, replace(base, mixture=planted_fit(labels, (1.0, 10.0))), values
    )
    assert (row["dwell_low"], row["dwell_high"]) == (4, 2)
    # One frame in the minority: no spread to compare.
    one = [0] * 9 + [1]
    row = diagnostic_row(
        0, 0, replace(base, mixture=planted_fit(one, (10.0, 1.0))), values
    )
    assert row["minority_frames"] == 1 and row["level_sigma_ratio"] is None
    # No typical σ to compare with: no ratios.
    row = diagnostic_row(0, 0, replace(base, typical_sigma=0.0), values)
    assert row["sigma_ratio"] is None and row["std_ratio"] is None
    assert row["sigma_adu"] == pytest.approx(base.sigma)


def test_the_rows_are_written_with_their_parameters(tmp_path):
    values = np.random.default_rng(2).normal(0.0, 2.0, 100)
    row = diagnostic_row(4, 7, explain(values, NOISE), values)
    assert list(row) == list(DIAGNOSTIC_COLUMNS)
    path = tmp_path / "noise.csv"
    sidecar = write_diagnostics(path, [row], NOISE, 100, cube="bias")
    assert sidecar.name == "noise.params.json"
    info = json.loads(sidecar.read_text(encoding="utf-8"))
    assert RtsSearchParams.from_dict(info["params"]) == NOISE
    assert (info["frames"], info["cube"]) == (100, "bias")
    with open(path, newline="", encoding="utf-8") as handle:
        (written,) = csv.DictReader(handle)
    assert (written["row"], written["column"], written["score"]) == ("4", "7", "")
    assert float(written["sigma_adu"]) == row["sigma_adu"]
