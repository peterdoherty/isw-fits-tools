#  Copyright (C) 2026
#  Smithsonian Astrophysical Observatory, Cambridge, MA, USA
#  For conditions of distribution and use, see copyright notice in "copyright"

"""The shared RTS search (cube plan P6d1): parameters, the mixture, the search,
sweeps, catalogs, and calibration."""

from __future__ import annotations

import ast
import json
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from rts_pipeline_1_0 import two_state_fit_1_0

from fits_tools.rts_search import calibration
from fits_tools.rts_search.catalog import CATALOG_COLUMNS, catalog_rows, write_catalog
from fits_tools.rts_search.mixture import (
    MIX_IMPURE,
    MIX_LOW_OCCUPANCY,
    MIX_LOW_SEPARATION,
    MIX_RTS,
    MIX_SHORT_DWELL,
    MIX_SINGLE_STATE,
    MIX_TOO_FEW,
    min_state_count,
    mixture_fit,
    mixture_tile,
    noise_ratio,
    sorted_percentile,
)
from fits_tools.rts_search.params import (
    COMBINED,
    INSPECT_P6B3,
    PIPELINE_1_0,
    PRESETS,
    SEARCH_VERSION,
    RtsSearchParams,
    inspect_params,
)
from fits_tools.rts_search.search import (
    KIND_NONE,
    KIND_ONE_SIDED,
    KIND_PM,
    KIND_TWO_LEVEL,
    REASON_NOT_EXAMINED,
    REASON_PM,
    REASON_SHORT_DWELL,
    REASON_TWO_LEVEL,
    SearchCancelled,
    plan_tiles,
    search,
    sweep,
    working_bytes_needed,
)
from fits_tools.rts_search.split import RtsSettings

# A small calibration table for tests that do not need the real one: one row
# at 20 frames, thresholds 8 (coarse) to 4 (continuous) at every rate.
FAKE_TABLE = ((20, tuple((t,) * 6 for t in (8.0, 8.0, 8.0, 6.0, 5.0, 4.0, 4.0))),)


@pytest.fixture
def calibrated(monkeypatch):
    monkeypatch.setattr(calibration, "MIXTURE_BIC_QUANTILES", FAKE_TABLE)


# ---------------------------------------------------------------------------
# A synthetic stack with known pixels
# ---------------------------------------------------------------------------

FRAMES, NY, NX = 100, 12, 16
FAST = (3, 2)  # fast two-level: high in random frames, 30%, +15 ADU
ISOLATED = (5, 4)  # high only in isolated single frames (every 5th), +15 ADU
PM = (9, 6)  # ±A: +18 / -18 in a few single frames
STEP = (12, 9)  # one step of +20 ADU halfway
SLOW = (7, 10)  # slow two-level: runs of 10 frames, +12 ADU


def stack(seed: int = 4, sigma: float = 2.0, dtype=np.uint16) -> np.ndarray:
    rng = np.random.default_rng(seed)
    data = 1000.0 + rng.normal(0.0, sigma, (FRAMES, NY, NX))
    data += np.linspace(0, 6, FRAMES)[:, None, None]  # a drifting level
    data[:, FAST[1], FAST[0]] += 15.0 * (rng.random(FRAMES) < 0.3)
    data[::5, ISOLATED[1], ISOLATED[0]] += 15.0
    events = np.zeros(FRAMES)
    events[[7, 30, 55, 80]] = 18.0
    events[[15, 44, 71]] = -18.0
    data[:, PM[1], PM[0]] += events
    data[FRAMES // 2 :, STEP[1], STEP[0]] += 20.0
    data[:, SLOW[1], SLOW[0]] += 12.0 * ((np.arange(FRAMES) // 10) % 2)
    return np.round(data).astype(dtype)


def kinds(result) -> dict[tuple[int, int], int]:
    ys, xs = np.nonzero(result.kind)
    return {
        (int(x), int(y)): int(result.kind[y, x]) for y, x in zip(ys, xs, strict=False)
    }


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------


def test_the_defaults_are_combined_and_the_presets_reproduce_the_methods():
    assert RtsSearchParams() == COMBINED
    assert (
        COMBINED.screen,
        COMBINED.two_level,
        COMBINED.thresholds,
        COMBINED.min_dwell,
        COMBINED.min_state_frames,
        COMBINED.single_frame,
        COMBINED.quantization_floor,
    ) == ("none", "mixture", "calibrated", 1, 3, True, True)
    assert (
        PIPELINE_1_0.screen,
        PIPELINE_1_0.variance_factor,
        PIPELINE_1_0.level,
        PIPELINE_1_0.thresholds,
        PIPELINE_1_0.bic_min,
        PIPELINE_1_0.min_separation_sigma,
        PIPELINE_1_0.min_state_fraction,
        PIPELINE_1_0.single_frame,
        PIPELINE_1_0.quantization_floor,
        PIPELINE_1_0.float32_samples,
    ) == (
        "variance",
        5.0,
        "master_and_frame",
        "fixed",
        10.0,
        3.0,
        0.05,
        False,
        False,
        True,
    )
    assert (
        INSPECT_P6B3.two_level,
        INSPECT_P6B3.min_dwell,
        INSPECT_P6B3.purity_max_sigma,
    ) == ("split", 2, 1.5)
    assert set(PRESETS) == {"COMBINED", "PIPELINE_1_0", "INSPECT_P6B3", "NOISE"}


@pytest.mark.parametrize(
    "field, value",
    [
        ("screen", "all"),
        ("level", "bias"),
        ("two_level", "gmm"),
        ("thresholds", "auto"),
        ("variance_factor", 1.0),
        ("variance_factor", -2.0),
        ("screen_excursion_k", 2.0),
        ("excursion_k", 25.0),
        ("false_alarm_rate", 0.5),
        ("false_alarm_rate", 1e-9),
        ("bic_min", -1.0),
        ("min_separation_sigma", -0.1),
        ("min_state_fraction", 0.5),
        ("min_state_frames", 1),
        ("min_dwell", 0),
        ("min_group", 1),
        ("s_min", 2.0),
        ("purity_max_sigma", 0.1),
        ("bic_min", math.nan),
    ],
)
def test_bad_values_are_refused(field, value):
    with pytest.raises(ValueError, match=field):
        replace(COMBINED, **{field: value})


@pytest.mark.parametrize(
    "field, value",
    [
        ("single_frame", 1),
        ("one_sided", "yes"),
        ("float32_samples", None),
        ("quantization_floor", 0),
        ("min_dwell", 2.0),
        ("min_group", True),
    ],
)
def test_wrong_types_are_refused(field, value):
    with pytest.raises(TypeError, match=field):
        replace(COMBINED, **{field: value})


def test_combinations_the_calibration_does_not_cover_are_refused():
    with pytest.raises(ValueError, match="min_state_frames of 3"):
        replace(COMBINED, min_state_frames=2)
    with pytest.raises(ValueError, match="quantization floor"):
        replace(COMBINED, quantization_floor=False)
    with pytest.raises(ValueError, match="need s_min"):
        replace(INSPECT_P6B3, thresholds="fixed")
    # Fixed thresholds have no such limits.
    replace(COMBINED, thresholds="fixed", min_state_frames=2, quantization_floor=False)


def test_json_round_trip_and_header_cards():
    params = replace(PIPELINE_1_0, variance_factor=3.0)
    text = params.to_json()
    assert json.loads(text)["version"] == SEARCH_VERSION
    assert RtsSearchParams.from_json(text) == params
    assert RtsSearchParams.from_dict({"screen": "variance"}) == replace(
        COMBINED, screen="variance"
    )
    cards = params.header_cards()
    assert cards[0][:2] == ("RTSSRCHV", SEARCH_VERSION)
    assert (
        cards[1][0] == "RTSPARAM" and RtsSearchParams.from_json(cards[1][1]) == params
    )


def test_json_refuses_unknown_fields_and_newer_versions():
    with pytest.raises(ValueError, match="unknown RTS search parameters? colour"):
        RtsSearchParams.from_dict({"colour": "red"})
    with pytest.raises(ValueError, match="search version"):
        RtsSearchParams.from_dict({"version": SEARCH_VERSION + 1})
    with pytest.raises(ValueError, match="JSON object"):
        RtsSearchParams.from_json("[1, 2]")


def test_describe_names_presets_and_differences():
    assert (
        COMBINED.describe() == "COMBINED" and PIPELINE_1_0.describe() == "PIPELINE_1_0"
    )
    assert replace(COMBINED, min_dwell=2).describe() == "COMBINED with min_dwell=2"


def test_inspect_params_carry_the_settings():
    assert inspect_params(RtsSettings()) == INSPECT_P6B3
    params = inspect_params(
        RtsSettings(s_min=6.0, spike_k=4.0, purity=2.0), level=False
    )
    assert (
        params.thresholds,
        params.s_min,
        params.excursion_k,
        params.purity_max_sigma,
        params.level,
    ) == ("fixed", 6.0, 4.0, 2.0, "none")
    assert params.rts_settings == RtsSettings(s_min=6.0, spike_k=4.0, purity=2.0)


def test_the_package_imports_only_numpy_scipy_and_the_standard_library():
    root = Path(__file__).resolve().parents[1] / "src" / "fits_tools" / "rts_search"
    allowed = {"numpy", "scipy", "__future__"}
    for path in root.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                if node.level:  # relative: within the package
                    continue
                names = [node.module or ""]
            else:
                continue
            for name in names:
                top = name.split(".")[0]
                assert top in allowed or top in sys.stdlib_module_names, (
                    path.name,
                    name,
                )


# ---------------------------------------------------------------------------
# The mixture
# ---------------------------------------------------------------------------


def series_cases(seed: int = 0) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    cases = []
    for n in (4, 5, 12, 30, 100, 333):
        cases.append(rng.normal(0, 2, n))
        cases.append(np.round(rng.normal(0, 1.3, n)))
        cases.append(rng.normal(0, 2, n) + 12 * (rng.random(n) < 0.3))
        cases.append(np.round(rng.normal(0, 2, n) + 9 * (rng.random(n) < 0.08)))
        cases.append(rng.standard_t(2, n) * 3)
    cases += [
        np.zeros(50),
        np.array([1.0, 1.0, 1.0]),
        np.array([0, 0, 0, 0, 1.0] * 10),
        np.array([5.0, np.nan, 5.0, 25.0, 25.0, 5.0, 25.0, np.inf, 5.0, 25.0] * 6),
        np.r_[np.zeros(97), [40.0, 41.0, 39.0]],
        np.arange(60.0),
    ]
    return cases


def test_mixture_fit_equals_the_pipelines_two_state_fit():
    for values in series_cases():
        ours = mixture_fit(
            values,
            bic_min=10.0,
            min_separation_sigma=3.0,
            min_state_frames=2,
            min_state_fraction=0.05,
        )
        theirs = two_state_fit_1_0(values, 0.05, 3.0)
        assert ours.is_rts == theirs["is_rts"]
        if theirs["reason"] == "insufficient_samples":
            assert ours.verdict == MIX_TOO_FEW
        elif theirs["reason"] == "insufficient_state_occupancy":
            assert ours.verdict == MIX_LOW_OCCUPANCY
        else:
            assert ours.verdict in (MIX_RTS, MIX_SINGLE_STATE, MIX_LOW_SEPARATION)
            assert ours.amplitude == theirs["switching_amplitude_adu"]
            assert ours.separation == theirs["separation_sigma"]
            assert ours.confidence == theirs["bic_single"] - theirs["bic_two_state"]
            assert list(ours.occupancy) == theirs["state_occupancy"]


def test_sorted_percentile_is_numpys_bit_for_bit():
    rng = np.random.default_rng(3)
    for n in (4, 5, 7, 20, 100, 101, 333):
        x = rng.normal(0, 1, (n, 300)) * 10 ** rng.uniform(
            -3, 6, (1, 300)
        ) + rng.normal(0, 1e4, (1, 300))
        s = np.sort(x, axis=0)
        for q in (25, 75):
            expected = [np.percentile(x[:, c], q) for c in range(300)]
            assert np.array_equal(sorted_percentile(s, q), expected)


def tile_columns(seed: int = 1, n: int = 100, pixels: int = 3000) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = np.round(rng.normal(0, rng.choice([0.6, 1.0, 1.85, 3.0], pixels), (n, pixels)))
    two = rng.random(pixels) < 0.3
    x[:, two] += rng.choice([4, 8, 15], two.sum()) * (rng.random((n, two.sum())) < 0.3)
    k = min(500, pixels // 4)
    x[:, :k] = rng.normal(0, 2, (n, k)) + 6 * (rng.random((n, k)) < 0.2)  # continuous
    x[3, 10] = np.nan  # non-finite samples go one by one
    x[9, 11] = np.inf
    x[:, 12] = 7.0  # constant
    return np.asfortranarray(x)


@pytest.mark.parametrize(
    "options",
    [
        {
            "bic_min": 10.0,
            "min_separation_sigma": 3.0,
            "min_state_frames": 2,
            "min_state_fraction": 0.05,
        },
        {
            "bic_min": 4.0,
            "min_separation_sigma": 0.0,
            "min_state_frames": 3,
            "quantization_floor": True,
        },
        {
            "bic_min": 6.0,
            "min_separation_sigma": 2.0,
            "min_state_frames": 3,
            "quantization_floor": True,
            "quantum": 1.0,
            "min_dwell": 2,
            "purity": 1.5,
        },
    ],
)
def test_mixture_tile_equals_mixture_fit_column_by_column(options):
    x = tile_columns()
    tile = mixture_tile(x, **options)
    for c in range(x.shape[1]):
        fit = mixture_fit(x[:, c], **options)
        assert tile.verdict[c] == fit.verdict, c
        if fit.verdict in (MIX_RTS, MIX_SINGLE_STATE, MIX_LOW_SEPARATION):
            assert tile.separation[c] == pytest.approx(fit.separation, rel=1e-9)
            assert tile.confidence[c] == pytest.approx(
                fit.confidence, rel=1e-9, abs=1e-9
            )
            assert tile.amplitude[c] == pytest.approx(fit.amplitude, rel=1e-12)
        assert tile.transitions[c] == fit.transitions
    assert {MIX_RTS, MIX_SINGLE_STATE, MIX_LOW_OCCUPANCY} <= set(tile.verdict.tolist())


def test_pixels_at_the_threshold_get_the_scalar_verdict():
    x = tile_columns(seed=5, pixels=400)
    exact = mixture_tile(x, bic_min=1e9, min_separation_sigma=0.0, min_state_frames=3)
    finite = np.isfinite(exact.confidence)
    # Thresholds exactly at, and a hair either side of, some pixels' values.
    for c in np.flatnonzero(finite)[:40]:
        for nudge in (0.0, 1e-12, -1e-12):
            limit = float(exact.confidence[c]) * (1 + nudge)
            tile = mixture_tile(
                x[:, [c]], bic_min=limit, min_separation_sigma=0.0, min_state_frames=3
            )
            fit = mixture_fit(
                x[:, c], bic_min=limit, min_separation_sigma=0.0, min_state_frames=3
            )
            assert tile.verdict[0] == fit.verdict


def test_min_state_count_rounds_the_fraction_up():
    assert min_state_count(333, 2, 0.05) == 17  # 16.65
    assert min_state_count(100, 2, 0.05) == 5
    assert min_state_count(30, 3, 0.05) == 3
    assert min_state_count(100, 2, 0.0) == 2


def test_a_sample_a_hair_from_the_midpoint_is_refitted(monkeypatch):
    import fits_tools.rts_search.mixture as module

    calls = []
    original = module.mixture_fit
    monkeypatch.setattr(
        module,
        "mixture_fit",
        lambda values, **k: (calls.append(1), original(values, **k))[1],
    )
    # 50 zeros, 50 tens, and one sample just above the first midpoint, 5.
    column = np.r_[np.zeros(50), np.full(50, 10.0), [5.0 + 1e-12]]
    plain = np.r_[np.zeros(50), np.full(50, 10.0), [3.0]]
    options = {"bic_min": 5.0, "min_separation_sigma": 0.0, "min_state_frames": 3}
    mixture_tile(np.asfortranarray(plain[:, None]), **options)
    assert calls == []
    tile = mixture_tile(np.asfortranarray(column[:, None]), **options)
    assert calls == [1] and tile.verdict[0] == original(column, **options).verdict


def test_dwell_and_purity_limits():
    rng = np.random.default_rng(2)
    isolated = rng.normal(0, 1, 100)
    isolated[::5] += 12.0
    options = {"bic_min": 5.0, "min_separation_sigma": 3.0, "min_state_frames": 3}
    assert mixture_fit(isolated, **options).is_rts
    assert mixture_fit(isolated, min_dwell=2, **options).verdict == MIX_SHORT_DWELL
    random_sizes = rng.normal(0, 1, 100)
    random_sizes[::4] += rng.uniform(8, 40, 25)
    assert mixture_fit(random_sizes, **options).is_rts
    assert mixture_fit(random_sizes, purity=1.5, **options).verdict == MIX_IMPURE


def test_the_quantization_floor_stops_quiet_noise_passing():
    rng = np.random.default_rng(1)
    x = np.asfortranarray(np.round(rng.normal(0, 0.5, (100, 20000))))
    options = {"bic_min": 10.0, "min_separation_sigma": 3.0, "min_state_frames": 3}
    without = mixture_tile(x, **options)
    with_floor = mixture_tile(x, quantization_floor=True, quantum=1.0, **options)
    assert np.count_nonzero(without.verdict == MIX_RTS) > 100  # the analyzer's weakness
    assert np.count_nonzero(with_floor.verdict == MIX_RTS) == 0


def test_a_threshold_function_gets_counts_and_ratios():
    x = tile_columns(seed=2, pixels=200)
    seen = []

    def threshold(n, ratio):
        seen.append((n, np.asarray(ratio).copy()))
        return np.where(np.asarray(ratio) < 2.0, np.nan, 5.0)  # NaN: too few frames

    tile = mixture_tile(
        x,
        bic_min=threshold,
        min_separation_sigma=0.0,
        min_state_frames=3,
        quantization_floor=True,
        quantum=1.0,
    )
    assert seen[0][0] == 100 and seen[0][1].shape == (198,)  # the finite columns
    ratio = np.array(
        [noise_ratio(x[:, c][np.isfinite(x[:, c])], 1.0) for c in range(200)]
    )
    assert (
        tile.verdict[(ratio < 2.0) & np.isfinite(x).all(axis=0)] == MIX_TOO_FEW
    ).all()
    assert noise_ratio(np.array([3.0, 3.0])) == math.inf
    assert noise_ratio(np.array([0.0, 2.0, 4.0])) == pytest.approx(math.sqrt(8 / 3) / 2)


# ---------------------------------------------------------------------------
# The search
# ---------------------------------------------------------------------------


def test_combined_finds_each_kind(calibrated):
    result = search(stack(), COMBINED)
    found = kinds(result)
    assert found.get(FAST) == KIND_TWO_LEVEL and found.get(ISOLATED) == KIND_TWO_LEVEL
    assert found.get(SLOW) == KIND_TWO_LEVEL and found.get(PM) == KIND_PM
    assert result.examined.all() and result.frames == FRAMES
    assert result.reason[FAST[1], FAST[0]] == REASON_TWO_LEVEL
    assert result.reason[PM[1], PM[0]] == REASON_PM
    assert np.isfinite(result.confidence[FAST[1], FAST[0]])
    assert result.score[FAST[1], FAST[0]] > 3.0 and result.events[FAST[1], FAST[0]] > 10
    assert len(found) <= 6  # the injected pixels, and at most one noise pixel


def test_inspect_preset_misses_the_fast_and_isolated_pixels():
    result = search(stack(), INSPECT_P6B3)
    found = kinds(result)
    assert found.get(SLOW) == KIND_TWO_LEVEL and found.get(PM) == KIND_PM
    assert ISOLATED not in found  # its high state lasts one frame


def test_a_dwell_of_two_rejects_isolated_highs(calibrated):
    result = search(stack(), replace(COMBINED, min_dwell=2))
    assert ISOLATED not in kinds(result)
    assert result.reason[ISOLATED[1], ISOLATED[0]] == REASON_SHORT_DWELL


def test_models_can_be_turned_off(calibrated):
    found = kinds(search(stack(), replace(COMBINED, single_frame=False)))
    assert PM not in found and found.get(FAST) == KIND_TWO_LEVEL
    data = stack().astype(np.float64)
    data[3, PM[1], PM[0]] = np.nan  # non-finite pixels go one by one: still off
    assert PM not in kinds(search(data, replace(COMBINED, single_frame=False)))
    found = kinds(search(stack(), replace(COMBINED, two_level="off")))
    assert set(found.values()) <= {KIND_PM, KIND_ONE_SIDED} and found.get(PM) == KIND_PM


def test_one_sided_and_group_size():
    data = stack()
    data[[10, 40, 60, 90], 1, 1] += 25  # one-sided: four up of one size
    found = kinds(search(data, INSPECT_P6B3))
    assert found.get((1, 1)) == KIND_ONE_SIDED
    assert (1, 1) not in kinds(search(data, replace(INSPECT_P6B3, one_sided=False)))
    # Seven events are too few for ±A at a group of 8; its four ups still read one-sided.
    assert (
        kinds(search(data, replace(INSPECT_P6B3, min_group=8))).get(PM)
        == KIND_ONE_SIDED
    )


def test_the_variance_screen_examines_only_noisy_pixels(calibrated):
    params = replace(
        COMBINED, screen="variance", variance_factor=5.0, single_frame=False
    )
    result = search(stack(), params)
    assert result.examined[FAST[1], FAST[0]] and result.examined[SLOW[1], SLOW[0]]
    assert result.examined.sum() < 10
    assert (result.reason[~result.examined] == REASON_NOT_EXAMINED).all()
    assert (result.kind[~result.examined] == KIND_NONE).all()
    # A given RMS map decides instead.
    rms = np.ones((NY, NX))
    rms[0, 0] = 100.0
    screened = search(stack(), params, rms_map=rms)
    assert screened.examined.sum() == 1 and screened.examined[0, 0]


def test_the_excursion_screen_adds_single_frame_pixels(calibrated):
    params = replace(COMBINED, screen="variance", variance_factor=50.0)
    assert not search(stack(), params).examined[PM[1], PM[0]]
    either = search(stack(), replace(params, screen="variance_or_excursion"))
    assert either.examined[PM[1], PM[0]] and kinds(either).get(PM) == KIND_PM


def test_levels(calibrated):
    data = stack().astype(np.float64)
    data += (np.arange(FRAMES) % 2)[
        :, None, None
    ] * 50.0  # a large frame-to-frame level
    assert kinds(search(data, COMBINED)) == kinds(search(stack(), COMBINED))
    offsets = np.median(data.reshape(FRAMES, -1), axis=1)
    assert kinds(search(data, COMBINED, offsets=offsets)) == kinds(
        search(data, COMBINED)
    )
    with pytest.raises(ValueError, match="frame offsets"):
        search(data, COMBINED, offsets=offsets[:-1])
    unlevelled = search(data, replace(COMBINED, level="none"))
    assert unlevelled.count() > 50  # every pixel follows the level
    master = data.mean(axis=0)
    params = replace(COMBINED, level="master_and_frame")
    assert search(data, params, master=master).count(KIND_TWO_LEVEL) >= 3
    with pytest.raises(ValueError, match="master bias"):
        search(data, params)
    with pytest.raises(ValueError, match="master bias is"):
        search(data, params, master=master[:-1])


def test_ranges_readers_and_tiles(calibrated):
    data = stack()

    class Source:
        shape = data.shape
        reads = 0

        def read(self, zs, ys, xs):
            Source.reads += 1
            return data[zs, ys, xs]

    whole = search(data, COMBINED)
    tiled = search(Source(), COMBINED, tile=(3, 5), workers=2)
    for name in ("kind", "reason", "score", "amplitude", "events", "examined"):
        assert np.array_equal(getattr(whole, name), getattr(tiled, name)), name
    assert Source.reads == FRAMES + 4 * 4  # the frame medians, then each tile once
    part = search(data, COMBINED, z_range=slice(0, 60))
    assert part.frames == 60
    with pytest.raises(ValueError, match="two frames"):
        search(data, COMBINED, z_range=slice(5, 6))
    with pytest.raises(ValueError, match="3-D"):
        search(data[0], COMBINED)


def test_float32_samples_round_the_samples(monkeypatch):
    import fits_tools.rts_search.search as module

    seen = []
    original = module._run_tile
    monkeypatch.setattr(
        module,
        "_run_tile",
        lambda flat, *a, **k: (seen.append(flat.copy()), original(flat, *a, **k))[1],
    )
    data = stack().astype(np.float64) + 0.1234567891
    params = replace(PIPELINE_1_0, screen="none")
    search(data, params, master=np.zeros((NY, NX)))
    assert np.array_equal(seen[0], seen[0].astype(np.float32).astype(np.float64))
    seen.clear()
    search(data, replace(params, float32_samples=False), master=np.zeros((NY, NX)))
    assert not np.array_equal(seen[0], seen[0].astype(np.float32).astype(np.float64))


def test_the_samples_each_level_gives(monkeypatch):
    import fits_tools.rts_search.search as module

    seen = []
    original = module._run_tile
    monkeypatch.setattr(
        module,
        "_run_tile",
        lambda flat, *a, **k: (seen.append(flat.copy()), original(flat, *a, **k))[1],
    )
    data = stack().astype(np.float64)
    data[5, 2, 3] = np.nan  # the frame's level is the median of its finite pixels
    master = np.random.default_rng(8).normal(0, 300, (NY, NX))
    flat = data.reshape(FRAMES, -1)
    params = replace(COMBINED, thresholds="fixed", single_frame=False)
    search(data, replace(params, level="master_and_frame"), master=master)
    residual = flat - master.ravel()
    expected = residual - np.nanmedian(residual, axis=1)[:, None]
    assert np.allclose(seen[-1], expected, rtol=0, atol=1e-9, equal_nan=True)
    search(data, params)
    assert np.allclose(
        seen[-1],
        flat - np.nanmedian(flat, axis=1)[:, None],
        rtol=0,
        atol=1e-9,
        equal_nan=True,
    )
    search(data, replace(params, level="none"))
    assert np.array_equal(seen[-1], flat, equal_nan=True)


def test_whole_number_frames_set_the_quantum(monkeypatch):
    import fits_tools.rts_search.search as module

    quanta, ratios = [], []
    original_tile = module.mixture_tile
    monkeypatch.setattr(
        module,
        "mixture_tile",
        lambda sub, **k: (quanta.append(k["quantum"]), original_tile(sub, **k))[1],
    )
    monkeypatch.setattr(
        module,
        "mixture_threshold",
        lambda frames, rate, ratio: (
            ratios.append(np.asarray(ratio).copy()),
            np.full(np.shape(ratio), 6.0),
        )[1],
    )
    params = replace(COMBINED, single_frame=False)
    search(stack(sigma=2.0), params)
    assert quanta == [1.0]
    assert np.median(ratios[0]) == pytest.approx(2.0, rel=0.1)  # σ / 1 ADU
    search(stack(sigma=2.0).astype(np.float64) + 0.25, params)
    assert quanta[-1] is None


def test_non_finite_samples(calibrated):
    data = stack().astype(np.float64)
    data[[3, 50], FAST[1], FAST[0]] = np.nan
    data[7, PM[1], PM[0]] = np.inf  # not an event frame
    found = kinds(search(data, COMBINED))
    assert found.get(FAST) == KIND_TWO_LEVEL and found.get(PM) == KIND_PM


def test_cancel_progress_and_memory(calibrated):
    calls = []
    search(stack(), COMBINED, tile=(4, NX), progress=lambda d, t: calls.append((d, t)))
    assert calls == [(64, 192), (128, 192), (192, 192)]
    checks = []

    def cancel():
        checks.append(1)
        return len(checks) > FRAMES + 1

    with pytest.raises(SearchCancelled):
        search(stack(), COMBINED, tile=(4, NX), should_cancel=cancel)
    with pytest.raises(MemoryError, match="working budget"):
        search(stack(), COMBINED, working_bytes=1000)
    rows, columns, _ = plan_tiles((2048, 2048), 100, 256 * 2**20, workers=4, runs=2)
    assert (
        working_bytes_needed((2048, 2048), 100, 256 * 2**20, 4, runs=2) <= 256 * 2**20
    )
    single = plan_tiles((2048, 2048), 100, 256 * 2**20, workers=4)
    assert single[0] * single[1] > rows * columns  # two runs: smaller tiles


# ---------------------------------------------------------------------------
# Sweeps
# ---------------------------------------------------------------------------


def test_a_sweep_equals_separate_searches(calibrated):
    data = stack()
    base = replace(COMBINED, screen="variance", single_frame=False)
    factors = (20.0, 5.0, 2.0)
    result = sweep(data, base, [{"variance_factor": f} for f in factors], tile=(4, 8))
    assert len(result.results) == 3
    for run, factor in zip(result.results, factors, strict=False):
        alone = search(data, replace(base, variance_factor=factor))
        assert np.array_equal(run.kind, alone.kind) and np.array_equal(
            run.examined, alone.examined
        )
    assert result.counts == tuple(r.count() for r in result.results)
    assert result.counts[0] <= result.counts[1] <= result.counts[2]
    assert sum(result.added) == int(result.union.sum())
    assert result.added[0] == result.counts[0]
    bit0 = (result.found & np.uint64(1)) != 0
    assert np.array_equal(bit0, result.results[0].kind != 0)
    assert (
        result.votes().max() <= 3 and (result.votes() > 0).sum() == result.union.sum()
    )


def test_sweeps_read_each_tile_once_and_check_their_runs(calibrated):
    data = stack()
    reads = []

    class Source:
        shape = data.shape

        def read(self, zs, ys, xs):
            reads.append((zs, ys, xs))
            return data[zs, ys, xs]

    sweep(Source(), COMBINED, [COMBINED, replace(COMBINED, min_dwell=2)], tile=(NY, NX))
    assert len(reads) == FRAMES + 1
    with pytest.raises(ValueError, match="level"):
        sweep(data, COMBINED, [{"level": "none"}, {}])
    with pytest.raises(ValueError, match="at least one"):
        sweep(data, COMBINED, [])
    with pytest.raises(ValueError, match="64"):
        sweep(data, COMBINED, [{}] * 65)


# ---------------------------------------------------------------------------
# Catalogs
# ---------------------------------------------------------------------------


def test_catalog_rows_and_files_round_trip(calibrated, tmp_path):
    result = search(stack(), COMBINED)
    rows = catalog_rows(result)
    assert len(rows) == result.count()
    by_pixel = {(r["column"], r["row"]): r for r in rows}
    fast = by_pixel[FAST]
    assert (fast["is_rts"], fast["kind"], fast["classification_reason"]) == (
        True,
        "two-level",
        "two_state_model",
    )
    assert fast["separation_sigma"] == pytest.approx(result.score[FAST[1], FAST[0]])
    assert by_pixel[PM]["classification_reason"] == "single_frame_pm"
    assert by_pixel[PM]["separation_sigma"] is None
    rejected = catalog_rows(result, include_rejected=True)
    assert len(rejected) > len(rows)
    sidecar = write_catalog(tmp_path / "rts.csv", result, include_rejected=True)
    assert sidecar.name == "rts.params.json"
    info = json.loads(sidecar.read_text())
    assert (
        RtsSearchParams.from_dict(info["params"]) == COMBINED
        and info["frames"] == FRAMES
    )
    header = (tmp_path / "rts.csv").read_text().splitlines()[0].split(",")
    assert tuple(header) == CATALOG_COLUMNS


# ---------------------------------------------------------------------------
# Calibration lookups
# ---------------------------------------------------------------------------

TABLE = (
    (20, ((10.0, 8.0, 6.0, 4.0, 2.0, 1.0),) * 6 + ((5.0, 4.0, 3.0, 2.0, 1.0, 0.5),)),
    (
        50,
        (
            (9.0,) * 6,
            (3.0,) * 6,
            (7.0,) * 6,
            (2.0,) * 6,
            (2.0,) * 6,
            (2.0,) * 6,
            (1.0,) * 6,
        ),
    ),
)


def test_mixture_threshold_lookups():
    lookup = calibration.mixture_threshold
    assert np.isnan(lookup(19, 1e-3, 1.0, TABLE))
    assert lookup(20, 1e-2, math.inf, TABLE) == 5.0
    assert lookup(30, 1e-3, math.inf, TABLE) == 4.0
    assert lookup(30, math.sqrt(1e-3 * 1e-4), math.inf, TABLE) == pytest.approx(3.5)
    assert lookup(30, 1e-9, math.inf, TABLE) == 0.5  # beyond the rates: the largest
    assert lookup(30, 0.5, math.inf, TABLE) == 5.0
    # Between columns the larger neighbour; below the first column the first.
    ratios = np.array([0.1, 0.5, 0.6, 0.7, 0.85, 1.2, 50.0, math.inf])
    assert lookup(60, 1e-3, ratios, TABLE).tolist() == [
        9.0,
        9.0,
        9.0,
        3.0,
        7.0,
        7.0,
        2.0,
        1.0,
    ]
    with pytest.raises(RuntimeError, match="not calibrated"):
        lookup(30, 1e-3, 1.0, ())


@pytest.mark.skipif(not calibration.MIXTURE_BIC_QUANTILES, reason="not calibrated")
@pytest.mark.parametrize(
    "frames, sigma", [(100, 0.5), (100, 1.0), (100, 1.85), (100, math.inf), (1000, 1.0)]
)
def test_combined_keeps_to_its_false_alarm_rate_on_noise(frames, sigma):
    rng = np.random.default_rng(int(frames + 10 * min(sigma, 9)))
    pixels = 200_000 if frames == 100 else 20_000
    rate = 1e-4
    if math.isinf(sigma):  # continuous
        data = rng.normal(0.0, 2.0, (frames, 1, pixels))
    else:
        data = np.round(1000 + rng.normal(0.0, sigma, (frames, 1, pixels))).astype(
            np.uint16
        )
    params = replace(COMBINED, single_frame=False, false_alarm_rate=rate, level="none")
    found = search(data, params).count()
    assert found <= 2 * rate * pixels + 5, found


def test_one_sided_needs_a_group_of_one_size():
    from fits_tools.rts_search.single_frame import rts_spikes
    from fits_tools.rts_search.split import FrameRange

    rng = np.random.default_rng(3)
    x = rng.normal(0.0, 1.0, 100)
    x[[10, 30, 50, 70]] += [12.0, 20.0, 30.0, 45.0]  # four up, no two of one size
    settings = RtsSettings(purity=None)
    spikes = rts_spikes(x, analysis_range=FrameRange.full(100), settings=settings)
    assert spikes.kind != "one-sided" and spikes.kind == "excursions"
    x[[10, 30, 50, 70]] = [15.0, 15.2, 14.8, 30.0]  # three of one size: a group
    spikes = rts_spikes(x, analysis_range=FrameRange.full(100), settings=settings)
    assert spikes.kind == "one-sided" and np.count_nonzero(spikes.grouped) == 3
    assert np.isfinite(spikes.amplitude)


# ---------------------------------------------------------------------------
# Work arrays
# ---------------------------------------------------------------------------


def test_a_workspace_reuses_its_memory():
    from fits_tools.rts_search.workspace import Workspace

    ws = Workspace()
    a = ws.array("x", (100, 30))
    assert a.flags.f_contiguous and a.dtype == np.float64
    b = ws.array("x", (50, 20), np.bool_)
    assert np.shares_memory(a, b) and b.flags.f_contiguous and b.dtype == np.bool_
    assert not np.shares_memory(a, ws.array("y", (100, 30)))
    c = ws.array("x", (200, 30))  # larger: new memory, kept from now on
    assert not np.shares_memory(a, c) and np.shares_memory(c, ws.array("x", (100, 30)))
    assert ws.nbytes == 200 * 30 * 8 + 100 * 30 * 8


def test_the_helpers_equal_numpy():
    from fits_tools.rts_search.workspace import (
        Workspace,
        column_median,
        smallest_gap,
        sorted_copy,
    )

    rng = np.random.default_rng(6)
    for n in (1, 2, 3, 4, 7, 100, 101):
        for order in "CF":
            x = np.array(
                np.round(rng.normal(0, 2, (n, 300))) * rng.uniform(0.1, 9, (1, 300)),
                order=order,
            )
            x[:, 0] = 5.0  # constant: no gap
            assert np.array_equal(
                column_median(x.copy(order=order)), np.median(x, axis=0)
            )
            s = sorted_copy(x, Workspace(), "s")
            assert np.array_equal(s, np.sort(x, axis=0))
            gaps = np.diff(np.sort(x, axis=0), axis=0)
            expected = np.where(gaps > 0, gaps, np.inf).min(axis=0, initial=np.inf)
            assert np.array_equal(smallest_gap(s, Workspace()), expected)


@pytest.mark.parametrize(
    "params",
    [
        INSPECT_P6B3,
        replace(COMBINED, thresholds="fixed"),
        replace(
            COMBINED,
            thresholds="fixed",
            screen="variance_or_excursion",
            variance_factor=50.0,
        ),
        replace(PIPELINE_1_0, screen="none"),
        replace(COMBINED, thresholds="fixed", min_dwell=2, purity_max_sigma=1.5),
    ],
)
def test_shared_work_arrays_never_overlap_live_ones(params):
    """A tile run in a used workspace equals the same tile run with new arrays
    for every step: steps that share a slot never hold it at the same time."""
    import fits_tools.rts_search.search as module
    from fits_tools.rts_search.workspace import Workspace

    data = stack().astype(np.float64)
    data[4, 1, 1] = np.nan
    flat = np.asfortranarray(
        (data - np.median(data, axis=(1, 2))[:, None, None]).reshape(FRAMES, -1)
    )
    fresh = module._run_tile(flat.copy(order="F"), params, None, 1.0, None)
    ws = Workspace()
    other = np.asfortranarray(
        np.random.default_rng(0).normal(0, 5, (FRAMES, NY * NX + 7))
    )
    module._run_tile(other, params, None, 1.0, ws)  # leave the slots dirty and larger
    used = module._run_tile(flat.copy(order="F"), params, None, 1.0, ws)
    for a, b in zip(fresh, used, strict=False):
        assert np.array_equal(a, b, equal_nan=True)


def test_a_search_allocates_work_arrays_once_not_per_tile(calibrated, monkeypatch):
    from fits_tools.rts_search import workspace

    made = []
    original = workspace.Workspace.array

    def counting(self, name, shape, dtype=np.float64):
        before = self._raw.get(name)
        out = original(self, name, shape, dtype)
        if self._raw.get(name) is not before:
            made.append(name)
        return out

    monkeypatch.setattr(workspace.Workspace, "array", counting)
    data = stack()
    search(data[:, :2], COMBINED, workers=1, tile=(1, NX))  # two tiles
    few = len(made)
    made.clear()
    search(data, COMBINED, workers=1, tile=(1, NX))  # twelve tiles of the same size
    assert len(made) == few > 5


def test_exact_ties_with_a_midpoint_follow_the_scalar_rule():
    # Each has a sample exactly on a midpoint the scalar fit labels high.
    columns = [
        [0.5, 1.1, 1.7, 0.2, 0.6, 0.8, 0.3],
        [1.7, 1.7, 0.1, 0.6, 1.1, 0.8],
        [0.4, 0.5, 0.5, 0.1, 0.3, 0.3, 0.4, 0.5, 0.3],
    ]
    options = {"bic_min": -1e9, "min_separation_sigma": 0.0, "min_state_frames": 2}
    for values in columns:
        x = np.array(values)
        tile = mixture_tile(np.asfortranarray(x[:, None]), **options)
        fit = mixture_fit(x, **options)
        assert tile.transitions[0] == fit.transitions
        assert tile.separation[0] == pytest.approx(fit.separation, rel=1e-12)


def test_the_screens_in_a_used_workspace_equal_the_plain_functions():
    from fits_tools.rts_search.single_frame import _rts_baseline_sorted, rts_baseline
    from fits_tools.rts_search.split import _rts_levels_sorted, rts_levels
    from fits_tools.rts_search.workspace import Workspace

    rng = np.random.default_rng(9)
    x = np.asfortranarray(
        np.round(rng.normal(0, 2, (60, 400))) + 9 * (rng.random((60, 400)) < 0.3)
    )
    ws = Workspace()
    for name in "abcde":  # dirty and larger
        ws.array(name, (80, 500))[...] = rng.normal(0, 1e3, (80, 500))
    plain = rts_baseline(x)
    used = _rts_baseline_sorted(np.sort(x, axis=0), ws=ws)
    assert np.array_equal(plain.sigma, used.sigma) and np.array_equal(
        plain.baseline, used.baseline
    )
    plain_levels = rts_levels(x, min_state_frames=3)
    used_levels = _rts_levels_sorted(np.sort(x, axis=0), 3, ws)
    for name in ("low", "high", "split", "sigma", "score"):
        assert np.array_equal(
            getattr(plain_levels, name), getattr(used_levels, name)
        ), name


def test_the_levels_split_minimizes_the_within_group_sum_of_squares():
    from fits_tools.rts_search.split import rts_levels

    rng = np.random.default_rng(10)
    x = rng.normal(0, 1, (30, 200)) + 4 * (rng.random((30, 200)) < 0.4)
    levels = rts_levels(x, min_state_frames=3)
    s = np.sort(x, axis=0)
    for c in range(200):
        best = min(
            range(3, 28), key=lambda k: s[:k, c].var() * k + s[k:, c].var() * (30 - k)
        )
        assert levels.split[c] == pytest.approx(
            0.5 * (s[best - 1, c] + s[best, c]), abs=1e-12
        )


def test_the_single_frame_screen_passes_exactly_the_possible_pixels(monkeypatch):
    import fits_tools.rts_search.search as module
    from fits_tools.rts_search.single_frame import (
        RTS_SPIKE_MIN_ONE_SIDED,
        rts_baseline,
    )

    examined = []
    original = module.rts_spikes
    monkeypatch.setattr(
        module,
        "rts_spikes",
        lambda x, **k: (examined.append(x.copy()), original(x, **k))[1],
    )
    data = stack()
    search(data, replace(INSPECT_P6B3, two_level="off"), workers=1)
    flat = data.reshape(FRAMES, -1).astype(np.float64)
    flat -= np.median(flat, axis=1)[:, None]
    fit = rts_baseline(flat, INSPECT_P6B3.excursion_k)
    deviation = flat - fit.baseline
    out = np.abs(deviation) > INSPECT_P6B3.excursion_k * fit.sigma * (
        1.0 - module._SCREEN_MARGIN
    )
    up = (out & (deviation > 0)).sum(axis=0)
    down = (out & (deviation < 0)).sum(axis=0)
    possible = (
        ((up > 0) & (down > 0) & (up + down >= INSPECT_P6B3.min_group))
        | (up >= RTS_SPIKE_MIN_ONE_SIDED)
        | (down >= RTS_SPIKE_MIN_ONE_SIDED)
    )
    assert len(examined) == int(possible.sum()) > 0


def test_the_variance_screens_rms_is_the_sample_deviation():
    from fits_tools.rts_search.search import _column_std
    from fits_tools.rts_search.workspace import Workspace

    x = np.asfortranarray(np.random.default_rng(11).normal(5, 3, (40, 300)))
    assert np.array_equal(_column_std(x, Workspace()), x.std(axis=0, ddof=1))


@pytest.mark.skipif(not calibration.MIXTURE_BIC_QUANTILES, reason="not calibrated")
@pytest.mark.parametrize("column, ratio", [(0, 0.5), (2, 1.0), (6, math.inf)])
def test_the_table_agrees_with_fresh_noise(column, ratio):
    """Spot check: the 1e-2 quantile at 100 frames from 200,000 new noise pixels."""
    rng = np.random.default_rng(int(7 + column))
    if math.isinf(ratio):
        x = rng.normal(0.0, 1.0, (100, 200_000))
    else:
        x = np.round(rng.normal(0.0, ratio, (100, 200_000)))
    fit = mixture_tile(
        np.asfortranarray(x),
        bic_min=1e9,
        min_separation_sigma=0.0,
        min_state_frames=3,
        quantization_floor=True,
        quantum=None if math.isinf(ratio) else 1.0,
    )
    c = np.where(np.isfinite(fit.confidence), fit.confidence, -np.inf)
    estimate = float(np.quantile(c, 1 - 1e-2, method="higher"))
    rows = dict(calibration.MIXTURE_BIC_QUANTILES)
    assert estimate == pytest.approx(rows[100][column][0], abs=0.5)
