#  Copyright (C) 2026
#  Smithsonian Astrophysical Observatory, Cambridge, MA, USA
#  For conditions of distribution and use, see copyright notice in "copyright"

"""Calibrate the RTS metrics on pure noise and spiky pixels (cube plan P6a-P6a3).

For each frame count, scores ``--pixels`` series of seeded Gaussian noise
with ``rts_levels`` and reports the largest score and the 1-in-10^5 and
1-in-10^6 quantiles. The default threshold for that frame count is the
largest score rounded up to 0.5, so pure noise gives about one pixel or
fewer above it per ``--pixels`` pixels; it is never below
``RTS_S_MIN_FLOOR``, and never below the threshold for more frames (the
largest of a sample is noisy, and a threshold must not rise with more
frames). Paste the printed ``RTS_S_MIN_TABLE`` into
``rts_search/split.py``.

It then checks the single-frame (±A) metric of P6a2 on the same number of
pure-noise series for each frame count of at least ``RTS_SPIKE_MIN_FRAMES``,
both continuous (sigma 1) and whole-number (sigma 2.3, rounded), and
reports how many are classified ±A or one-sided RTS (this should be 0) and
the mean number of excursions per pixel. ``--no-spikes`` skips it.

Last (P6a3), at ``--heavy-frames`` frames, it reports the percentage of
``--heavy-pixels`` whole-number series (sigma 2.3) that each metric
classifies RTS (two-level; ±A; one-sided), for spiky nulls (spikes of
random size in 5, 10, or 20% of frames: 5σ plus an exponential of scale 3σ
or 10σ, or a power law from 5σ) and for true RTS (one-sided fixed
amplitudes, and dwelling two-level pixels). Purity keeps the wide-size
nulls to a few percent; the narrow-size (3σ) null cannot be told from a
trap with 100 frames and passes about 20% of the time. ``--no-heavy``
skips it.

The calibration assumes Gaussian noise. Real noise with heavier tails gives
more pixels above the threshold. Whole-number (quantized) data scores like
continuous data, because the noise is a trimmed RMS rather than a median
absolute deviation; data quieter than its quantization step is covered by
the floor on sigma.

``--mixture`` (P6d1) instead calibrates the shared search's two-state
mixture: for each frame count and each noise ratio σ/q of
``MIXTURE_RATIOS`` (whole-number noise of that σ; continuous noise for
inf), the BIC improvements of ``--pixels`` noise series at the rates of
``MIXTURE_NOISE_RATES`` and the largest (occupancy 3 frames, no separation
limit, the quantization floor on). Each value is then raised to the largest
at more frames, so the table never rises with frames. Paste the printed
``MIXTURE_BIC_QUANTILES`` into ``rts_search/calibration.py``.

``--hits`` checks the refit without cosmic-ray hits (``hit_frames``) of
``COMBINED``: how many of ``--pixels`` noise series, plain and with one hit
of 20 to 2000 sigma each, are two-level without and with it, and what
fraction of plain ones has a hit by ``count_hits``. With a hit everywhere,
the refit must keep to the false-alarm rate by itself.

Example::

    python tools/rts_calibration.py --pixels 4000000
    python tools/rts_calibration.py --hits --frames 25 30 50 100 200 500
    python tools/rts_calibration.py --mixture --frames 20 25 30 40 50 60 80 100 150 200 500 1000

The default frame counts and 4 M pixels take a few minutes on an M1.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fits_tools.rts_search.single_frame import (  # noqa: E402
    RTS_SPIKE_K,
    RTS_SPIKE_MIN_EVENTS,
    RTS_SPIKE_MIN_FRAMES,
    RTS_SPIKE_MIN_ONE_SIDED,
    RTS_SPIKE_VERSION,
    rts_baseline,
    rts_spikes,
)
from fits_tools.rts_search.split import (  # noqa: E402
    RTS_METRIC_VERSION,
    RTS_MIN_FRAMES,
    RTS_NOISE_RATES,
    RTS_S_MIN_FLOOR,
    FrameRange,
    rts_levels,
    rts_metrics,
    rts_threshold,
)

DEFAULT_FRAMES = (20, 25, 30, 40, 50, 60, 80, 100, 150, 200)


def max_scores(
    frames: int, pixels: int, *, seed: int, batch: int = 50_000
) -> np.ndarray:
    """Scores of *pixels* pure-noise series of *frames* frames."""
    rng = np.random.default_rng([seed, frames])
    scores = np.empty(pixels)
    for start in range(0, pixels, batch):
        count = min(batch, pixels - start)
        scores[start : start + count] = rts_levels(
            rng.normal(0.0, 1.0, (frames, count))
        ).score
    return scores


def noise_quantiles(scores: np.ndarray) -> list[float]:
    """The scores exceeded by each fraction of ``RTS_NOISE_RATES``, then the largest."""
    return [float(np.quantile(scores, 1 - rate)) for rate in RTS_NOISE_RATES] + [
        float(scores.max())
    ]


# (name, sigma, rounded) of the single-frame null cases.
SPIKE_NOISE = (("continuous", 1.0, False), ("whole-number", 2.3, True))


def spike_null(
    frames: int,
    pixels: int,
    *,
    seed: int,
    sigma: float,
    rounded: bool,
    batch: int = 50_000,
) -> tuple[int, float]:
    """(pixels classified ±A or one-sided RTS, excursions per pixel) for pure noise.

    A cheap vectorized screen finds the series that can be classified RTS;
    ``rts_spikes`` classifies those.
    """
    rng = np.random.default_rng([seed, frames, int(rounded)])
    whole = FrameRange(0, frames)
    false_rts = excursions = 0
    for start in range(0, pixels, batch):
        count = min(batch, pixels - start)
        x = rng.normal(0.0, sigma, (frames, count))
        if rounded:
            x = np.round(x)
        fit = rts_baseline(x)
        d = x - fit.baseline
        out = np.abs(d) > RTS_SPIKE_K * fit.sigma
        excursions += int(out.sum())
        for column in spike_candidates(x):
            false_rts += rts_spikes(x[:, column], analysis_range=whole).kind in (
                "rts",
                "one-sided",
            )
    return false_rts, excursions / pixels


def spike_candidates(x: np.ndarray) -> np.ndarray:
    """Columns of *x* with enough excursions to be ±A or one-sided RTS."""
    fit = rts_baseline(x)
    d = x - fit.baseline
    out = np.abs(d) > RTS_SPIKE_K * fit.sigma
    up, down = (out & (d > 0)).sum(axis=0), (out & (d < 0)).sum(axis=0)
    plus_minus = (up > 0) & (down > 0) & (up + down >= RTS_SPIKE_MIN_EVENTS)
    one_sided = (up >= RTS_SPIKE_MIN_ONE_SIDED) | (down >= RTS_SPIKE_MIN_ONE_SIDED)
    return np.flatnonzero(plus_minus | one_sided)


HEAVY_SIGMA = 2.3
HEAVY_RATES = (0.05, 0.1, 0.2)


def heavy_cases(frames: int, pixels: int, rng: np.random.Generator):
    """(name, null, series) of the spiky nulls and true-RTS cases, whole-number."""
    sigma = HEAVY_SIGMA

    def noise():
        return rng.normal(0.0, sigma, (frames, pixels))

    sizes = {
        "exponential 3σ": lambda n: sigma * (5 + rng.exponential(3.0, n)),
        "exponential 10σ": lambda n: sigma * (5 + rng.exponential(10.0, n)),
        "power law": lambda n: sigma * 5 * rng.uniform(size=n) ** (-1 / 1.5),
    }
    for name, size in sizes.items():
        for rate in HEAVY_RATES:
            x = noise()
            hit = rng.random(x.shape) < rate
            x[hit] += size(int(hit.sum()))
            yield f"spikes, {name}, {rate:.0%} of frames", True, np.round(x)
    for amplitude in (8, 12, 20):
        for rate in (0.03, 0.1):
            x = noise()
            x[rng.random(x.shape) < rate] += amplitude * sigma
            yield f"one-sided A {amplitude}σ, {rate:.0%} of frames", False, np.round(x)
    for amplitude in (5, 8, 12):
        for flip in (0.05, 0.2):
            states = np.cumsum(rng.random((frames, pixels)) < flip, axis=0) % 2
            yield (
                f"dwelling A {amplitude}σ, flip {flip:.0%}",
                False,
                np.round(noise() + amplitude * sigma * states),
            )


def heavy_rates(x: np.ndarray) -> dict[str, float]:
    """Percent of the columns of *x* classified two-level, ±A, and one-sided RTS."""
    frames, pixels = x.shape
    whole = FrameRange(0, frames)
    two_level = 0
    for column in np.flatnonzero(rts_levels(x).score >= rts_threshold(frames)):
        two_level += rts_metrics(x[:, column], analysis_range=whole).kind == "rts"
    spikes = {"rts": 0, "one-sided": 0}
    for column in spike_candidates(x):
        kind = rts_spikes(x[:, column], analysis_range=whole).kind
        if kind in spikes:
            spikes[kind] += 1
    return {
        "two-level": 100 * two_level / pixels,
        "±A": 100 * spikes["rts"] / pixels,
        "one-sided": 100 * spikes["one-sided"] / pixels,
    }


def mixture_confidences(
    frames: int, pixels: int, ratio: float, *, seed: int, workers: int = 4
) -> np.ndarray:
    """BIC improvements of *pixels* noise series (whole-number of σ *ratio*, or
    continuous for inf), fitted with the calibration's settings."""
    from concurrent.futures import ThreadPoolExecutor

    from fits_tools.rts_search.mixture import mixture_tile

    batch = max(5_000, min(100_000, 40_000_000 // frames))
    starts = list(range(0, pixels, batch))

    def one(start: int) -> np.ndarray:
        count = min(batch, pixels - start)
        rng = np.random.default_rng([seed, frames, int(min(ratio, 1e6) * 1000), start])
        x = rng.normal(0.0, 1.0 if math.isinf(ratio) else ratio, (frames, count))
        if not math.isinf(ratio):
            x = np.round(x)
        fit = mixture_tile(
            np.asfortranarray(x),
            bic_min=1e9,
            min_separation_sigma=0.0,
            min_state_frames=3,
            quantization_floor=True,
            quantum=None if math.isinf(ratio) else 1.0,
        )
        # Pixels the occupancy rejects score below any threshold.
        return np.where(np.isfinite(fit.confidence), fit.confidence, -math.inf)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return np.concatenate(list(pool.map(one, starts)))


def mixture_calibration(
    frame_counts: list[int], pixels: int, seed: int, rows_path: Path | None = None
) -> None:
    """Print MIXTURE_BIC_QUANTILES. With *rows_path*, each frame count's row is
    saved there as it is done, and rows already there (same pixels and seed)
    are reused, so an interrupted run resumes."""
    from fits_tools.rts_search.calibration import (
        MIXTURE_MIN_FRAMES,
        MIXTURE_NOISE_RATES,
        MIXTURE_RATIOS,
    )

    if min(frame_counts) < MIXTURE_MIN_FRAMES:
        raise SystemExit(f"frame counts must be at least {MIXTURE_MIN_FRAMES}")
    print(f"Mixture: {pixels} pixels per frame count and noise ratio, seed {seed}")
    rows: list[tuple[int, list[list[float]]]] = []
    saved: dict[str, list[list[float]]] = {}
    key = {
        "pixels": pixels,
        "seed": seed,
        "ratios": [str(r) for r in MIXTURE_RATIOS],
        "rates": list(MIXTURE_NOISE_RATES),
    }
    if rows_path is not None and rows_path.exists():
        stored = json.loads(rows_path.read_text())
        if stored.get("key") == key:
            saved = stored["rows"]
    for frames in sorted(frame_counts):
        start = time.perf_counter()
        if str(frames) in saved:
            columns = saved[str(frames)]
        else:
            columns = []
            for ratio in MIXTURE_RATIOS:
                c = mixture_confidences(frames, pixels, ratio, seed=seed)
                # Unfitted pixels are -inf; the next sample up, never an
                # interpolation into them (which would be NaN).
                columns.append(
                    [
                        float(np.quantile(c, 1 - rate, method="higher"))
                        for rate in MIXTURE_NOISE_RATES
                    ]
                    + [float(c.max())]
                )
            if rows_path is not None:
                saved[str(frames)] = columns
                rows_path.write_text(json.dumps({"key": key, "rows": saved}, indent=1))
        rows.append((frames, [list(c) for c in columns]))
        print(
            f"{frames:5d} frames ({time.perf_counter() - start:.0f} s): "
            + "  ".join(
                f"{r:g}: {col[3]:.1f}/{col[-1]:.1f}"
                for r, col in zip(MIXTURE_RATIOS, columns, strict=False)
            ),
            flush=True,
        )
    # Never rising with frames: each value is the largest at its frame count or more.
    envelope = [[-math.inf] * (len(MIXTURE_NOISE_RATES) + 1) for _ in MIXTURE_RATIOS]
    for _, columns in reversed(rows):
        for i, column in enumerate(columns):
            envelope[i] = [max(a, b) for a, b in zip(envelope[i], column, strict=False)]
            column[:] = envelope[i]
    print(
        "\nMIXTURE_BIC_QUANTILES: tuple[tuple[int, tuple[tuple[float, ...], ...]], ...] = ("
    )
    for frames, columns in rows:
        print(f"    ({frames}, (")
        for column in columns:
            print(
                "        (" + ", ".join(f"{max(v, -99.0):.2f}" for v in column) + "),"
            )
        print("    )),")
    print(")")


def hit_null(
    frames: int, pixels: int, ratio: float, *, hit: bool, seed: int, workers: int = 4
) -> tuple[int, int, int]:
    """(series with a hit by ``count_hits``, two-level without the refit,
    two-level with it) of *pixels* noise series, with one real *hit* each or none."""
    from concurrent.futures import ThreadPoolExecutor

    from fits_tools.rts_search.calibration import mixture_threshold
    from fits_tools.rts_search.mixture import (
        MIX_RTS,
        count_hits,
        mixture_tile,
        refit_without_hits,
    )
    from fits_tools.rts_search.params import COMBINED

    limits = {
        "bic_min": lambda n, r: mixture_threshold(n, COMBINED.false_alarm_rate, r),
        "min_separation_sigma": COMBINED.min_separation_sigma,
        "min_state_frames": COMBINED.min_state_frames,
        "quantization_floor": True,
        "quantum": None if math.isinf(ratio) else 1.0,
    }
    batch = max(5_000, min(100_000, 10_000_000 // frames))

    def one(start: int) -> tuple[int, int, int]:
        count = min(batch, pixels - start)
        rng = np.random.default_rng(
            [seed, frames, int(min(ratio, 1e6) * 1000), start, 1 + hit]
        )
        sigma = 1.0 if math.isinf(ratio) else ratio
        x = np.asfortranarray(rng.normal(0.0, sigma, (frames, count)))
        if hit:
            size = 10 ** rng.uniform(np.log10(20), np.log10(2000), count)
            x[rng.integers(frames, size=count), np.arange(count)] += sigma * size
        if not math.isinf(ratio):
            np.round(x, out=x)
        fit = mixture_tile(x, **limits)
        before = int(np.count_nonzero(fit.verdict == MIX_RTS))
        hits = count_hits(np.sort(x, axis=0), COMBINED.hit_frames)
        again = np.flatnonzero((hits > 0) & (fit.verdict != MIX_RTS))
        if again.size:
            refit_without_hits(x, fit, again, hits[again], **limits)
        after = int(np.count_nonzero(fit.verdict == MIX_RTS))
        return int(np.count_nonzero(hits)), before, after

    with ThreadPoolExecutor(max_workers=workers) as pool:
        counts = list(pool.map(one, range(0, pixels, batch)))
    gated, before, after = (sum(c) for c in zip(*counts, strict=True))
    return gated, before, after


def hit_calibration(
    frame_counts: list[int], ratios: list[float], pixels: int, seed: int
) -> None:
    print(
        f"Refit without hits: {pixels} noise series per case, seed {seed}\n"
        f"{'frames':>6} {'σ/q':>5} {'case':>9} {'has hits':>9} {'before':>7} {'after':>6}"
    )
    for frames in sorted(frame_counts):
        for ratio in ratios:
            for hit in (False, True):
                gated, before, after = hit_null(
                    frames, pixels, ratio, hit=hit, seed=seed
                )
                print(
                    f"{frames:6d} {ratio:5g} {'one hit' if hit else 'plain':>9} "
                    f"{gated / pixels:9.2e} {before:7d} {after:6d}",
                    flush=True,
                )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pixels", type=int, default=4_000_000)
    parser.add_argument("--frames", type=int, nargs="+", default=list(DEFAULT_FRAMES))
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--no-spikes",
        action="store_true",
        help="skip the single-frame (P6a2) null check",
    )
    parser.add_argument(
        "--no-heavy",
        action="store_true",
        help="skip the spiky-null and true-RTS rates (P6a3)",
    )
    parser.add_argument("--heavy-frames", type=int, default=100)
    parser.add_argument("--heavy-pixels", type=int, default=10_000)
    parser.add_argument("--json", type=Path, help="also write the results here")
    parser.add_argument(
        "--mixture",
        action="store_true",
        help="calibrate the rts_search mixture instead (P6d1)",
    )
    parser.add_argument(
        "--hits",
        action="store_true",
        help="check the refit without cosmic-ray hits instead",
    )
    parser.add_argument(
        "--ratios",
        type=float,
        nargs="+",
        default=[0.5, 0.7, 1.0, 2.0, math.inf],
        help="noise ratios σ/q for --hits (inf: continuous noise)",
    )
    args = parser.parse_args(argv)
    if args.hits:
        hit_calibration(args.frames, args.ratios, args.pixels, args.seed)
        return 0
    if args.mixture:
        mixture_calibration(args.frames, args.pixels, args.seed, args.json)
        return 0
    if min(args.frames) < RTS_MIN_FRAMES:
        parser.error(f"frame counts must be at least {RTS_MIN_FRAMES}")

    rows = []
    print(
        f"RTS metric version {RTS_METRIC_VERSION}, {args.pixels} pixels per frame count, "
        f"seed {args.seed}"
    )
    print(
        f"{'frames':>6} {'median':>7} {'1e-5':>7} {'1e-6':>7} {'max':>7} {'threshold':>9} {'s':>6}"
    )
    for frames in sorted(args.frames):
        start = time.perf_counter()
        scores = max_scores(frames, args.pixels, seed=args.seed)
        elapsed = time.perf_counter() - start
        top = float(scores.max())
        threshold = max(math.ceil(top * 2.0) / 2.0, RTS_S_MIN_FLOOR)
        row = {
            "frames": frames,
            "median": float(np.median(scores)),
            "q1e5": float(np.quantile(scores, 1 - 1e-5)),
            "q1e6": float(np.quantile(scores, 1 - 1e-6)),
            "max": top,
            "threshold": threshold,
            "seconds": elapsed,
            "quantiles": noise_quantiles(scores),
        }
        rows.append(row)
        print(
            f"{frames:6d} {row['median']:7.2f} {row['q1e5']:7.2f} {row['q1e6']:7.2f} "
            f"{top:7.2f} {threshold:9.1f} {elapsed:6.1f}"
        )
    # The largest of a sample is noisy; a threshold must not rise with more
    # frames, so each row takes the largest threshold at its frame count or more.
    envelope = 0.0
    for row in reversed(rows):
        envelope = max(envelope, row["threshold"])
        row["threshold"] = envelope
    table = [(row["frames"], row["threshold"]) for row in rows]
    # Rows at the floor after the last one above it add nothing.
    while (
        len(table) > 1
        and table[-1][1] == RTS_S_MIN_FLOOR
        and table[-2][1] == RTS_S_MIN_FLOOR
    ):
        table.pop()
    print("\nRTS_S_MIN_TABLE: tuple[tuple[int, float], ...] = (")
    for frames, threshold in table:
        print(f"    ({frames}, {threshold}),")
    print(")")
    print(
        f"\n# Noise scores at the rates {', '.join(f'{r:g}' for r in RTS_NOISE_RATES)}, "
        f"and the largest of {args.pixels}."
    )
    print("RTS_NOISE_QUANTILES: tuple[tuple[int, tuple[float, ...]], ...] = (")
    for row in rows:
        print(
            f"    ({row['frames']}, ({', '.join(f'{q:.2f}' for q in row['quantiles'])})),"
        )
    print(")")
    spikes = []
    if not args.no_spikes:
        print(
            f"\nSingle-frame RTS version {RTS_SPIKE_VERSION}, k {RTS_SPIKE_K:g}: "
            "pure-noise pixels classified ±A or one-sided RTS (should be 0), "
            "and excursions per pixel"
        )
        for frames in sorted(f for f in args.frames if f >= RTS_SPIKE_MIN_FRAMES):
            row = {"frames": frames}
            for name, sigma, rounded in SPIKE_NOISE:
                false_rts, per_pixel = spike_null(
                    frames, args.pixels, seed=args.seed, sigma=sigma, rounded=rounded
                )
                row[name] = {"rts": false_rts, "excursions_per_pixel": per_pixel}
            spikes.append(row)
            print(
                f"{frames:6d} "
                + "  ".join(
                    f"{name} {row[name]['rts']} RTS, {row[name]['excursions_per_pixel']:.2e}"
                    for name, _, _ in SPIKE_NOISE
                )
            )
    heavy = []
    if not args.no_heavy:
        print(
            f"\nSpiky nulls and true RTS, {args.heavy_frames} frames, {args.heavy_pixels} "
            f"whole-number pixels (sigma {HEAVY_SIGMA}): % classified RTS"
        )
        print(f"{'':44} {'two-level':>9} {'±A':>6} {'one-sided':>9}")
        rng = np.random.default_rng([args.seed, args.heavy_frames, 3])
        for name, null, x in heavy_cases(args.heavy_frames, args.heavy_pixels, rng):
            rates = heavy_rates(x)
            heavy.append(dict(case=name, null=null, **rates))
            print(
                f"  {'null' if null else 'true'} {name:<38} {rates['two-level']:8.2f}% "
                f"{rates['±A']:5.2f}% {rates['one-sided']:8.2f}%",
                flush=True,
            )
    if args.json:
        args.json.write_text(
            json.dumps(
                {
                    "version": RTS_METRIC_VERSION,
                    "pixels": args.pixels,
                    "seed": args.seed,
                    "rows": rows,
                    "spike_version": RTS_SPIKE_VERSION,
                    "spikes": spikes,
                    "heavy_frames": args.heavy_frames,
                    "heavy_pixels": args.heavy_pixels,
                    "heavy": heavy,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
