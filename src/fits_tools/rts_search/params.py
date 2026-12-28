#  Copyright (C) 2026
#  Smithsonian Astrophysical Observatory, Cambridge, MA, USA
#  For conditions of distribution and use, see copyright notice in "copyright"

"""The parameters of an RTS search (cube plan P6d), and the presets.

Every choice a search makes is a field of ``RtsSearchParams``; the result
depends on these alone (and the frames). ``COMBINED`` is the shared
definition; ``PIPELINE_1_0`` and ``INSPECT_P6B3`` reproduce the two
methods it replaces. ``NOISE`` is ``COMBINED`` with the noisy-pixel
classes (cube plan P6e, ``defects.py``).
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, fields, replace
from typing import Any

from .split import (
    RTS_MIN_DWELL,
    RTS_PURITY,
    RTS_PURITY_BOUNDS,
    RTS_S_MIN_BOUNDS,
    RTS_SPIKE_K_BOUNDS,
    RtsSettings,
)

# Bump when a search with the same parameters can give another result, or
# the parameters change. 2: the noisy-pixel classes (P6e). 3: hit_frames.
SEARCH_VERSION = 3

SCREENS = ("none", "variance", "variance_or_excursion")
LEVELS = ("frame_median", "master_and_frame", "none")
TWO_LEVEL_MODELS = ("mixture", "split", "off")
THRESHOLDS = ("calibrated", "fixed")
# The calibrated mixture thresholds cover these rates (calibration.py).
FALSE_ALARM_BOUNDS = (2.5e-7, 1e-2)
NOISE_FACTOR_BOUNDS = (1.0, 100.0)


@dataclass(frozen=True)
class RtsSearchParams:
    """What an RTS search looks for; see isw-inspect's development plan's P6d table.

    Screen: ``variance`` examines only pixels whose RMS exceeds
    sqrt(``variance_factor``) × the median RMS; ``variance_or_excursion``
    also those with ``min_group`` frames beyond ``screen_excursion_k`` σ.
    Level: what is subtracted from each frame. Two-level: the model
    (``mixture``, the pipeline's two-state fit; ``split``, Inspect's
    metric), its thresholds (``calibrated`` on Gaussian noise for
    ``false_alarm_rate``, or ``fixed``: ``bic_min`` for the mixture,
    ``s_min`` for the split), the separation, occupancy (the larger of
    ``min_state_frames`` and ``min_state_fraction`` of the frames), dwell,
    and purity (None: off) limits; ``quantization_floor`` floors the
    mixture's variances at q²/12 (q: the smallest gap between values). ``float32_samples`` rounds the corrected
    samples to float32 before the models, as the analyzer stores them.
    ``hit_frames``: when the mixture finds no two levels and up to this many
    frames lie far beyond all the others, as cosmic-ray hits do
    (``mixture.count_hits``), it is fitted again without them; 0 never.
    Single-frame: Inspect's ±A and
    one-sided metric with ``excursion_k`` and ``min_group``.
    Classes (``classes``; see ``defects.py``): RTS needs ±A with
    ``min_events_each`` grouped events of each sign; distinct levels need a
    two-level verdict that survives a refit without the ``outlier_frames``
    frames farthest from the median; Noisy, a clipped σ above
    ``noise_factor`` × the frame's median clipped σ. They need ``screen``
    ``none``, since every pixel's noise enters the median.
    """

    screen: str = "none"
    variance_factor: float = 5.0
    screen_excursion_k: float = 5.0
    level: str = "frame_median"
    float32_samples: bool = False
    two_level: str = "mixture"
    thresholds: str = "calibrated"
    false_alarm_rate: float = 1e-6
    bic_min: float = 10.0
    s_min: float | None = None
    min_separation_sigma: float = 3.0
    min_state_frames: int = 3
    min_state_fraction: float = 0.0
    min_dwell: int = 1
    quantization_floor: bool = True
    hit_frames: int = 2
    purity_max_sigma: float | None = None
    single_frame: bool = True
    excursion_k: float = 5.0
    min_group: int = 3
    one_sided: bool = True
    classes: bool = False
    outlier_frames: int = 2
    min_events_each: int = 3
    noise_factor: float = 3.0

    def __post_init__(self) -> None:
        for name, allowed in (
            ("screen", SCREENS),
            ("level", LEVELS),
            ("two_level", TWO_LEVEL_MODELS),
            ("thresholds", THRESHOLDS),
        ):
            if getattr(self, name) not in allowed:
                raise ValueError(
                    f"{name} must be one of {', '.join(allowed)}, "
                    f"not {getattr(self, name)!r}"
                )
        for name in (
            "single_frame",
            "one_sided",
            "float32_samples",
            "quantization_floor",
            "classes",
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be True or False")
        for name in (
            "min_state_frames",
            "min_dwell",
            "min_group",
            "hit_frames",
            "outlier_frames",
            "min_events_each",
        ):
            if isinstance(getattr(self, name), bool) or not isinstance(
                getattr(self, name), int
            ):
                raise TypeError(f"{name} must be a whole number")
        _check("variance_factor", self.variance_factor, 1.0, math.inf, low_open=True)
        _check("screen_excursion_k", self.screen_excursion_k, *RTS_SPIKE_K_BOUNDS)
        _check("excursion_k", self.excursion_k, *RTS_SPIKE_K_BOUNDS)
        _check("false_alarm_rate", self.false_alarm_rate, *FALSE_ALARM_BOUNDS)
        _check("bic_min", self.bic_min, 0.0, math.inf)
        _check("min_separation_sigma", self.min_separation_sigma, 0.0, math.inf)
        _check("min_state_fraction", self.min_state_fraction, 0.0, 0.5, high_open=True)
        _check("noise_factor", self.noise_factor, *NOISE_FACTOR_BOUNDS, low_open=True)
        if self.s_min is not None:
            _check("s_min", self.s_min, *RTS_S_MIN_BOUNDS)
        if self.purity_max_sigma is not None:
            _check("purity_max_sigma", self.purity_max_sigma, *RTS_PURITY_BOUNDS)
        if self.min_state_frames < 2:
            raise ValueError("min_state_frames must be at least 2")
        if self.min_dwell < 1:
            raise ValueError("min_dwell must be at least 1")
        if self.min_group < 2:
            raise ValueError("min_group must be at least 2")
        if self.hit_frames < 0:
            raise ValueError("hit_frames must not be negative")
        if self.outlier_frames < 0:
            raise ValueError("outlier_frames must not be negative")
        if self.min_events_each < 1:
            raise ValueError("min_events_each must be at least 1")
        if self.classes and self.screen != "none":
            raise ValueError(
                "the classes need screen none: every pixel's noise enters "
                "the frame's median"
            )
        if (
            self.two_level == "split"
            and self.thresholds == "fixed"
            and self.s_min is None
        ):
            raise ValueError("fixed thresholds for the split model need s_min")
        if (
            self.two_level == "mixture"
            and self.thresholds == "calibrated"
            and self.min_state_frames < 3
        ):
            # The calibration used 3 frames; fewer would let more noise through.
            raise ValueError(
                "calibrated mixture thresholds need min_state_frames of 3 or more"
            )
        if (
            self.two_level == "mixture"
            and self.thresholds == "calibrated"
            and not self.quantization_floor
        ):
            # Without it quiet whole-number noise has no bounded BIC improvement.
            raise ValueError(
                "calibrated mixture thresholds need the quantization floor"
            )

    # -- forms ----------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        """Compact JSON of every field and the search version."""
        return json.dumps(
            {"version": SEARCH_VERSION, **self.to_dict()},
            separators=(",", ":"),
            sort_keys=True,
        )

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> RtsSearchParams:
        """Parameters from *values*; missing fields take their defaults, unknown ones
        are refused, and a ``version`` key must not be newer than this module's.
        Parameters of a version before 3 had no hit_frames: they get 0, the
        search they were."""
        values = dict(values)
        version = values.pop("version", SEARCH_VERSION)
        if not isinstance(version, int) or version > SEARCH_VERSION:
            raise ValueError(
                f"parameters of search version {version!r}; this module is "
                f"version {SEARCH_VERSION}"
            )
        if version < 3:
            values.setdefault("hit_frames", 0)
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(values) - known)
        if unknown:
            raise ValueError(
                "unknown RTS search parameter"
                + ("s " if len(unknown) > 1 else " ")
                + ", ".join(unknown)
            )
        return cls(**values)

    @classmethod
    def from_json(cls, text: str) -> RtsSearchParams:
        values = json.loads(text)
        if not isinstance(values, dict):
            raise ValueError("RTS search parameters must be a JSON object")
        return cls.from_dict(values)

    def header_cards(self) -> list[tuple[str, Any, str]]:
        """FITS cards: the search version and the parameters as JSON (astropy
        continues the long string over CONTINUE cards)."""
        return [
            ("RTSSRCHV", SEARCH_VERSION, "isw rts_search version"),
            ("RTSPARAM", self.to_json(), "RTS search parameters (JSON)"),
        ]

    def describe(self) -> str:
        """The preset's name, or the fields that differ from ``COMBINED``."""
        for name, preset in PRESETS.items():
            if self == preset:
                return name
        changed = [
            f"{f.name}={getattr(self, f.name)!r}"
            for f in fields(self)
            if getattr(self, f.name) != getattr(COMBINED, f.name)
        ]
        return "COMBINED with " + ", ".join(changed)

    # -- Inspect's metrics ----------------------------------------------

    @property
    def rts_settings(self) -> RtsSettings:
        """The settings Inspect's split and single-frame metrics take."""
        return RtsSettings(
            s_min=self.s_min if self.thresholds == "fixed" else None,
            spike_k=self.excursion_k,
            purity=self.purity_max_sigma,
        )


def _check(
    name: str,
    value: float,
    low: float,
    high: float,
    *,
    low_open: bool = False,
    high_open: bool = False,
) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        and not (value == math.inf and high == math.inf)
    ):
        raise ValueError(f"{name} must be a number, not {value!r}")
    if (
        value < low
        or value > high
        or (low_open and value == low)
        or (high_open and value == high)
    ):
        raise ValueError(f"{name} must be within {low:g}-{high:g}, not {value}")


COMBINED = RtsSearchParams()
PIPELINE_1_0 = RtsSearchParams(
    screen="variance",
    variance_factor=5.0,
    level="master_and_frame",
    float32_samples=True,
    two_level="mixture",
    thresholds="fixed",
    bic_min=10.0,
    min_separation_sigma=3.0,
    min_state_frames=2,
    min_state_fraction=0.05,
    min_dwell=1,
    quantization_floor=False,
    hit_frames=0,
    purity_max_sigma=None,
    single_frame=False,
)
INSPECT_P6B3 = RtsSearchParams(
    screen="none",
    level="frame_median",
    two_level="split",
    thresholds="calibrated",
    min_state_frames=3,
    min_dwell=RTS_MIN_DWELL,
    hit_frames=0,
    purity_max_sigma=RTS_PURITY,
    single_frame=True,
    excursion_k=5.0,
    min_group=3,
    one_sided=True,
)
NOISE = replace(COMBINED, classes=True)
PRESETS = {
    "COMBINED": COMBINED,
    "PIPELINE_1_0": PIPELINE_1_0,
    "INSPECT_P6B3": INSPECT_P6B3,
    "NOISE": NOISE,
}


def inspect_params(settings: RtsSettings, *, level: bool = True) -> RtsSearchParams:
    """``INSPECT_P6B3`` with Inspect's RTS *settings* (S_min, K, purity); *level*
    False for a map without frame-level subtraction."""
    return replace(
        INSPECT_P6B3,
        thresholds="calibrated" if settings.s_min is None else "fixed",
        s_min=settings.s_min,
        excursion_k=settings.spike_k,
        purity_max_sigma=settings.purity,
        level="frame_median" if level else "none",
    )
