"""Shallow-landslide screening with the infinite-slope model.

    FS = [ c + (g_s - m * g_w) * z * cos^2(b) * tan(phi) ] / [ g_s * z * sin(b) * cos(b) ]

    c     cohesion of soil and roots (kPa)
    g_s   unit weight of soil (kN/m^3); g_w unit weight of water
    z     vertical soil depth (m)
    b     slope angle; phi friction angle
    m     saturated fraction of the soil depth, 0 (dry) to 1 (saturated)

The wetness term follows the steady-state assumption used by SHALSTAB
(Montgomery and Dietrich 1994) and SINMAP (Pack, Tarboton and Goodwin 1998):

    m = min( R * a / (T * sin(b)), 1 )

with recharge R (m/day), soil transmissivity T (m^2/day) and specific
catchment area a (m).

This is a screening calculation. The result depends on soil parameters that
are rarely known along a pipeline, so treat it as a way to rank locations for
field review, not as a stability analysis. Elevations and cell size must be
in metres.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import numpy as np


@dataclass
class SoilParameters:
    cohesion_kpa: float
    friction_angle_deg: float
    depth_m: float
    unit_weight_kn_m3: float = 18.0
    water_unit_weight_kn_m3: float = 9.81

    def __post_init__(self) -> None:
        if self.cohesion_kpa < 0 or self.depth_m <= 0 or self.unit_weight_kn_m3 <= 0:
            raise ValueError("cohesion must be >= 0; depth and unit weight must be > 0")
        if not 0 < self.friction_angle_deg < 90:
            raise ValueError("friction angle must be between 0 and 90 degrees")


def steady_state_wetness(
    accumulation: np.ndarray,
    slope_deg: np.ndarray,
    cellsize: float,
    recharge_m_day: float,
    transmissivity_m2_day: float,
    min_sin: float = 1e-3,
) -> np.ndarray:
    """Saturated fraction of the soil depth under steady recharge, 0 to 1."""
    if recharge_m_day < 0 or transmissivity_m2_day <= 0:
        raise ValueError("recharge must be >= 0 and transmissivity > 0")
    sin_beta = np.maximum(np.sin(np.radians(slope_deg)), min_sin)
    wetness = recharge_m_day * accumulation * cellsize / (transmissivity_m2_day * sin_beta)
    return np.minimum(wetness, 1.0)


def factor_of_safety(slope_deg: np.ndarray, wetness, soil: SoilParameters) -> np.ndarray:
    """Infinite-slope factor of safety. Infinite on flat ground."""
    beta = np.radians(np.asarray(slope_deg, dtype="float64"))
    m = np.clip(np.asarray(wetness, dtype="float64"), 0.0, 1.0)
    resisting = soil.cohesion_kpa + (
        soil.unit_weight_kn_m3 - m * soil.water_unit_weight_kn_m3
    ) * soil.depth_m * np.cos(beta) ** 2 * np.tan(np.radians(soil.friction_angle_deg))
    driving = soil.unit_weight_kn_m3 * soil.depth_m * np.sin(beta) * np.cos(beta)
    with np.errstate(divide="ignore", invalid="ignore"):
        fs = np.where(driving > 0, resisting / driving, np.inf)
    return np.where(np.isnan(beta) | np.isnan(m), np.nan, fs)


def classify(
    values: np.ndarray,
    breaks: Sequence[float],
    labels: Sequence[str],
    nodata_label: str = "NOT_EVALUATED",
) -> List[str]:
    """Label each value by the interval it falls in.

    len(labels) must be len(breaks) + 1. A value equal to a break goes to the
    upper interval. NaN gets nodata_label. The breaks are the user's choice;
    the package does not supply thresholds.
    """
    if len(labels) != len(breaks) + 1:
        raise ValueError("need one more label than breaks")
    if list(breaks) != sorted(breaks):
        raise ValueError("breaks must be increasing")
    flat = np.asarray(values, dtype="float64").ravel()
    index = np.searchsorted(np.asarray(breaks, dtype="float64"), flat, side="right")
    return [nodata_label if np.isnan(v) else labels[i] for v, i in zip(flat, index)]
