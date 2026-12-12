"""Synthetic terrain for examples and tests.

Generated from a random seed. It represents no real place and no real survey.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

from .grid import Grid


def synthetic_dem(nrows: int = 120, ncols: int = 160, cellsize: float = 2.0, seed: int = 11) -> Grid:
    """A valley running west to east between two hillslopes, with a hollow
    on the northern slope and small-scale roughness. Units are metres."""
    rng = np.random.default_rng(seed)
    row, col = np.mgrid[0:nrows, 0:ncols].astype("float64")
    y = (nrows - 1 - row) * cellsize           # northing
    x = col * cellsize                          # easting
    valley_y = 0.45 * nrows * cellsize + 12.0 * np.sin(x / 55.0)
    distance = np.abs(y - valley_y)
    hillslope = 60.0 * (1.0 - np.exp(-distance / 45.0))
    down_valley = -0.02 * x
    hollow = -6.0 * np.exp(-(((x - 180.0) / 30.0) ** 2 + ((y - valley_y - 70.0) / 45.0) ** 2))
    noise = rng.normal(0.0, 0.03, size=(nrows, ncols))
    return Grid(100.0 + hillslope + down_valley + hollow + noise, cellsize)


def synthetic_later_survey(earlier: Grid, seed: int = 12) -> Grid:
    """The same terrain after a slide: up to 1.5 m of lowering on the northern
    slope, a deposit of about the same volume below it, and new survey noise."""
    rng = np.random.default_rng(seed)
    nrows, ncols = earlier.z.shape
    row, col = np.mgrid[0:nrows, 0:ncols].astype("float64")
    y = (nrows - 1 - row) * earlier.cellsize
    x = col * earlier.cellsize
    scar = -1.5 * np.exp(-(((x - 180.0) / 14.0) ** 2 + ((y - 185.0) / 12.0) ** 2))
    deposit = 1.2 * np.exp(-(((x - 182.0) / 16.0) ** 2 + ((y - 150.0) / 11.0) ** 2))
    return earlier.like(earlier.z + scar + deposit + rng.normal(0.0, 0.03, size=(nrows, ncols)))


def synthetic_route() -> List[Tuple[float, float]]:
    """A centerline that climbs the southern slope, crosses the valley and
    traverses the northern slope through the slide area."""
    return [(10.0, 20.0), (90.0, 60.0), (150.0, 130.0), (185.0, 170.0), (250.0, 200.0), (310.0, 215.0)]
