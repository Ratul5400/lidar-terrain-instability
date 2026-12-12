"""Terrain derivatives from a digital elevation model.

slope, aspect   Horn (1981), third-order finite difference on a 3 x 3 window
curvature       Zevenbergen and Thorne (1987), partial quartic surface
roughness       Terrain Ruggedness Index, Riley, DeGloria and Elliot (1999)

At the grid edge the window is completed by linear extrapolation, so a plane
gives its exact slope everywhere. A cell next to NoData gets NaN.

Sign convention for curvature: positive is convex (a dome or the crest of a
ridge), negative is concave (a bowl or hollow). Other packages differ; check
before comparing numbers.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

from .grid import Grid


def _window(z: np.ndarray):
    """The nine 3 x 3 neighbours of every cell, a (north-west) to i (south-east)."""
    p = np.pad(z, 1, mode="reflect", reflect_type="odd")
    a, b, c = p[:-2, :-2], p[:-2, 1:-1], p[:-2, 2:]
    d, e, f = p[1:-1, :-2], p[1:-1, 1:-1], p[1:-1, 2:]
    g, h, i = p[2:, :-2], p[2:, 1:-1], p[2:, 2:]
    return a, b, c, d, e, f, g, h, i


def gradient(grid: Grid) -> Tuple[np.ndarray, np.ndarray]:
    """Rate of change of elevation toward the east and toward the north."""
    a, b, c, d, e, f, g, h, i = _window(grid.z)
    dz_dx = ((c + 2 * f + i) - (a + 2 * d + g)) / (8 * grid.cellsize)
    dz_dy = ((a + 2 * b + c) - (g + 2 * h + i)) / (8 * grid.cellsize)
    nodata = np.isnan(e)  # Horn's formula does not use the centre cell itself
    return np.where(nodata, np.nan, dz_dx), np.where(nodata, np.nan, dz_dy)


def slope_degrees(grid: Grid) -> np.ndarray:
    """Slope angle in degrees."""
    dz_dx, dz_dy = gradient(grid)
    return np.degrees(np.arctan(np.hypot(dz_dx, dz_dy)))


def aspect_degrees(grid: Grid) -> np.ndarray:
    """Downslope direction in degrees clockwise from north. NaN on flat cells."""
    dz_dx, dz_dy = gradient(grid)
    aspect = np.degrees(np.arctan2(-dz_dx, -dz_dy)) % 360.0
    return np.where((dz_dx == 0) & (dz_dy == 0), np.nan, aspect)


def curvature(grid: Grid) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (profile, plan, general) curvature in 1 / length unit.

    Profile curvature is measured along the slope direction and governs the
    acceleration of flow; plan curvature is measured along the contour and
    governs convergence. General curvature is their sum. On flat cells profile
    and plan curvature are 0.
    """
    z1, z2, z3, z4, z5, z6, z7, z8, z9 = _window(grid.z)
    L = grid.cellsize
    D = ((z4 + z6) / 2 - z5) / L**2
    E = ((z2 + z8) / 2 - z5) / L**2
    F = (-z1 + z3 + z7 - z9) / (4 * L**2)
    G = (-z4 + z6) / (2 * L)
    H = (z2 - z8) / (2 * L)
    g2h2 = G**2 + H**2
    with np.errstate(divide="ignore", invalid="ignore"):
        profile = np.where(g2h2 > 0, -2 * (D * G**2 + E * H**2 + F * G * H) / g2h2, 0.0)
        plan = np.where(g2h2 > 0, -2 * (D * H**2 + E * G**2 - F * G * H) / g2h2, 0.0)
    general = -2 * (D + E)
    nan = np.isnan(general)
    return np.where(nan, np.nan, profile), np.where(nan, np.nan, plan), general


def ruggedness_index(grid: Grid) -> np.ndarray:
    """Terrain Ruggedness Index: root of the summed squared differences
    between a cell and its eight neighbours, in elevation units."""
    a, b, c, d, e, f, g, h, i = _window(grid.z)
    return np.sqrt(sum((n - e) ** 2 for n in (a, b, c, d, f, g, h, i)))
