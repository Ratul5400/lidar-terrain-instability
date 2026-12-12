"""Flow routing on a digital elevation model.

fill_depressions     Priority-Flood, Barnes, Lehman and Mulla (2014)
d8_flow_direction    steepest descent to one of eight neighbours,
                     O'Callaghan and Mark (1984)
flow_accumulation    number of cells draining through each cell
wetness_index        topographic wetness index, Beven and Kirkby (1979)

The loops are plain Python. They are meant for a corridor clipped from a
LiDAR elevation model (up to roughly a million cells), not for a whole county.
For larger rasters use a compiled tool and read its output.
"""

from __future__ import annotations

import heapq
from typing import Optional

import numpy as np

from .grid import Grid

NEIGHBOURS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))


def fill_depressions(z: np.ndarray, epsilon: float = 0.0) -> np.ndarray:
    """Raise every depression to the level of its outlet.

    With epsilon > 0 each filled cell is raised a little above the cell it
    drains to, so filled areas keep a flow direction. epsilon is in elevation
    units; 1e-4 is a reasonable value for elevations in metres. Cells on the
    grid edge and cells next to NoData are treated as outlets.
    """
    z = np.asarray(z, dtype="float64")
    nrows, ncols = z.shape
    valid = ~np.isnan(z)
    padded = np.pad(valid, 1, constant_values=False)
    all_neighbours_valid = np.ones(z.shape, dtype=bool)
    for dr, dc in NEIGHBOURS:
        all_neighbours_valid &= padded[1 + dr : 1 + dr + nrows, 1 + dc : 1 + dc + ncols]
    seeds = valid & ~all_neighbours_valid

    filled = z.copy()
    closed = seeds.copy()
    heap = [(filled[r, c], int(r), int(c)) for r, c in zip(*np.nonzero(seeds))]
    heapq.heapify(heap)
    while heap:
        level, r, c = heapq.heappop(heap)
        for dr, dc in NEIGHBOURS:
            rr, cc = r + dr, c + dc
            if 0 <= rr < nrows and 0 <= cc < ncols and valid[rr, cc] and not closed[rr, cc]:
                closed[rr, cc] = True
                if filled[rr, cc] <= level:
                    filled[rr, cc] = level + epsilon
                heapq.heappush(heap, (filled[rr, cc], rr, cc))
    return filled


def d8_flow_direction(z: np.ndarray, cellsize: float) -> np.ndarray:
    """Index into NEIGHBOURS of the steepest downslope neighbour of each cell.

    -1 where no neighbour is lower (a pit, a flat or an outlet) and on NoData.
    """
    z = np.asarray(z, dtype="float64")
    nrows, ncols = z.shape
    padded = np.pad(z, 1, constant_values=np.nan)
    best = np.zeros(z.shape)
    direction = np.full(z.shape, -1, dtype=int)
    for k, (dr, dc) in enumerate(NEIGHBOURS):
        neighbour = padded[1 + dr : 1 + dr + nrows, 1 + dc : 1 + dc + ncols]
        drop = (z - neighbour) / (cellsize * (2**0.5 if dr and dc else 1.0))
        better = np.nan_to_num(drop, nan=-np.inf) > best
        best = np.where(better, drop, best)
        direction = np.where(better, k, direction)
    return np.where(np.isnan(z), -1, direction)


def flow_accumulation(z: np.ndarray, cellsize: float, direction: Optional[np.ndarray] = None) -> np.ndarray:
    """Number of cells draining through each cell, counting the cell itself.

    Pass a depression-filled surface (fill_depressions with epsilon > 0) to
    route flow through hollows instead of stopping in them.
    """
    z = np.asarray(z, dtype="float64")
    nrows, ncols = z.shape
    if direction is None:
        direction = d8_flow_direction(z, cellsize)
    flat_z = z.ravel()
    flat_dir = direction.ravel().tolist()
    order = np.argsort(-np.where(np.isnan(flat_z), -np.inf, flat_z), kind="stable").tolist()
    valid = (~np.isnan(flat_z)).tolist()
    acc = [1.0 if ok else float("nan") for ok in valid]
    offsets = [dr * ncols + dc for dr, dc in NEIGHBOURS]
    for index in order:
        if not valid[index]:
            break
        d = flat_dir[index]
        if d >= 0:
            acc[index + offsets[d]] += acc[index]
    return np.array(acc).reshape(nrows, ncols)


def specific_catchment_area(accumulation: np.ndarray, cellsize: float) -> np.ndarray:
    """Upslope area per unit contour width, in length units."""
    return accumulation * cellsize


def wetness_index(accumulation: np.ndarray, slope_deg: np.ndarray, cellsize: float, min_tan: float = 1e-3) -> np.ndarray:
    """Topographic wetness index ln(a / tan(slope)).

    tan(slope) is floored at min_tan so that flat cells stay finite.
    """
    tan_beta = np.maximum(np.tan(np.radians(slope_deg)), min_tan)
    return np.log(specific_catchment_area(accumulation, cellsize) / tan_beta)


def flow_products(grid: Grid, epsilon: float = 1e-4):
    """Convenience: (filled grid, flow direction, flow accumulation)."""
    filled = fill_depressions(grid.z, epsilon)
    direction = d8_flow_direction(filled, grid.cellsize)
    return grid.like(filled), direction, flow_accumulation(filled, grid.cellsize, direction)
