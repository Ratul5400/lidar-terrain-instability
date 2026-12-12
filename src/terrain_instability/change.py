"""Ground-surface change between two LiDAR surveys.

A DEM of difference (later minus earlier) is thresholded at a level of
detection so that survey noise is not reported as ground movement:

    LoD = t * sqrt(sigma_new^2 + sigma_old^2)

where sigma is the vertical error of each survey (one standard deviation) and
t is the critical value for the chosen confidence (1.96 for 95 percent).
See Brasington, Langham and Rumsby (2003) and Wheaton et al. (2010).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .grid import Grid, GridError


@dataclass
class ChangeResult:
    difference: Grid          # later minus earlier, all cells
    level_of_detection: float
    significant: np.ndarray   # True where |difference| exceeds the level of detection
    lowering_volume: float    # volume of significant lowering (positive number)
    raising_volume: float     # volume of significant raising
    lowering_area: float
    raising_area: float

    @property
    def net_volume(self) -> float:
        return self.raising_volume - self.lowering_volume

    def significant_difference(self) -> Grid:
        """The difference grid with changes below the level of detection set to 0."""
        d = self.difference.z
        return self.difference.like(np.where(np.isnan(d), np.nan, np.where(self.significant, d, 0.0)))


def dem_of_difference(later: Grid, earlier: Grid, sigma_later: float, sigma_earlier: float, t: float = 1.96) -> ChangeResult:
    """Difference two aligned elevation grids and keep the detectable change.

    Volumes are in elevation unit x cell area. Both grids must share the same
    extent, cell size and vertical datum; co-register them first.
    """
    if not later.aligned_with(earlier):
        raise GridError("the two grids do not share extent and cell size; resample one to the other first")
    if sigma_later < 0 or sigma_earlier < 0:
        raise ValueError("survey errors must be non-negative")
    diff = later.z - earlier.z
    lod = t * float(np.hypot(sigma_later, sigma_earlier))
    significant = np.abs(np.nan_to_num(diff, nan=0.0)) > lod
    cell_area = later.cellsize**2
    lowering = significant & (diff < 0)
    raising = significant & (diff > 0)
    return ChangeResult(
        difference=later.like(diff),
        level_of_detection=lod,
        significant=significant,
        lowering_volume=float(-diff[lowering].sum() * cell_area),
        raising_volume=float(diff[raising].sum() * cell_area),
        lowering_area=float(lowering.sum() * cell_area),
        raising_area=float(raising.sum() * cell_area),
    )
