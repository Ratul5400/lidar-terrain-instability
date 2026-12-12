"""Screen a synthetic pipeline corridor for terrain instability.

Run from the repository root:  python examples/run_example.py
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import terrain_instability as ti  # noqa: E402
from terrain_instability import sample  # noqa: E402

# Example values only. Replace with parameters you can justify for the soils
# on your route, and say where they come from.
SOIL = ti.SoilParameters(cohesion_kpa=4.0, friction_angle_deg=32.0, depth_m=1.5, unit_weight_kn_m3=18.0)
RECHARGE_M_DAY = 0.05
TRANSMISSIVITY_M2_DAY = 15.0
FS_BREAKS = (1.0, 1.5)
FS_LABELS = ("FS_BELOW_1.0", "FS_1.0_TO_1.5", "FS_ABOVE_1.5")
HALF_WIDTH_M = 15.0
STEP_M = 5.0


def main() -> None:
    dem = sample.synthetic_dem()
    route = sample.synthetic_route()
    print(f"Synthetic DEM: {dem.nrows} x {dem.ncols} cells of {dem.cellsize:g} m")

    slope = ti.slope_degrees(dem)
    _, _, acc = ti.flow_products(dem)
    twi = ti.wetness_index(acc, slope, dem.cellsize)
    wet = ti.steady_state_wetness(acc, slope, dem.cellsize, RECHARGE_M_DAY, TRANSMISSIVITY_M2_DAY)
    fs = ti.factor_of_safety(slope, wet, SOIL)
    print(f"Slope: median {np.median(slope):.1f} deg, maximum {slope.max():.1f} deg")
    print(f"Topographic wetness index: {twi.min():.1f} to {twi.max():.1f}")
    print(f"Cells with factor of safety below 1.0: {(fs < 1.0).mean():.1%} (example soil parameters)")

    m, slope_max = ti.corridor_sample(dem.like(slope), route, STEP_M, HALF_WIDTH_M, "max")
    _, fs_min = ti.corridor_sample(dem.like(np.minimum(fs, 99.0)), route, STEP_M, HALF_WIDTH_M, "min")
    events = ti.to_events("SYN-001", m, ti.classify(fs_min, FS_BREAKS, FS_LABELS))
    print(f"\nRoute: {m[-1]:.0f} m, sampled every {STEP_M:g} m across a {2 * HALF_WIDTH_M:g} m corridor")
    print(f"Steepest slope in the corridor: {slope_max.max():.1f} deg at {m[np.argmax(slope_max)]:.0f} m")
    print("Lowest factor of safety in the corridor, by stretch")
    for route_id, a, b, label in events:
        print(f"  {a:7.1f} to {b:7.1f} m  {label}")

    later = sample.synthetic_later_survey(dem)
    change = ti.dem_of_difference(later, dem, sigma_later=0.03, sigma_earlier=0.03, t=3.0)
    print(f"\nChange between surveys (level of detection {change.level_of_detection:.2f} m)")
    print(f"  lowering: {change.lowering_volume:8.1f} m3 over {change.lowering_area:7.0f} m2")
    print(f"  raising:  {change.raising_volume:8.1f} m3 over {change.raising_area:7.0f} m2")
    magnitude = change.significant_difference()
    _, moved = ti.corridor_sample(magnitude.like(np.abs(magnitude.z)), route, STEP_M, HALF_WIDTH_M, "max")
    affected = m[moved > 0]
    if affected.size:
        print(f"  detectable change within the corridor from {affected.min():.0f} to {affected.max():.0f} m, "
              f"up to {moved.max():.2f} m")

    out = ROOT / "data" / "synthetic_fs_events.csv"
    ti.write_events_csv(out, events, "fs_class")
    ti.write_ascii_grid(ROOT / "data" / "synthetic_dem.asc", dem, fmt="%.2f")
    print(f"\nWrote {out.relative_to(ROOT)} and data/synthetic_dem.asc")


if __name__ == "__main__":
    main()
