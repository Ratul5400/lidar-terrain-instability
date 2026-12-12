import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import terrain_instability as ti  # noqa: E402
from terrain_instability import sample  # noqa: E402

try:
    import rasterio  # noqa: F401

    HAVE_RASTERIO = True
except ImportError:
    HAVE_RASTERIO = False


def surface(fn, nrows=21, ncols=25, cellsize=2.0):
    """A grid of fn(x, y) with x east and y north, origin at the grid centre."""
    row, col = np.mgrid[0:nrows, 0:ncols].astype("float64")
    x = (col - (ncols - 1) / 2) * cellsize
    y = ((nrows - 1) / 2 - row) * cellsize
    return ti.Grid(fn(x, y), cellsize, xll=-ncols * cellsize / 2, yll=-nrows * cellsize / 2)


class DerivativeTests(unittest.TestCase):
    def test_plane_slope_is_exact_including_edges(self):
        g = surface(lambda x, y: 0.1 * x + 0.2 * y)
        expected = math.degrees(math.atan(math.hypot(0.1, 0.2)))
        np.testing.assert_allclose(ti.slope_degrees(g), expected, rtol=1e-10)
        dz_dx, dz_dy = ti.gradient(g)
        np.testing.assert_allclose(dz_dx, 0.1, rtol=1e-10)
        np.testing.assert_allclose(dz_dy, 0.2, rtol=1e-10)

    def test_aspect_points_downslope(self):
        np.testing.assert_allclose(ti.aspect_degrees(surface(lambda x, y: -0.1 * x)), 90.0)    # falls to the east
        np.testing.assert_allclose(ti.aspect_degrees(surface(lambda x, y: 0.1 * y)), 180.0)    # falls to the south
        self.assertTrue(np.all(np.isnan(ti.aspect_degrees(surface(lambda x, y: 0 * x + 5.0)))))

    def test_curvature_sign_convex_positive(self):
        dome = surface(lambda x, y: -(x**2 + y**2))
        profile, plan, general = ti.curvature(dome)
        inner = (slice(2, -2), slice(2, -2))
        off_centre = np.hypot(*np.mgrid[-10:11, -12:13])[inner] > 0
        np.testing.assert_allclose(general[inner], 4.0, rtol=1e-9)
        np.testing.assert_allclose(profile[inner][off_centre], 2.0, rtol=1e-9)
        np.testing.assert_allclose(plan[inner][off_centre], 2.0, rtol=1e-9)
        bowl = surface(lambda x, y: x**2 + y**2)
        self.assertTrue(np.all(ti.curvature(bowl)[2][inner] < 0))

    def test_curvature_separates_profile_from_plan(self):
        # A ridge-like parabolic cylinder curved only along its slope direction.
        g = surface(lambda x, y: -((x + y + 200.0) ** 2))
        profile, plan, general = ti.curvature(g)
        inner = (slice(2, -2), slice(2, -2))
        np.testing.assert_allclose(profile[inner], 4.0, rtol=1e-9)
        np.testing.assert_allclose(plan[inner], 0.0, atol=1e-9)
        np.testing.assert_allclose(general, profile + plan, atol=1e-9)

    def test_ruggedness(self):
        self.assertTrue(np.allclose(ti.ruggedness_index(surface(lambda x, y: 0 * x + 3.0)), 0.0))
        g = surface(lambda x, y: 0.5 * x, cellsize=1.0)
        np.testing.assert_allclose(ti.ruggedness_index(g), math.sqrt(6 * 0.25))

    def test_nodata_propagates_to_neighbours_only(self):
        g = surface(lambda x, y: 0.1 * x)
        g.z[10, 10] = np.nan
        s = ti.slope_degrees(g)
        self.assertTrue(np.isnan(s[9:12, 9:12]).all())
        self.assertEqual(int(np.isnan(s).sum()), 9)


class HydrologyTests(unittest.TestCase):
    def test_fill_raises_pit_to_its_outlet(self):
        z = np.full((7, 7), 10.0)
        z[3, 3] = 2.0
        z[3, 4] = 6.0          # lower saddle, but still enclosed by 10s
        filled = ti.fill_depressions(z)
        self.assertEqual(filled[3, 3], 10.0)
        self.assertEqual(filled[3, 4], 10.0)
        self.assertTrue(np.array_equal(filled >= z, np.ones_like(z, dtype=bool)))

    def test_fill_leaves_draining_surface_alone(self):
        g = surface(lambda x, y: 0.1 * x + 0.05 * y)
        np.testing.assert_array_equal(ti.fill_depressions(g.z), g.z)

    def test_epsilon_fill_gives_every_interior_cell_a_direction(self):
        g = sample.synthetic_dem(40, 50)
        g.z[20, 25] -= 5.0
        filled = ti.fill_depressions(g.z, 1e-4)
        direction = ti.d8_flow_direction(filled, g.cellsize)
        self.assertTrue(np.all(direction[1:-1, 1:-1] >= 0))

    def test_accumulation_on_a_plane(self):
        g = surface(lambda x, y: -0.1 * x, nrows=6, ncols=8)   # falls to the east
        acc = ti.flow_accumulation(g.z, g.cellsize)
        np.testing.assert_array_equal(acc, np.tile(np.arange(1, 9), (6, 1)))

    def test_accumulation_conserves_cells(self):
        g = sample.synthetic_dem(40, 50)
        _, direction, acc = ti.flow_products(g)
        outlets = direction < 0
        self.assertEqual(acc[outlets].sum(), g.z.size)

    def test_wetness_index(self):
        acc = np.array([[1.0, 10.0, 100.0]] * 3)
        slope = np.full((3, 3), 45.0)
        twi = ti.wetness_index(acc, slope, 2.0)
        np.testing.assert_allclose(twi[0], np.log(np.array([2.0, 20.0, 200.0])))
        self.assertTrue(np.isfinite(ti.wetness_index(acc, np.zeros((3, 3)), 2.0)).all())


class StabilityTests(unittest.TestCase):
    def test_dry_cohesionless_slope(self):
        soil = ti.SoilParameters(cohesion_kpa=0.0, friction_angle_deg=35.0, depth_m=1.5)
        fs = ti.factor_of_safety(np.array([20.0, 35.0, 45.0]), 0.0, soil)
        np.testing.assert_allclose(fs, math.tan(math.radians(35)) / np.tan(np.radians([20.0, 35.0, 45.0])))
        self.assertAlmostEqual(fs[1], 1.0)

    def test_saturation_and_cohesion(self):
        soil = ti.SoilParameters(0.0, 35.0, 1.5, unit_weight_kn_m3=18.0)
        dry = ti.factor_of_safety(np.array([25.0]), 0.0, soil)[0]
        wet = ti.factor_of_safety(np.array([25.0]), 1.0, soil)[0]
        self.assertAlmostEqual(wet / dry, 1 - 9.81 / 18.0)
        cohesive = ti.SoilParameters(5.0, 35.0, 1.5)
        beta = math.radians(25.0)
        expected = dry + 5.0 / (18.0 * 1.5 * math.sin(beta) * math.cos(beta))
        self.assertAlmostEqual(ti.factor_of_safety(np.array([25.0]), 0.0, cohesive)[0], expected)

    def test_flat_ground_and_nodata(self):
        soil = ti.SoilParameters(2.0, 30.0, 1.0)
        fs = ti.factor_of_safety(np.array([0.0, np.nan]), 0.5, soil)
        self.assertTrue(np.isinf(fs[0]))
        self.assertTrue(np.isnan(fs[1]))

    def test_wetness_is_capped(self):
        acc = np.array([1.0, 1000.0])
        w = ti.steady_state_wetness(acc, np.array([30.0, 30.0]), 2.0, recharge_m_day=0.05, transmissivity_m2_day=10.0)
        self.assertAlmostEqual(w[0], 0.05 * 2.0 / (10.0 * 0.5))
        self.assertEqual(w[1], 1.0)

    def test_classify(self):
        labels = ti.classify(np.array([0.8, 1.0, 1.3, 2.0, np.nan]), (1.0, 1.5), ("A", "B", "C"))
        self.assertEqual(labels, ["A", "B", "B", "C", "NOT_EVALUATED"])
        with self.assertRaises(ValueError):
            ti.classify(np.array([1.0]), (1.0, 1.5), ("A", "B"))


class ChangeTests(unittest.TestCase):
    def test_volumes_and_level_of_detection(self):
        earlier = ti.Grid(np.zeros((10, 10)), 2.0)
        z = np.zeros((10, 10))
        z[2:4, 2:4] = -1.0     # 4 cells lowered by 1.0
        z[6:8, 6:9] = 0.5      # 6 cells raised by 0.5
        z[0, 0] = 0.05         # below the level of detection
        result = ti.dem_of_difference(ti.Grid(z, 2.0), earlier, 0.05, 0.05)
        self.assertAlmostEqual(result.level_of_detection, 1.96 * math.sqrt(0.005))
        self.assertAlmostEqual(result.lowering_volume, 4 * 1.0 * 4.0)
        self.assertAlmostEqual(result.raising_volume, 6 * 0.5 * 4.0)
        self.assertAlmostEqual(result.net_volume, 12.0 - 16.0)
        self.assertAlmostEqual(result.lowering_area, 16.0)
        self.assertFalse(result.significant[0, 0])
        self.assertEqual(result.significant_difference().z[0, 0], 0.0)

    def test_misaligned_grids_rejected(self):
        with self.assertRaises(ti.GridError):
            ti.dem_of_difference(ti.Grid(np.zeros((5, 5)), 2.0), ti.Grid(np.zeros((5, 5)), 1.0), 0.1, 0.1)

    def test_noise_alone_is_not_reported(self):
        rng = np.random.default_rng(0)
        a = ti.Grid(rng.normal(0, 0.03, (100, 100)), 1.0)
        b = ti.Grid(rng.normal(0, 0.03, (100, 100)), 1.0)
        result = ti.dem_of_difference(a, b, 0.03, 0.03, t=3.0)
        self.assertLess(result.significant.mean(), 0.01)


class CorridorTests(unittest.TestCase):
    def test_stations(self):
        m, x, y, tx, ty = ti.stations([(0, 0), (10, 0), (10, 5)], 4.0)
        np.testing.assert_allclose(m, [0, 4, 8, 12, 15])
        np.testing.assert_allclose(x, [0, 4, 8, 10, 10])
        np.testing.assert_allclose(y, [0, 0, 0, 2, 5])
        np.testing.assert_allclose(ty[-1], 1.0)

    def test_bilinear_sampling_of_a_plane_is_exact(self):
        g = surface(lambda x, y: 0.3 * x - 0.2 * y + 7.0)
        m, values = ti.corridor_sample(g, [(-20, -15), (5, 3), (18, 12)], 1.5)
        _, x, y, _, _ = ti.stations([(-20, -15), (5, 3), (18, 12)], 1.5)
        np.testing.assert_allclose(values, 0.3 * x - 0.2 * y + 7.0, rtol=1e-10)

    def test_corridor_width_finds_what_the_centerline_misses(self):
        z = np.zeros((40, 40))
        z[:, 26:30] = 30.0     # a steep band 6 to 10 cells east of the line
        g = ti.Grid(z, 1.0)
        line = [(20.5, 2.0), (20.5, 38.0)]
        _, on_line = ti.corridor_sample(g, line, 2.0)
        _, in_corridor = ti.corridor_sample(g, line, 2.0, half_width=8.0, stat="max")
        self.assertEqual(on_line.max(), 0.0)
        self.assertEqual(in_corridor.min(), 30.0)

    def test_outside_grid_is_nan(self):
        g = ti.Grid(np.ones((10, 10)), 1.0)
        _, values = ti.corridor_sample(g, [(-5, 5), (5, 5)], 1.0, half_width=2.0)
        self.assertTrue(np.isnan(values[0]))
        self.assertEqual(values[-1], 1.0)

    def test_events(self):
        m = np.array([0.0, 10.0, 20.0, 30.0, 40.0])
        events = ti.to_events("R1", m, ["LOW", "LOW", "HIGH", "HIGH", "LOW"])
        self.assertEqual(events, [("R1", 0.0, 15.0, "LOW"), ("R1", 15.0, 35.0, "HIGH"), ("R1", 35.0, 40.0, "LOW")])


class IOTests(unittest.TestCase):
    def test_ascii_round_trip(self):
        g = sample.synthetic_dem(12, 15)
        g.z[3, 4] = np.nan
        g.xll, g.yll = 500000.0, 3300000.0
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dem.asc"
            ti.write_ascii_grid(path, g)
            back = ti.read_ascii_grid(path)
        self.assertTrue(back.aligned_with(g))
        self.assertTrue(np.isnan(back.z[3, 4]))
        np.testing.assert_allclose(np.nan_to_num(back.z), np.nan_to_num(g.z), atol=1e-4)

    @unittest.skipUnless(HAVE_RASTERIO, "rasterio not installed")
    def test_geotiff_round_trip(self):
        g = sample.synthetic_dem(12, 15)
        g.z[0, 0] = np.nan
        g.xll, g.yll = 500000.0, 3300000.0
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dem.tif"
            ti.write_geotiff(path, g, crs="EPSG:32615")
            back = ti.read_geotiff(path)
        self.assertTrue(back.aligned_with(g))
        self.assertTrue(np.isnan(back.z[0, 0]))
        np.testing.assert_allclose(np.nan_to_num(back.z), np.nan_to_num(g.z), atol=1e-3)


class SyntheticSceneTests(unittest.TestCase):
    def test_slide_is_detected_on_the_route(self):
        earlier = sample.synthetic_dem()
        later = sample.synthetic_later_survey(earlier)
        result = ti.dem_of_difference(later, earlier, 0.03, 0.03, t=3.0)
        self.assertGreater(result.lowering_volume, 100.0)
        m, change = ti.corridor_sample(result.significant_difference().like(np.abs(result.significant_difference().z)),
                                       sample.synthetic_route(), 2.0, half_width=10.0, stat="max")
        self.assertGreater(change.max(), 0.5)
        self.assertEqual(change[0], 0.0)


if __name__ == "__main__":
    unittest.main()
