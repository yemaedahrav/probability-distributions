import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.integrate import dblquad, quad

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sampling.experiments import BINS_1D, BINS_2D
from sampling.potentials import K1, K2, RANGE, U1, U2, normalisation, unnorm
from sampling.samplers import metropolis, naive_mc, rejection


class BoundedDensityTests(unittest.TestCase):
    def test_histogram_bins_resolve_ripples(self):
        span = 2 * RANGE
        self.assertLessEqual(span / BINS_1D, (2 * np.pi / max(K1, K2)) / 3)
        self.assertLessEqual(span / BINS_2D[0], (2 * np.pi / K1) / 3)
        self.assertLessEqual(span / BINS_2D[1], (2 * np.pi / K2) / 3)

    def test_normalization_and_support(self):
        self.assertAlmostEqual(quad(U1, -1, 1, limit=200)[0], 1.0, places=7)
        self.assertAlmostEqual(
            dblquad(lambda y, x: U2(x, y), -1, 1, -1, 1)[0], 1.0, places=7
        )
        self.assertEqual(U1(1.01), 0.0)
        self.assertEqual(U1(-1.01), 0.0)
        self.assertEqual(U2(0, 1.01), 0.0)
        self.assertEqual(U2(-1.01, 0), 0.0)
        grid = np.linspace(-1, 1, 101)
        self.assertTrue(np.all(U1(grid) >= 0))
        self.assertTrue(np.all(U2(grid[:, None], grid[None, :]) >= 0))

    def test_quadratic_ripple_values(self):
        x, y = 0.25, -0.5
        raw1 = 16 * (1 - x**2) + 0.8 * (2 + np.cos(100 * x) + np.sin(80 * x))
        raw2 = 16 * (2 - x**2 - y**2) + 0.8 * (2 + np.cos(100 * x) + np.sin(80 * y))
        self.assertAlmostEqual(float(U1(x)), raw1 / normalisation(1))
        self.assertAlmostEqual(float(U2(x, y)), raw2 / normalisation(2))
        np.testing.assert_allclose(unnorm(np.array([[x, y]])), [raw2])
        self.assertGreater(U1(0), U1(1))
        self.assertGreater(U2(0, 0), U2(1, 1))

    def test_samplers_match_target_moment(self):
        expected = {
            1: quad(lambda x: x**2 * U1(x), -1, 1, limit=200)[0],
            2: dblquad(lambda y, x: x**2 * U2(x, y), -1, 1, -1, 1)[0],
        }
        for d in (1, 2):
            for sampler in (rejection, naive_mc, metropolis):
                with self.subTest(dimension=d, sampler=sampler.__name__):
                    points, weights = sampler(50000, d, np.random.default_rng(42))
                    self.assertTrue(np.all(np.abs(points) <= 1))
                    self.assertAlmostEqual(
                        np.average(points[:, 0] ** 2, weights=weights), expected[d], delta=0.02
                    )


if __name__ == "__main__":
    unittest.main()
