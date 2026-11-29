import unittest
from math import exp, sqrt

import numpy as np

from asian_options.grids import NestedGridStudy
from asian_options.monte_carlo import MonteCarloEstimate, base_case_pricer
from asian_options.multilevel import LevelMeasurement, MultilevelRun, allocate_counts


class MultilevelMonteCarloTests(unittest.TestCase):
    def test_nested_payoffs_telescope_on_the_supplied_path(self) -> None:
        pricer = base_case_pricer()
        path = np.array([[100.0, 108.0, 100.0, 112.0, 120.0]])
        initial = pricer.discounted_payoffs(path[:, ::4])[0]
        corrections = NestedGridStudy(pricer, (1, 2, 4)).corrections(path)[0]
        discount = exp(-0.05)

        self.assertAlmostEqual(initial, 10 * discount, delta=1e-12)
        np.testing.assert_allclose(corrections, [-5 * discount, 2.5 * discount], rtol=0, atol=1e-12)
        self.assertAlmostEqual(initial + corrections.sum(), 7.5 * discount, delta=1e-12)
        self.assertAlmostEqual(
            initial + corrections.sum(), pricer.discounted_payoffs(path)[0], delta=1e-12
        )

    def test_allocation_and_sampling_errors_match_hand_calculation(self) -> None:
        # S = sqrt(9 * 4) + sqrt(0.5 * 8) = 8. The count numerators are 12 and 2.
        counts = allocate_counts((9, 0.5), (4, 8), eps=0.06)
        self.assertEqual(counts, (3334, 556))

        estimate = MonteCarloEstimate.from_sample_statistics
        pilot = (
            LevelMeasurement(None, 4, 2048, (0, 0), estimate(0, 3, 2048), 0),
            LevelMeasurement(4, 8, 2048, (0, 1), estimate(0, sqrt(0.5), 2048), 0),
        )
        production = (
            LevelMeasurement(None, 4, counts[0], (1, 0), estimate(4, 2, counts[0]), 0),
            LevelMeasurement(4, 8, counts[1], (1, 1), estimate(-0.125, 1, counts[1]), 0),
        )
        run = MultilevelRun(pilot, production, pilot_seconds=0, production_seconds=0)
        self.assertEqual(run.price, 3.875)
        self.assertAlmostEqual(run.predicted_se, sqrt(9 / 3334 + 0.5 / 556), delta=1e-14)
        self.assertAlmostEqual(run.realized_se, sqrt(4 / 3334 + 1 / 556), delta=1e-14)
        self.assertAlmostEqual(production[1].variance_contribution, 1 / 556, delta=1e-14)

    def test_zero_variance_levels_receive_the_floor(self) -> None:
        self.assertEqual(allocate_counts((4, 0), (4, 8), eps=0.05), (1600, 256))
        self.assertEqual(allocate_counts((0, 0), (4, 8), eps=0.05), (256, 256))
