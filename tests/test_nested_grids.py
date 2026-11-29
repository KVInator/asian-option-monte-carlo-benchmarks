import unittest
from dataclasses import replace
from math import exp

import numpy as np

from asian_options.grids import NestedGridStudy
from asian_options.monte_carlo import MonteCarloEstimate, base_case_pricer


class NestedGridStudyTests(unittest.TestCase):
    def test_supplied_paths_give_signed_corrections_and_paired_error(self) -> None:
        pilot = NestedGridStudy(base_case_pricer(), interval_counts=(1, 2))
        fine_paths = np.array([[100, 110, 140], [100, 130, 140]], dtype=np.float64)
        differences = pilot.corrections(fine_paths)

        expected_error = 5 * exp(-0.05)
        np.testing.assert_allclose(
            differences, [[-expected_error], [expected_error]], rtol=0, atol=1e-12
        )
        estimate = MonteCarloEstimate.from_discounted_payoffs(differences[:, 0])
        self.assertAlmostEqual(estimate.price, 0, delta=1e-12)
        self.assertAlmostEqual(estimate.sample_variance, 50 * exp(-0.10), delta=1e-12)
        self.assertAlmostEqual(estimate.standard_error, expected_error, delta=1e-12)

    def test_constant_paths_have_zero_corrections_on_all_grids(self) -> None:
        pilot = NestedGridStudy(base_case_pricer(), interval_counts=(8, 16, 32, 64, 128, 256))
        fine_paths = np.broadcast_to(np.array([[90.0], [110.0]]), (2, 257))

        np.testing.assert_array_equal(pilot.corrections(fine_paths), np.zeros((2, 5)))

    def test_batches_with_partial_final_batch_reproduce_single_batch(self) -> None:
        pilot = NestedGridStudy(base_case_pricer(), interval_counts=(1, 2, 4))
        batched = pilot.run(n_paths=11, batch_size=4, seed=105)
        single_batch = pilot.run(n_paths=11, batch_size=11, seed=105)

        self.assertEqual([replace(summary, batch_size=11) for summary in batched], single_batch)
