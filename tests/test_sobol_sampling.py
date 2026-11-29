import unittest
from math import sqrt
from statistics import NormalDist

import numpy as np

from asian_options.monte_carlo import base_case_pricer
from asian_options.sampling import (
    Replication,
    ReplicationSummary,
    SamplingMethod,
    midpoint_normal_shocks,
    replication_generator,
    run_pilot,
)


class ScrambledSobolPilotTests(unittest.TestCase):
    def test_recorded_key_replays_the_design_and_price(self) -> None:
        pricer = base_case_pricer()
        runs = run_pilot(
            pricer, path_counts=(8, 16), n_intervals=64, n_replications=2, root_seed=108
        )
        self.assertEqual([run.spawn_key for run in runs], [(i,) for i in range(8)])
        run = next(run for run in runs if run.method is SamplingMethod.SCRAMBLED_SOBOL)

        rng = replication_generator(run.root_seed, run.spawn_key)
        shocks = run.method.normal_shocks(rng, n_paths=run.n_paths, n_intervals=run.n_intervals)
        replay_rng = replication_generator(run.root_seed, run.spawn_key)
        replay = run.method.normal_shocks(
            replay_rng, n_paths=run.n_paths, n_intervals=run.n_intervals
        )
        self.assertEqual(shocks.shape, (run.n_paths, run.n_intervals))
        np.testing.assert_array_equal(shocks, replay)
        self.assertEqual(pricer.discounted_payoffs_from_shocks(replay).mean(), run.price)

    def test_distinct_child_keys_yield_distinct_designs(self) -> None:
        method = SamplingMethod.SCRAMBLED_SOBOL
        first = method.normal_shocks(replication_generator(108, (48,)), n_paths=8, n_intervals=64)
        second = method.normal_shocks(replication_generator(108, (49,)), n_paths=8, n_intervals=64)
        self.assertFalse(np.array_equal(first, second))

    def test_non_power_of_two_is_rejected(self) -> None:
        rng = replication_generator(108, (48,))
        with self.assertRaisesRegex(ValueError, "power of two"):
            SamplingMethod.SCRAMBLED_SOBOL.normal_shocks(rng, n_paths=7, n_intervals=64)

    def test_midpoint_transform_is_finite_at_both_digital_extremes(self) -> None:
        points = np.array([0.0, 0.5, 1.0 - 2.0**-30])
        shocks = midpoint_normal_shocks(points)
        cdf_inverse = NormalDist().inv_cdf
        half_cell = 2.0**-31
        expected = [
            cdf_inverse(half_cell),
            cdf_inverse(0.5 + half_cell),
            cdf_inverse(1.0 - half_cell),
        ]
        self.assertTrue(np.isfinite(shocks).all())
        np.testing.assert_allclose(shocks, expected, rtol=0, atol=1e-14)

    def test_summary_matches_hand_calculation(self) -> None:
        runs = [
            Replication(
                method=SamplingMethod.SCRAMBLED_SOBOL,
                n_paths=1024,
                n_intervals=64,
                replication_id=i + 1,
                root_seed=108,
                spawn_key=(48 + i,),
                bit_generator="PCG64",
                price=price,
                compute_seconds=float(i + 1),
            )
            for i, price in enumerate([1.0] * 8 + [3.0] * 8)
        ]
        summary = ReplicationSummary.from_replications(runs)
        self.assertEqual(summary.mean_price, 2)
        self.assertAlmostEqual(summary.estimate_sd, 4 / sqrt(15), delta=1e-14)
        self.assertAlmostEqual(summary.grand_mean_se, 1 / sqrt(15), delta=1e-14)
        half_width = 2.131449545559323 / sqrt(15)  # 97.5th percentile with 15 degrees of freedom.
        np.testing.assert_allclose(
            summary.interval_95, (2 - half_width, 2 + half_width), rtol=0, atol=1e-12
        )
        self.assertEqual(summary.median_compute_seconds, 8.5)
