import unittest
from math import sqrt

import numpy as np

from asian_options.coupling import CoupledGridSampler
from asian_options.monte_carlo import MonteCarloEstimate, base_case_pricer


class CoupledGridSamplerTests(unittest.TestCase):
    def test_subsampled_spots_match_coarse_gbm_with_summed_shocks(self) -> None:
        model = base_case_pricer().model
        shocks = np.array([[0.3, -1.2, 0.8, 0.4, -0.5, 0.7], [-1, 1, 0.5, 0, 1, -0.2]])
        fine = model.paths_from_shocks(shocks)
        coarse_shocks = (shocks[:, ::2] + shocks[:, 1::2]) / sqrt(2)
        coarse = model.paths_from_shocks(coarse_shocks)

        np.testing.assert_allclose(fine[:, ::2], coarse, rtol=0, atol=1e-12)

    def test_level_zero_and_correction_match_direct_samples(self) -> None:
        pricer = base_case_pricer()
        pilot = CoupledGridSampler(pricer, n_paths=7, batch_size=4)
        for coarse in (None, 2):
            with self.subTest(coarse=coarse):
                rng = np.random.Generator(np.random.PCG64(109))
                fine = pricer.model.paths_from_shocks(rng.standard_normal((7, 4)))
                expected = pricer.discounted_payoffs(fine)
                if coarse is not None:
                    expected -= pricer.discounted_payoffs(fine[:, ::2])

                rng = np.random.Generator(np.random.PCG64(109))
                result, _ = pilot.measure_level(rng, fine_intervals=4, coarse_intervals=coarse)
                self.assertEqual(result, MonteCarloEstimate.from_discounted_payoffs(expected))

    def test_diagnostic_uses_shared_fine_and_rowwise_difference(self) -> None:
        pricer = base_case_pricer()
        pilot = CoupledGridSampler(pricer, n_paths=7, batch_size=4)
        fine_seed, coarse_seed = np.random.SeedSequence(109).spawn(2)

        def generator(seed: np.random.SeedSequence) -> np.random.Generator:
            return np.random.Generator(np.random.PCG64(seed))

        fine = pricer.model.paths_from_shocks(generator(fine_seed).standard_normal((7, 4)))
        independent_shocks = generator(coarse_seed).standard_normal((7, 2))
        fine_payoffs = pricer.discounted_payoffs(fine)
        coupled_coarse = pricer.discounted_payoffs(fine[:, ::2])
        independent_coarse = pricer.discounted_payoffs_from_shocks(independent_shocks)

        results = pilot.compare_corrections(
            generator(fine_seed), generator(coarse_seed), coarse_intervals=2
        )
        expected = (
            fine_payoffs - coupled_coarse,
            fine_payoffs - independent_coarse,
            independent_coarse - coupled_coarse,
        )
        for result, values in zip(results, expected, strict=True):
            self.assertAlmostEqual(result.price, values.mean(), delta=1e-13)
            self.assertAlmostEqual(result.sample_variance, values.var(ddof=1), delta=1e-13)
            self.assertAlmostEqual(result.standard_error, values.std(ddof=1) / sqrt(7), delta=1e-13)
