import unittest
from math import exp, sqrt

import numpy as np

from asian_options.gbm import RiskNeutralGBM
from asian_options.monte_carlo import MonteCarloEstimate, PlainAsianMonteCarlo


class MonteCarloEstimateTests(unittest.TestCase):
    def test_matches_hand_calculated_statistics(self) -> None:
        result = MonteCarloEstimate.from_discounted_payoffs([0, 2, 4, 6])

        standard_error = sqrt(5 / 3)
        self.assertEqual(result.price, 3)
        self.assertAlmostEqual(result.sample_standard_deviation**2, 20 / 3, delta=1e-12)
        self.assertAlmostEqual(result.standard_error, standard_error, delta=1e-12)
        np.testing.assert_allclose(
            result.sampling_interval_95,
            (3 - 1.96 * standard_error, 3 + 1.96 * standard_error),
            rtol=0,
            atol=1e-12,
        )

    def test_rejects_invalid_payoff_samples(self) -> None:
        for payoffs in ([1], [[1, 2]], [1, np.nan], [1, 2j]):
            with self.subTest(payoffs=payoffs):
                with self.assertRaises(ValueError):
                    MonteCarloEstimate.from_discounted_payoffs(payoffs)


class MonteCarloPricingTests(unittest.TestCase):
    def test_constant_spot_has_deterministic_discounted_value(self) -> None:
        model = RiskNeutralGBM(
            initial_spot=110, rate=0.05, dividend_yield=0.05, volatility=0, maturity=1
        )
        rng = np.random.Generator(np.random.PCG64(44))
        result = PlainAsianMonteCarlo(model=model, strike=100).estimate(
            rng, n_paths=32, n_intervals=64
        )

        expected = 9.51229424500714
        self.assertAlmostEqual(result.price, expected, delta=1e-12)
        self.assertAlmostEqual(result.sample_standard_deviation, 0, delta=1e-12)
        self.assertAlmostEqual(result.standard_error, 0, delta=1e-12)
        np.testing.assert_allclose(
            result.sampling_interval_95, (expected, expected), rtol=0, atol=1e-12
        )

    def test_requires_paths_and_time_intervals(self) -> None:
        model = RiskNeutralGBM(
            initial_spot=100, rate=0.05, dividend_yield=0.02, volatility=0.20, maturity=1
        )
        pricer = PlainAsianMonteCarlo(model=model, strike=100)
        rng = np.random.Generator(np.random.PCG64(44))
        with self.assertRaisesRegex(ValueError, "at least two paths"):
            pricer.estimate(rng, n_paths=1, n_intervals=64)
        with self.assertRaisesRegex(ValueError, "at least one time interval"):
            pricer.estimate(rng, n_paths=2, n_intervals=0)

    def test_european_terminal_payoff_against_black_scholes(self) -> None:
        model = RiskNeutralGBM(
            initial_spot=100, rate=0.05, dividend_yield=0.02, volatility=0.20, maturity=1
        )
        rng = np.random.Generator(np.random.PCG64(43))
        shocks = rng.standard_normal(size=(65_536, 64))
        terminal_spots = model.paths_from_shocks(shocks)[:, -1]
        payoffs = exp(-model.rate * model.maturity) * np.maximum(terminal_spots - 100, 0)
        result = MonteCarloEstimate.from_discounted_payoffs(payoffs)

        reference = 9.22700550815404
        discrepancy = (result.price - reference) / result.standard_error
        print(
            f"European check (65,536 paths, seed 43). Price = {result.price:.8f}, "
            f"standard error = {result.standard_error:.8f}, "
            f"discrepancy = {discrepancy:+.4f} SE.",
            flush=True,
        )
        self.assertLessEqual(abs(discrepancy), 4)
