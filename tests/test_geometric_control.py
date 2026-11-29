import unittest
from dataclasses import replace
from math import exp

import numpy as np

from asian_options.control import ControlledAsianMonteCarlo, FittedControlVariate
from asian_options.geometric import GeometricAsianControl
from asian_options.monte_carlo import MonteCarloEstimate, base_case_pricer


class GeometricAsianControlTests(unittest.TestCase):
    def setUp(self) -> None:
        self.pricer = base_case_pricer()

    def test_one_interval_log_variance(self) -> None:
        model = self.pricer.model
        control = GeometricAsianControl(model, self.pricer.strike, n_intervals=1)
        _, variance = control.log_moments()
        self.assertAlmostEqual(variance, model.volatility**2 * model.maturity / 4, delta=1e-15)

    def test_base_case_64_interval_value(self) -> None:
        control = GeometricAsianControl(self.pricer.model, self.pricer.strike, n_intervals=64)
        self.assertAlmostEqual(control.expected_payoff(), 4.985604174896, delta=1e-12)

    def test_zero_volatility_expectation_matches_deterministic_payoff(self) -> None:
        model = replace(self.pricer.model, volatility=0.0)
        control = GeometricAsianControl(model, self.pricer.strike, n_intervals=64)
        paths = model.paths_from_shocks(np.ones((2, 64)))

        # Base-case deterministic geometric spot is 100 * exp((0.05 - 0.02) / 2).
        expected = exp(-0.05) * (100 * exp(0.015) - 100)
        self.assertAlmostEqual(control.expected_payoff(), expected, delta=1e-12)
        np.testing.assert_allclose(control.discounted_payoffs(paths), expected, rtol=0, atol=1e-12)

    def test_supplied_path_has_half_weight_on_each_endpoint(self) -> None:
        control = GeometricAsianControl(self.pricer.model, strike=40, n_intervals=2)
        paths = np.array([[16.0, 81.0, 256.0]])

        # 16**(1/4) * 81**(1/2) * 256**(1/4) = 72.
        np.testing.assert_allclose(
            control.discounted_payoffs(paths), [32 * exp(-0.05)], rtol=0, atol=1e-12
        )


class FittedControlVariateTests(unittest.TestCase):
    def test_recovers_known_slope(self) -> None:
        geometric = np.array([0.0, 1.0, 2.0])
        arithmetic = np.array([1.0, 3.0, 5.0])
        fit = FittedControlVariate.fit(arithmetic, geometric, expected_control=1.0)

        self.assertEqual(fit.beta, 2.0)
        self.assertEqual(fit.pilot_control_variance, 1.0)
        np.testing.assert_array_equal(fit.adjust(arithmetic, geometric), np.full(3, 3.0))

    def test_zero_pilot_variance_recovers_plain_on_identical_paths(self) -> None:
        fit = FittedControlVariate.fit(
            np.array([1.0, 3.0, 5.0]), np.full(3, 0.1), expected_control=0.1
        )
        self.assertEqual(fit.beta, 0.0)
        self.assertEqual(fit.pilot_control_variance, 0.0)
        pricer = base_case_pricer()
        control = GeometricAsianControl(pricer.model, pricer.strike, n_intervals=64)
        rng = np.random.Generator(np.random.PCG64(3))
        paths = pricer.model.paths_from_shocks(rng.standard_normal(size=(16, 64)))
        plain = pricer.discounted_payoffs(paths)
        adjusted = fit.adjust(plain, control.discounted_payoffs(paths))

        np.testing.assert_array_equal(adjusted, plain)
        self.assertEqual(
            MonteCarloEstimate.from_discounted_payoffs(adjusted),
            MonteCarloEstimate.from_discounted_payoffs(plain),
        )

    def test_estimates_use_the_evaluation_child_and_a_frozen_pilot_fit(self) -> None:
        pricer = base_case_pricer()
        control = GeometricAsianControl(pricer.model, pricer.strike, n_intervals=4)
        result = ControlledAsianMonteCarlo(pricer, n_intervals=4).run(
            n_pilot=19, n_evaluation=23, batch_size=8, root_seed=106
        )
        pilot_seed, evaluation_seed = np.random.SeedSequence(106).spawn(2)
        self.assertEqual(result.pilot_spawn_key, pilot_seed.spawn_key)
        self.assertEqual(result.evaluation_spawn_key, evaluation_seed.spawn_key)

        pilot_rng = np.random.Generator(np.random.PCG64(pilot_seed))
        pilot_paths = pricer.model.paths_from_shocks(pilot_rng.standard_normal(size=(19, 4)))
        pilot_x = pricer.discounted_payoffs(pilot_paths)
        pilot_y = control.discounted_payoffs(pilot_paths)
        beta = np.cov(pilot_x, pilot_y, ddof=1)[0, 1] / np.var(pilot_y, ddof=1)
        self.assertAlmostEqual(result.fitted_control.beta, beta, delta=1e-12)

        rng = np.random.Generator(np.random.PCG64(evaluation_seed))
        paths = pricer.model.paths_from_shocks(rng.standard_normal(size=(23, 4)))
        x, y = pricer.discounted_payoffs(paths), control.discounted_payoffs(paths)
        adjusted = x - beta * (y - control.expected_payoff())
        self.assertAlmostEqual(result.plain.price, x.mean(), delta=1e-12)
        self.assertAlmostEqual(result.controlled.price, adjusted.mean(), delta=1e-12)
        self.assertAlmostEqual(result.geometric.price, y.mean(), delta=1e-12)
