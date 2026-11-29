import unittest
from dataclasses import replace
from math import exp, log, sqrt
from statistics import NormalDist

import numpy as np
from scipy.integrate import quad

from asian_options.delta import AsianSpotDelta
from asian_options.geometric import GeometricAsianControl
from asian_options.monte_carlo import base_case_pricer
from asian_options.payoffs import FixedStrikeAsianCall


class DeltaReferenceTests(unittest.TestCase):
    def test_geometric_delta_matches_central_derivative_of_exact_value(self) -> None:
        model = base_case_pricer().model
        h = 0.001
        for strike in (100, 120):
            for grid in (1, 256, 1024, 2048):
                with self.subTest(strike=strike, grid=grid):
                    control = GeometricAsianControl(model, strike, grid)
                    up = replace(control, model=replace(model, initial_spot=model.initial_spot + h))
                    down = replace(control, model=replace(model, initial_spot=model.initial_spot - h))
                    central = (up.expected_payoff() - down.expected_payoff()) / (2 * h)
                    self.assertAlmostEqual(control.expected_delta(), central, delta=3e-9)

    def test_geometric_deterministic_left_derivative(self) -> None:
        model = replace(base_case_pricer().model, dividend_yield=0.05, volatility=0)
        control = GeometricAsianControl(model, 100, 256)
        paths = model.paths_from_shocks(np.zeros((2, 256)))
        averages = control.geometric_averages(paths)
        np.testing.assert_array_equal(averages, [100, 100])
        self.assertEqual(control.expected_delta(), 0.0)
        self.assertEqual(control.expected_payoff(), 0.0)
        self.assertAlmostEqual(replace(control, strike=95).expected_delta(), exp(-0.05), delta=1e-14)
        self.assertEqual(replace(control, strike=120).expected_delta(), 0.0)

    def test_one_interval_arithmetic_delta_matches_truncated_terminal_moment(self) -> None:
        model = base_case_pricer().model
        normal = NormalDist()
        spot = model.initial_spot
        deviation = model.volatility * sqrt(model.maturity)
        drift = (model.rate - model.dividend_yield - model.volatility**2 / 2) * model.maturity
        for strike in (100, 120):
            with self.subTest(strike=strike):
                # A = (S0 + ST)/2 exercises at ST > 2K - S0.
                threshold = (log((2 * strike - spot) / spot) - drift) / deviation
                direct = exp(-model.rate * model.maturity) * normal.cdf(-threshold) / 2
                terminal = exp(-model.dividend_yield * model.maturity) * normal.cdf(
                    deviation - threshold
                ) / 2
                call = FixedStrikeAsianCall(strike, model.rate, model.maturity)
                delta = AsianSpotDelta(call, spot)

                def integrand(z: float) -> float:
                    path = model.paths_from_shocks([[z]])
                    return float(delta.pathwise(call.average_paths(path))[0]) * normal.pdf(z)

                # At 12 standard deviations the remaining lognormal moment is negligible.
                integral, _ = quad(integrand, threshold, 12, epsabs=1e-12)
                self.assertAlmostEqual(integral, direct + terminal, delta=1e-11)
