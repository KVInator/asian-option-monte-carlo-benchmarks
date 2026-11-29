import unittest
from dataclasses import replace
from math import exp

import numpy as np

from asian_options.delta import AsianSpotDelta
from asian_options.monte_carlo import base_case_pricer
from asian_options.payoffs import FixedStrikeAsianCall


class AsianSpotDeltaTests(unittest.TestCase):
    def setUp(self) -> None:
        self.call = FixedStrikeAsianCall(strike=100, rate=0.05, maturity=1)
        self.delta = AsianSpotDelta(self.call, initial_spot=100)

    def test_in_and_out_of_the_money_paths(self) -> None:
        averages = self.call.average_paths(np.array([[100., 120., 120.], [100., 80., 80.]]))
        np.testing.assert_array_equal(averages, [115, 85])
        expected = [1.15 * exp(-0.05), 0]
        np.testing.assert_allclose(self.delta.pathwise(averages), expected, rtol=0, atol=1e-14)
        bump, changed = self.delta.central_bump(averages, 5)
        np.testing.assert_allclose(bump, expected, rtol=0, atol=1e-14)
        np.testing.assert_array_equal(changed, [False, False])

    def test_bump_crosses_strike_on_supplied_path(self) -> None:
        averages = self.call.average_paths(np.array([[100., 97., 98.]]))
        np.testing.assert_array_equal(averages, [98])
        np.testing.assert_array_equal(self.delta.pathwise(averages), [0])
        bump, changed = self.delta.central_bump(averages, 5)
        np.testing.assert_allclose(bump, [0.29 * exp(-0.05)], rtol=0, atol=1e-14)
        np.testing.assert_array_equal(changed, [True])

    def test_zero_volatility_and_exact_strike(self) -> None:
        model = replace(base_case_pricer().model, dividend_yield=0.05, volatility=0)
        shocks = np.array([[1., 2.], [-1., 0.]])
        for spot, expected_pathwise, expected_bump in ((110, 1, 1), (100, 0, 0.5)):
            with self.subTest(spot=spot):
                paths = replace(model, initial_spot=spot).paths_from_shocks(shocks)
                averages = self.call.average_paths(paths)
                delta = AsianSpotDelta(self.call, spot)
                np.testing.assert_array_equal(averages, [spot, spot])
                np.testing.assert_allclose(
                    delta.pathwise(averages), expected_pathwise * exp(-0.05), rtol=0, atol=1e-14
                )
                bump, changed = delta.central_bump(averages, 1)
                np.testing.assert_allclose(bump, expected_bump * exp(-0.05), rtol=0, atol=1e-14)
                np.testing.assert_array_equal(changed, [spot == 100, spot == 100])

    def test_scaled_averages_match_independent_same_shock_repricing(self) -> None:
        pricer = base_case_pricer()
        shocks = np.array([[0.2, -0.8, 1.4, -0.1], [-0.4, 0.1, 0.6, 0.4], [0., 0., 0., 0.]])
        averages = self.call.average_paths(pricer.model.paths_from_shocks(shocks))
        for h in (5.0, 1.0, 0.1, 0.01, 0.001):
            with self.subTest(bump=h):
                up = replace(pricer, model=replace(pricer.model, initial_spot=100 + h))
                down = replace(pricer, model=replace(pricer.model, initial_spot=100 - h))
                up_payoffs = up.discounted_payoffs_from_shocks(shocks)
                down_payoffs = down.discounted_payoffs_from_shocks(shocks)
                bump, changed = self.delta.central_bump(averages, h)
                np.testing.assert_allclose(
                    bump, (up_payoffs - down_payoffs) / (2 * h), rtol=0, atol=5e-11
                )
                np.testing.assert_array_equal(changed, (up_payoffs > 0) != (down_payoffs > 0))
