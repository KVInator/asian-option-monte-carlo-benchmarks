import unittest
from math import exp

from asian_options.payoffs import FixedStrikeAsianCall


class FixedStrikeAsianCallTests(unittest.TestCase):
    def setUp(self) -> None:
        self.call = FixedStrikeAsianCall(strike=100, rate=0.05, maturity=1)

    def test_uneven_spot_values(self) -> None:
        average, payoff = self.call.evaluate([100, 110, 140])

        self.assertEqual(average, 115)
        self.assertAlmostEqual(payoff, 15 * exp(-0.05), delta=1e-12)
        self.assertEqual(f"{payoff:.8f}", "14.26844137")

    def test_constant_path(self) -> None:
        average, payoff = self.call.evaluate([110, 110, 110])

        self.assertEqual(average, 110)
        self.assertAlmostEqual(payoff, 10 * exp(-0.05), delta=1e-12)

    def test_out_of_the_money_path(self) -> None:
        self.assertEqual(self.call.evaluate([90, 95, 100]), (95, 0))

    def test_path_requires_at_least_two_observations(self) -> None:
        for spots in ([], [100]):
            with self.subTest(spots=spots):
                with self.assertRaisesRegex(ValueError, "at least two observations"):
                    self.call.evaluate(spots)

    def test_one_interval_at_half_year(self) -> None:
        call = FixedStrikeAsianCall(strike=100, rate=0.05, maturity=0.5)
        average, payoff = call.evaluate([100, 120])

        self.assertEqual(average, 110)
        self.assertAlmostEqual(payoff, 10 * exp(-0.025), delta=1e-12)
