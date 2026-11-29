import unittest
from dataclasses import replace
from math import exp

import numpy as np

from asian_options.gbm import RiskNeutralGBM


class RiskNeutralGBMTests(unittest.TestCase):
    def setUp(self) -> None:
        self.model = RiskNeutralGBM(
            initial_spot=100, rate=0.07, dividend_yield=0.03, volatility=0.20, maturity=0.50
        )

    def test_supplied_shocks_follow_exact_transition(self) -> None:
        paths = self.model.paths_from_shocks([[1, -1]])

        expected = [[100, 100 * exp(0.105), 100 * exp(0.01)]]
        np.testing.assert_allclose(paths, expected, rtol=0, atol=1e-12)

    def test_zero_volatility_is_independent_of_shocks(self) -> None:
        model = replace(self.model, volatility=0)
        paths = model.paths_from_shocks([[1, -1], [-4, 8]])

        expected_path = [100, 100 * exp(0.01), 100 * exp(0.02)]
        np.testing.assert_allclose(paths, [expected_path, expected_path], rtol=0, atol=1e-12)

    def test_two_shock_rows_produce_separate_paths(self) -> None:
        shocks = [[1, -1], [-1, -1]]
        paths = self.model.paths_from_shocks(shocks)

        self.assertEqual(paths.shape, (2, 3))
        np.testing.assert_array_equal(paths[:, 0], [100, 100])
        for row, path in zip(shocks, paths):
            np.testing.assert_array_equal(path, self.model.paths_from_shocks([row])[0])
        np.testing.assert_allclose(
            paths[1], [100, 100 * exp(-0.095), 100 * exp(-0.19)], rtol=0, atol=1e-12
        )

    def test_fresh_seeded_generators_reproduce_paths(self) -> None:
        seed = 42
        first = np.random.Generator(np.random.PCG64(seed))
        second = np.random.Generator(np.random.PCG64(seed))
        np.testing.assert_array_equal(
            self.model.paths_from_shocks(first.standard_normal((2, 2))),
            self.model.paths_from_shocks(second.standard_normal((2, 2))),
        )

    def test_shocks_require_a_nonempty_matrix(self) -> None:
        for shocks in (np.zeros(2), np.zeros((0, 2)), np.zeros((2, 0)), np.zeros((1, 2, 3))):
            with self.subTest(shape=shocks.shape):
                with self.assertRaisesRegex(ValueError, "must have shape"):
                    self.model.paths_from_shocks(shocks)

    def test_shocks_require_finite_real_values(self) -> None:
        for value, message in ((np.nan, "finite"), (np.inf, "finite"), (1j, "real numbers")):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, message):
                    self.model.paths_from_shocks([[value]])

    def test_invalid_model_parameters_are_rejected(self) -> None:
        for name, value, message in (
            ("initial_spot", 0, "Initial spot must be positive"),
            ("rate", np.inf, "Rate must be finite"),
            ("dividend_yield", np.nan, "Dividend yield must be finite"),
            ("volatility", -0.2, "Volatility must be nonnegative"),
            ("maturity", 0, "Maturity must be positive"),
        ):
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, message):
                    replace(self.model, **{name: value})
