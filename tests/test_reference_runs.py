import unittest
from dataclasses import replace
from math import exp
from statistics import NormalDist

import numpy as np

from asian_options.experiments.price_reference import ReferenceRun
from asian_options.geometric import GeometricAsianControl
from asian_options.monte_carlo import MonteCarloEstimate, base_case_pricer


class ReferenceExperimentTests(unittest.TestCase):
    def test_one_interval_is_half_a_european_call_at_the_money(self) -> None:
        pricer = base_case_pricer()
        terminal = np.array([75.0, 100.0, 115.0, 145.0])
        paths = np.column_stack((np.full_like(terminal, 100), terminal))
        european = exp(-0.05) * np.maximum(terminal - 100, 0)
        np.testing.assert_allclose(pricer.discounted_payoffs(paths), 0.5 * european, atol=1e-14)

        # Black-Scholes with S0 = K = 100, T = 1 and dividend yield 2%.
        cdf = NormalDist().cdf
        d1 = (0.05 - 0.02 + 0.20**2 / 2) / 0.20
        european_price = 100 * (exp(-0.02) * cdf(d1) - exp(-0.05) * cdf(d1 - 0.20))
        self.assertAlmostEqual(european_price / 2, 4.61350275407702, delta=1e-12)

    def test_vectorized_payoff_preserves_recorded_seeded_demo(self) -> None:
        rng = np.random.Generator(np.random.PCG64(42))
        estimate = base_case_pricer().estimate(rng, n_paths=16_384, n_intervals=64)
        np.testing.assert_allclose(
            [estimate.price, estimate.sample_standard_deviation, estimate.standard_error,
             *estimate.sampling_interval_95],
            [5.13332146, 7.56785049, 0.05912383, 5.01743875, 5.24920417],
            rtol=0, atol=5e-9,
        )

    def test_streamed_prices_and_paired_errors_match_full_samples(self) -> None:
        pricer = base_case_pricer()
        run = ReferenceRun("fixture", (1, 2, 4), fit_paths=33, evaluation_paths=25, batch_size=8)
        fit_seed, eval_seed = np.random.SeedSequence(7).spawn(2)
        _, prices, corrections = run.run(pricer, fit_seed, eval_seed)

        def full_paths(seed, size):
            rng = np.random.Generator(np.random.PCG64(seed))
            return pricer.model.paths_from_shocks(rng.standard_normal((size, 4)))

        pilot = full_paths(fit_seed, 33)
        evaluation = full_paths(eval_seed, 25)
        previous = None
        for m in run.grids:
            control = GeometricAsianControl(pricer.model, pricer.strike, m)
            pilot_nodes = pilot[:, ::4 // m]
            pilot_x = pricer.discounted_payoffs(pilot_nodes)
            pilot_y = control.discounted_payoffs(pilot_nodes)
            beta = np.cov(pilot_x, pilot_y)[0, 1] / np.var(pilot_y, ddof=1)
            nodes = evaluation[:, ::4 // m]
            adjusted = pricer.discounted_payoffs(nodes) - beta * (
                control.discounted_payoffs(nodes) - control.expected_payoff()
            )
            self.assert_estimate_matches(prices[m], adjusted)
            if previous is not None:
                self.assert_estimate_matches(corrections[m // 2, m], adjusted - previous)
            previous = adjusted

    def assert_estimate_matches(self, estimate: MonteCarloEstimate, values: np.ndarray) -> None:
        self.assertAlmostEqual(estimate.price, values.mean(), delta=1e-13)
        expected_error = values.std(ddof=1) / np.sqrt(values.size)
        self.assertAlmostEqual(estimate.standard_error, expected_error, delta=1e-13)

    def test_strike_120_price_at_256_intervals_and_stream_replay(self) -> None:
        pricer = replace(base_case_pricer(), strike=120)
        run = ReferenceRun("fixture", (256, 512), fit_paths=73, evaluation_paths=65, batch_size=16)
        fit, evaluation = np.random.SeedSequence(11501).spawn(2)
        rows, prices, corrections = run.run(pricer, fit, evaluation)
        weights = np.full(257, 1 / 256)
        weights[[0, -1]] /= 2

        def full_payoffs(seed, size):
            rng = np.random.Generator(np.random.PCG64(seed))
            paths = pricer.model.paths_from_shocks(rng.standard_normal((size, 512)))[:, ::2]
            averages = np.stack((paths @ weights, np.exp(np.log(paths) @ weights)))
            return exp(-0.05) * np.maximum(averages - 120, 0)

        pilot_x, pilot_y = full_payoffs(fit, run.fit_paths)
        beta = np.cov(pilot_x, pilot_y, ddof=1)[0, 1] / pilot_y.var(ddof=1)
        self.assertAlmostEqual(rows[0]["beta"], beta, delta=1e-13)
        x, y = full_payoffs(evaluation, run.evaluation_paths)
        exact = GeometricAsianControl(pricer.model, 120, 256).expected_payoff()
        self.assert_estimate_matches(prices[256], x - beta * (y - exact))

        replay_fit = np.random.SeedSequence(rows[0]["root_seed"], spawn_key=rows[0]["fit_key"])
        replay_eval = np.random.SeedSequence(rows[0]["root_seed"], spawn_key=rows[0]["evaluation_key"])
        _, replay_prices, replay_corrections = run.run(pricer, replay_fit, replay_eval)
        self.assertEqual(replay_prices, prices)
        self.assertEqual(replay_corrections, corrections)
