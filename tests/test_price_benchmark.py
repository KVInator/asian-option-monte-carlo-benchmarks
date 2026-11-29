import unittest
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from asian_options.control import ControlledAsianMonteCarlo
from asian_options.experiments.benchmark import (
    Accuracy,
    BenchmarkReference,
    Candidate,
    CandidateScore,
    QuoteMethod,
    ToleranceResult,
)
from asian_options.experiments.csv_io import write_csv
from asian_options.experiments.price_benchmark import read_references
from asian_options.monte_carlo import base_case_pricer, normal_sampling_interval_95
from asian_options.sampling import SamplingMethod, replication_generator


class PriceBenchmarkTests(unittest.TestCase):
    def test_strike_120_requires_budgeted_full_run_references(self) -> None:
        pricer = replace(base_case_pricer(), strike=120)
        settings = dict(
            **asdict(pricer.model), strike=120, run="main", quantity="price", coarse_intervals=None,
            root_seed=115, bit_generator="PCG64", fit_key=(0,), evaluation_key=(1,), finest_intervals=1024,
            fit_paths=8192, evaluation_paths=262144, batch_size=2048,
        )
        rows = []
        for grid, mean in ((256, 0.432), (1024, 0.433)):
            lower, upper = normal_sampling_interval_95(mean, 0.0003)
            rows.append(dict(
                **settings, intervals=grid, mean=mean, standard_error=0.0003,
                interval_lower=lower, interval_upper=upper, half_width=1.96 * 0.0003,
            ))

        with TemporaryDirectory() as folder:
            path = Path(folder) / "references.csv"
            write_csv(path, fieldnames=list(rows[0]), rows=rows[::-1])
            primary, sensitivity = read_references(path, pricer)
            self.assertEqual((primary.price, sensitivity.price), (0.432, 0.433))
            self.assertAlmostEqual(primary.half_width, 0.000588)
            for update, message in (
                (dict(strike=100), "Contract or full-run provenance"),
                (dict(evaluation_paths=4097), "Contract or full-run provenance"),
                (dict(intervals=512), "Expected main prices"),
                (dict(half_width=0.0001), "Inconsistent reference uncertainty"),
                (dict(standard_error=0.001, half_width=0.00196,
                      interval_lower=0.432 - 0.00196, interval_upper=0.432 + 0.00196), "half-width budget"),
            ):
                with self.subTest(update=update):
                    write_csv(path, fieldnames=list(rows[0]), rows=[rows[0] | update, rows[1]])
                    with self.assertRaisesRegex(ValueError, message):
                        read_references(path, pricer)

    def test_hand_calculated_rmse_and_screen(self) -> None:
        # Squared errors are 1 and 1, so every resample has RMSE 1.
        reference = BenchmarkReference(10, 9.875, 10.125)
        accuracy = Accuracy.from_prices(
            np.array([9.0, 11.0]), reference, np.array([[0, 0], [0, 1], [1, 1]])
        )
        self.assertEqual(accuracy.rmse, 1)
        self.assertEqual(accuracy.bootstrap_p95, 1)
        self.assertEqual(accuracy.screen, 1.125)

        score = CandidateScore(
            Candidate(QuoteMethod.PLAIN, 8192), accuracy, accuracy,
            median_seconds=1.0, time_q25=0.9, time_q75=1.1,
            median_interval=(0.8, 1.2), median_transitions=2_097_152,
        )
        at_screen = ToleranceResult.select([score], 1.125)
        self.assertEqual(at_screen.winner, score)
        below_screen = ToleranceResult.select([score], 1.0)
        self.assertIsNone(below_screen.winner)
        self.assertEqual(below_screen.unresolved, (score.candidate.label,))

    def test_sobol_batches_preserve_the_entire_scramble(self) -> None:
        method = SamplingMethod.SCRAMBLED_SOBOL
        seed, key = 11101, (0, 2, 0)
        full = method.normal_shocks(
            replication_generator(seed, key), n_paths=128, n_intervals=256
        )
        chunks = list(method.shock_batches(
            replication_generator(seed, key), n_paths=128, n_intervals=256, batch_size=31
        ))
        self.assertTrue(all(len(chunk) <= 31 for chunk in chunks))
        np.testing.assert_array_equal(np.vstack(chunks), full)

    def test_quote_reuses_geometric_control_fit_and_evaluation(self) -> None:
        control = ControlledAsianMonteCarlo(base_case_pricer(), n_intervals=256)
        settings = dict(n_pilot=256, n_evaluation=16, batch_size=128)
        quote = control.price(**settings, seed=np.random.SeedSequence(11101))
        diagnostic = control.run(**settings, root_seed=11101)
        self.assertEqual(quote, diagnostic.controlled.price)
