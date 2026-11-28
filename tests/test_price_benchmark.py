import unittest

import numpy as np

from asian_mc import base_case_pricer
from geometric_control_pilot import GeometricControlPilot
from price_benchmark import Accuracy, Candidate, CandidateScore, PriceReference, QuoteMethod, ToleranceResult
from scrambled_sobol_pilot import SamplingMethod, replication_generator


class PriceBenchmarkTests(unittest.TestCase):
    def test_hand_calculated_rmse_and_screen(self) -> None:
        # Squared errors are 1 and 1, so every resample has RMSE 1.
        reference = PriceReference(10, 9.875, 10.125)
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
        control = GeometricControlPilot(base_case_pricer(), n_intervals=256)
        settings = dict(n_pilot=256, n_evaluation=16, batch_size=128)
        quote = control.price(**settings, seed=np.random.SeedSequence(11101))
        diagnostic = control.run(**settings, root_seed=11101)
        self.assertEqual(quote, diagnostic.controlled.price)
