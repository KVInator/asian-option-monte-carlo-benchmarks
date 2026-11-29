import unittest
from dataclasses import asdict, replace
from math import exp
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from asian_options.delta import AsianSpotDelta
from asian_options.experiments.benchmark import (
    Candidate,
    CandidateScore,
    Quote,
    QuoteMethod,
    ToleranceResult,
)
from asian_options.experiments.csv_io import write_csv
from asian_options.experiments.delta_quotes import DeltaBenchmark, read_delta_references
from asian_options.grids import NestedGridStudy
from asian_options.monte_carlo import base_case_pricer
from asian_options.payoffs import FixedStrikeAsianCall


class DeltaBenchmarkTests(unittest.TestCase):
    def test_plain_quote_matches_same_shock_bumped_prices(self) -> None:
        base = base_case_pricer()
        model = base.model
        root, key = 11401, (5,)
        seed = np.random.SeedSequence(root, spawn_key=key)
        shocks = np.random.Generator(np.random.PCG64(seed)).standard_normal((64, 256))
        h = 0.0001
        for strike in (100, 120):
            pricer = replace(base, strike=strike)
            up, down = (
                replace(pricer, model=replace(model, initial_spot=model.initial_spot + bump))
                .discounted_payoffs_from_shocks(shocks)
                for bump in (h, -h)
            )
            self.assertTrue(np.any(up > 0) and np.any(up == 0))
            expected = (up - down).mean() / (2 * h)
            benchmark = DeltaBenchmark(pricer, root, batch_size=5)
            candidate = Candidate(QuoteMethod.PLAIN, len(shocks))
            quote, transitions, _ = benchmark.quote(candidate, key)
            self.assertAlmostEqual(quote, expected, places=9)
            self.assertEqual(transitions, shocks.size)
            self.assertEqual(benchmark.quote(candidate, key)[0], quote)

    def test_nested_delta_telescope_includes_exercise_changes(self) -> None:
        pricer = replace(base_case_pricer(), strike=120)
        delta = AsianSpotDelta(FixedStrikeAsianCall(120, 0.05, 1), 100)
        paths = np.array([[100., 160., 100., 160., 100.], [100., 80., 140., 80., 140.]])
        sampler = NestedGridStudy(pricer, (1, 2, 4))
        differences = sampler.corrections(paths, observe=delta.from_paths)
        value = 1.30 * exp(-0.05)
        np.testing.assert_allclose(differences, [[0., value], [value, -value]])
        np.testing.assert_allclose(delta.from_paths(paths[:, ::4]) + differences.sum(axis=1), [value, 0.])

    def test_reference_loading_and_scoring_are_strike_specific(self) -> None:
        model = base_case_pricer().model
        settings = dict(
            run="main", **asdict(model), root_seed=113, bit_generator="PCG64",
            fit_key=(0,), evaluation_key=(1,), finest_intervals=1024, fit_paths=16_384,
            evaluation_paths=1_048_576, batch_size=2_048,
        )
        refs = [
            dict(**settings, strike=k, intervals=m, delta=d,
                 interval_lower=d - 0.001, interval_upper=d + 0.001)
            for k, center in ((100, 0.5), (120, 0.125))
            for m, d in ((256, center), (1024, center + 0.01))
        ]
        candidate = Candidate(QuoteMethod.PLAIN, 16)
        quotes = [Quote(0, i, i, (i,), 0.5, 0.1, 4_096) for i in (1, 2)]
        with TemporaryDirectory() as folder:
            path = Path(folder) / "references.csv"
            write_csv(path, fieldnames=list(refs[0]), rows=refs[::-1])
            loaded = read_delta_references(path, model)
            atm, otm = [
                CandidateScore.from_quotes(candidate, quotes, *loaded[k], np.random.SeedSequence(7))
                for k in (100, 120)
            ]
            self.assertAlmostEqual(atm.primary.screen, 0.001)
            self.assertAlmostEqual(otm.primary.screen, 0.376)
            self.assertEqual(ToleranceResult.select([atm], 0.005).winner, atm)
            self.assertIsNone(ToleranceResult.select([atm], 0.005).sensitivity_winner)
            self.assertIsNone(ToleranceResult.select([otm], 0.005).winner)

            refs[0]["evaluation_paths"] = 4_097
            write_csv(path, fieldnames=list(refs[0]), rows=refs)
            with self.assertRaisesRegex(ValueError, "Invalid or duplicate full-run reference"):
                read_delta_references(path, model)
