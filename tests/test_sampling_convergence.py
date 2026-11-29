import unittest
from math import sqrt

from asian_options.experiments.sampling_convergence import (
    Replication,
    ReplicationSummary,
)


class ReplicationSummaryTests(unittest.TestCase):
    def test_matches_hand_calculated_summary(self) -> None:
        replications = [
            Replication(
                n_paths=8,
                n_intervals=64,
                replication_id=index + 1,
                root_seed=104,
                spawn_key=(index,),
                bit_generator="PCG64",
                price=price,
                standard_error=standard_error,
                compute_seconds=seconds,
            )
            for index, (price, standard_error, seconds) in enumerate(
                ((1.0, 0.1, 4.0), (3.0, 0.2, 1.0), (5.0, 0.2, 7.0))
            )
        ]

        summary = ReplicationSummary.from_replications(replications)

        self.assertEqual(summary.mean_price, 3)
        self.assertEqual(summary.estimate_sd, 2)
        self.assertAlmostEqual(summary.rms_standard_error, sqrt(3) / 10, delta=1e-12)
        self.assertEqual(summary.median_compute_seconds, 4)
