"""Measure level variance and simulation work on independently sampled nested grids."""

from collections.abc import Iterator
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from numpy.typing import NDArray

from asian_options.grids import NestedGridStudy
from asian_options.monte_carlo import (
    MonteCarloEstimate,
    PathObservation,
    PlainAsianMonteCarlo,
)


@dataclass(frozen=True)
class CoupledGridSampler:
    pricer: PlainAsianMonteCarlo
    n_paths: int
    batch_size: int

    def __post_init__(self) -> None:
        if self.n_paths < 2 or self.batch_size < 1:
            raise ValueError("Use at least two paths and a positive batch size.")

    def _batches(self) -> Iterator[tuple[int, int]]:
        for start in range(0, self.n_paths, self.batch_size):
            yield start, min(start + self.batch_size, self.n_paths)

    def _paths(
        self, rng: np.random.Generator, n_paths: int, intervals: int
    ) -> NDArray[np.float64]:
        return self.pricer.model.paths_from_shocks(rng.standard_normal((n_paths, intervals)))

    def measure_level(
        self, rng: np.random.Generator, *, fine_intervals: int, coarse_intervals: int | None,
        observe: PathObservation | None = None,
    ) -> tuple[MonteCarloEstimate, float]:
        """Measure a base observation or a coupled correction and its sampling time."""
        if fine_intervals < 1:
            raise ValueError("Expected a positive fine interval count.")
        pair = (
            NestedGridStudy(self.pricer, (coarse_intervals, fine_intervals))
            if coarse_intervals is not None else None
        )
        evaluate = self.pricer.discounted_payoffs if observe is None else observe
        sample = np.empty(self.n_paths)
        before = perf_counter()
        for start, stop in self._batches():
            paths = self._paths(rng, stop - start, fine_intervals)
            if pair is None:
                sample[start:stop] = evaluate(paths)
            else:
                sample[start:stop] = pair.corrections(paths, observe=evaluate)[:, 0]
            del paths
        compute_seconds = perf_counter() - before
        return MonteCarloEstimate.from_discounted_payoffs(sample), compute_seconds

    def compare_corrections(
        self, fine_rng: np.random.Generator, independent_coarse_rng: np.random.Generator,
        *, coarse_intervals: int,
    ) -> tuple[MonteCarloEstimate, MonteCarloEstimate, MonteCarloEstimate]:
        """Estimate coupled, uncoupled and coupled-minus-uncoupled means on matched rows."""
        fine_intervals = 2 * coarse_intervals
        pair = NestedGridStudy(self.pricer, (coarse_intervals, fine_intervals))
        coupled = np.empty(self.n_paths)
        uncoupled = np.empty(self.n_paths)
        for start, stop in self._batches():
            fine_paths = self._paths(fine_rng, stop - start, fine_intervals)
            coarse, fine = pair.payoffs_on_grids(fine_paths)
            independent_coarse = self.pricer.discounted_payoffs(
                self._paths(independent_coarse_rng, stop - start, coarse_intervals)
            )
            coupled[start:stop] = fine - coarse
            uncoupled[start:stop] = fine - independent_coarse
            del fine_paths
        return (
            MonteCarloEstimate.from_discounted_payoffs(coupled),
            MonteCarloEstimate.from_discounted_payoffs(uncoupled),
            MonteCarloEstimate.from_discounted_payoffs(coupled - uncoupled),
        )
