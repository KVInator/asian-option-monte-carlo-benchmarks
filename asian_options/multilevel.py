"""Allocate and measure a fixed-grid multilevel Monte Carlo price."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import ceil, fsum, hypot, isfinite, sqrt
from time import perf_counter

import numpy as np

from asian_options.coupling import CoupledGridSampler
from asian_options.monte_carlo import (
    MonteCarloEstimate,
    PathObservation,
    PlainAsianMonteCarlo,
)


def allocate_counts(
    pilot_variances: Sequence[float], costs: Sequence[int], *, eps: float
) -> tuple[int, ...]:
    """Allocate production counts for a sampling SE target with a floor of 256."""
    levels = tuple(zip(pilot_variances, costs, strict=True))
    if not levels or any(not isfinite(v) or v < 0 or c < 1 for v, c in levels):
        raise ValueError("Use finite nonnegative variances and positive transition counts.")
    if not isfinite(eps) or eps <= 0:
        raise ValueError("The sampling SE target must be finite and positive.")

    scale = fsum(sqrt(variance * cost) for variance, cost in levels)
    return tuple(
        max(256, ceil(scale * sqrt(variance / cost) / eps**2))
        for variance, cost in levels
    )


@dataclass(frozen=True)
class LevelMeasurement:
    coarse_intervals: int | None
    fine_intervals: int
    n_paths: int
    spawn_key: tuple[int, ...]
    estimate: MonteCarloEstimate
    sample_seconds: float

    @classmethod
    def measure(
        cls, pricer: PlainAsianMonteCarlo, seed: np.random.SeedSequence, *,
        coarse_intervals: int | None, fine_intervals: int, n_paths: int, batch_size: int,
        observe: PathObservation | None = None,
    ) -> "LevelMeasurement":
        sampler = CoupledGridSampler(pricer, n_paths=n_paths, batch_size=batch_size)
        rng = np.random.Generator(np.random.PCG64(seed))
        estimate, seconds = sampler.measure_level(
            rng, fine_intervals=fine_intervals, coarse_intervals=coarse_intervals, observe=observe
        )
        return cls(coarse_intervals, fine_intervals, n_paths, seed.spawn_key, estimate, seconds)

    @property
    def transitions(self) -> int:
        return self.n_paths * self.fine_intervals

    @property
    def variance_contribution(self) -> float:
        return self.estimate.sample_variance / self.n_paths


@dataclass(frozen=True)
class MultilevelRun:
    pilot: tuple[LevelMeasurement, ...]
    production: tuple[LevelMeasurement, ...]
    pilot_seconds: float
    production_seconds: float

    @property
    def mean(self) -> float:
        return fsum(level.estimate.price for level in self.production)

    @property
    def price(self) -> float:
        return self.mean

    @property
    def predicted_se(self) -> float:
        return sqrt(fsum(
            pilot.estimate.sample_variance / production.n_paths
            for pilot, production in zip(self.pilot, self.production, strict=True)
        ))

    @property
    def realized_se(self) -> float:
        return sqrt(fsum(level.variance_contribution for level in self.production))


@dataclass(frozen=True)
class DirectComparison:
    difference: float
    combined_se: float
    discrepancy_se: float | None
    needs_diagnosis: bool

    @classmethod
    def compare(cls, mlmc: MultilevelRun, direct: MonteCarloEstimate) -> "DirectComparison":
        difference = mlmc.price - direct.price
        combined_se = hypot(mlmc.realized_se, direct.standard_error)
        return cls(
            difference, combined_se, difference / combined_se if combined_se > 0 else None,
            abs(difference) > 3 * combined_se,
        )


@dataclass(frozen=True)
class MultilevelMonteCarlo:
    pricer: PlainAsianMonteCarlo
    interval_counts: tuple[int, ...]
    pilot_paths: int
    batch_size: int
    eps: float

    def __post_init__(self) -> None:
        grids = self.interval_counts
        if not grids or grids[0] < 1 or any(b != 2 * a for a, b in zip(grids, grids[1:])):
            raise ValueError("Start with a positive interval count and double the grid at each level.")
        if self.pilot_paths < 2 or not 1 <= self.batch_size <= 4_096:
            raise ValueError("Use at least two pilot paths and a batch size from 1 to 4,096.")

    def _measure_levels(
        self, seed: np.random.SeedSequence, counts: Sequence[int], observe: PathObservation | None
    ) -> tuple[LevelMeasurement, ...]:
        grids = self.interval_counts
        children = seed.spawn(len(grids))
        return tuple(
            LevelMeasurement.measure(
                self.pricer, child, coarse_intervals=coarse, fine_intervals=fine,
                n_paths=n_paths, batch_size=self.batch_size, observe=observe,
            )
            for coarse, fine, n_paths, child in zip(
                (None, *grids[:-1]), grids, counts, children, strict=True
            )
        )

    def run(
        self, pilot_seed: np.random.SeedSequence, production_seed: np.random.SeedSequence,
        *, observe: PathObservation | None = None,
    ) -> MultilevelRun:
        """Fit counts on one stream group and freeze them for independent production."""
        start = perf_counter()
        pilot = self._measure_levels(pilot_seed, (self.pilot_paths,) * len(self.interval_counts), observe)
        counts = allocate_counts(
            [level.estimate.sample_variance for level in pilot], self.interval_counts, eps=self.eps
        )
        pilot_seconds = perf_counter() - start

        start = perf_counter()
        production = self._measure_levels(production_seed, counts, observe)
        production_seconds = perf_counter() - start
        return MultilevelRun(pilot, production, pilot_seconds, production_seconds)
