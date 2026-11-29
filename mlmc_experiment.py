"""Allocate and measure a fixed-grid multilevel Monte Carlo price."""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from math import ceil, fsum, hypot, isfinite, sqrt
from pathlib import Path
from time import perf_counter

import numpy as np

from asian_mc import (
    MonteCarloEstimate,
    PathObservation,
    PlainAsianMonteCarlo,
    base_case_pricer,
    normal_sampling_interval_95,
)
from coupled_grid_pilot import CoupledGridPilot
from pilot_csv import write_csv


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
        sampler = CoupledGridPilot(pricer, n_paths=n_paths, batch_size=batch_size)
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


def report(
    run: MultilevelRun, direct: LevelMeasurement, direct_seconds: float, *,
    eps: float, root_seed: int, batch_size: int,
) -> None:
    settings = dict(root_seed=root_seed, bit_generator="PCG64", batch_size=batch_size,
                    target_sampling_se=eps)
    level_rows = [
        dict(
            **settings, level=index, coarse_intervals=level.coarse_intervals,
            fine_intervals=level.fine_intervals, cost_proxy=level.fine_intervals,
            pilot_paths=pilot.n_paths, pilot_spawn_key=json.dumps(pilot.spawn_key),
            pilot_variance=pilot.estimate.sample_variance, pilot_transitions=pilot.transitions,
            pilot_sample_seconds=pilot.sample_seconds, production_paths=level.n_paths,
            production_spawn_key=json.dumps(level.spawn_key), production_mean=level.estimate.price,
            production_variance=level.estimate.sample_variance,
            variance_contribution=level.variance_contribution,
            production_transitions=level.transitions, production_sample_seconds=level.sample_seconds,
        )
        for index, (pilot, level) in enumerate(zip(run.pilot, run.production, strict=True))
    ]

    price = run.price
    realized_se = run.realized_se
    predicted_se = run.predicted_se
    lower, upper = normal_sampling_interval_95(price, realized_se)
    comparison = DirectComparison.compare(run, direct.estimate)
    last = run.production[-1].estimate
    last_lower, last_upper = last.sampling_interval_95
    pilot_transitions = sum(level.transitions for level in run.pilot)
    production_transitions = sum(level.transitions for level in run.production)
    summary = dict(
        **settings, price=price, predicted_se=predicted_se, realized_se=realized_se,
        target_met=realized_se <= eps, interval_lower=lower, interval_upper=upper,
        pilot_seconds=run.pilot_seconds, pilot_transitions=pilot_transitions,
        production_seconds=run.production_seconds, production_transitions=production_transitions,
        direct_spawn_key=json.dumps(direct.spawn_key), direct_paths=direct.n_paths,
        direct_intervals=direct.fine_intervals, direct_price=direct.estimate.price,
        direct_se=direct.estimate.standard_error, direct_seconds=direct_seconds,
        direct_transitions=direct.transitions, mlmc_minus_direct=comparison.difference,
        combined_se=comparison.combined_se, discrepancy_se=comparison.discrepancy_se,
        needs_diagnosis=comparison.needs_diagnosis,
        last_correction_mean=last.price, last_correction_se=last.standard_error,
        last_correction_lower=last_lower, last_correction_upper=last_upper,
    )
    output = Path("scratch/runs")
    levels_file = output / "p10-10-levels.csv"
    summary_file = output / "p10-10-summary.csv"
    write_csv(levels_file, fieldnames=list(level_rows[0]), rows=level_rows)
    write_csv(summary_file, fieldnames=list(summary), rows=[summary])

    print("      Grid     Pilot V      C        N      Prod mean      Prod V        V/N"
          "   Transitions   Sample s")
    for row in level_rows:
        coarse, fine = row["coarse_intervals"], row["fine_intervals"]
        grid = str(fine) if coarse is None else f"{coarse}→{fine}"
        print(
            f"{grid:>10}  {row['pilot_variance']:10.6g}  {row['cost_proxy']:5d}  "
            f"{row['production_paths']:7,}  {row['production_mean']:+13.8f}  "
            f"{row['production_variance']:10.6g}  {row['variance_contribution']:9.4g}  "
            f"{row['production_transitions']:12,}  {row['production_sample_seconds']:9.6f}"
        )
    target = "met" if realized_se <= eps else "exceeded"
    print(f"MLMC price = {price:.8f}, approximate 95% sampling interval [{lower:.8f}, {upper:.8f}]")
    print(f"Predicted SE = {predicted_se:.8f}, realized SE = {realized_se:.8f}, "
          f"sampling SE target {eps:.3f} {target}")
    print(f"Direct price = {direct.estimate.price:.8f}, SE = {direct.estimate.standard_error:.8f}")
    print(f"MLMC minus direct = {comparison.difference:+.8f}, "
          f"combined SE = {comparison.combined_se:.8f}")
    discrepancy = comparison.discrepancy_se
    discrepancy_text = f"{discrepancy:+.4f}" if discrepancy is not None else "undefined"
    print(f"Discrepancy in combined SE units = {discrepancy_text}. "
          f"Above three combined SEs in absolute value = {comparison.needs_diagnosis}")
    print(f"Last correction = {last.price:+.8f}, SE = {last.standard_error:.8f}, "
          f"approximate 95% interval [{last_lower:+.8f}, {last_upper:+.8f}]")
    print(f"Allocation pilot including allocation = {run.pilot_seconds:.6f} s, "
          f"{pilot_transitions:,} transitions")
    print(f"Production = {run.production_seconds:.6f} s, {production_transitions:,} transitions")
    print(f"Direct check = {direct_seconds:.6f} s, {direct.transitions:,} transitions")
    print(f"Results saved to {levels_file} and {summary_file}")


def main() -> None:
    root_seed = 110
    pilot_seed, production_seed, direct_seed = np.random.SeedSequence(root_seed).spawn(3)
    experiment = MultilevelMonteCarlo(
        base_case_pricer(), (8, 16, 32, 64, 128, 256),
        pilot_paths=2_048, batch_size=4_096, eps=0.020,
    )
    run = experiment.run(pilot_seed, production_seed)
    start = perf_counter()
    direct = LevelMeasurement.measure(
        experiment.pricer, direct_seed, coarse_intervals=None, fine_intervals=256,
        n_paths=131_072, batch_size=experiment.batch_size,
    )
    direct_seconds = perf_counter() - start
    report(
        run, direct, direct_seconds, eps=experiment.eps,
        root_seed=root_seed, batch_size=experiment.batch_size,
    )


if __name__ == "__main__":
    main()
