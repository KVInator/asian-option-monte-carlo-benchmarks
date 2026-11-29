"""Measure level variance and simulation work on independently sampled nested grids."""

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
from numpy.typing import NDArray

from asian_mc import MonteCarloEstimate, PathObservation, PlainAsianMonteCarlo, base_case_pricer
from paired_grid_pilot import PairedGridPilot
from pilot_csv import write_csv


@dataclass(frozen=True)
class CoupledGridPilot:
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
            PairedGridPilot(self.pricer, (coarse_intervals, fine_intervals))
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
        pair = PairedGridPilot(self.pricer, (coarse_intervals, fine_intervals))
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


def _statistics(estimate: MonteCarloEstimate) -> dict[str, float]:
    lower, upper = estimate.sampling_interval_95
    return dict(
        mean=estimate.price, sample_variance=estimate.sample_variance,
        standard_error=estimate.standard_error, interval_lower=lower, interval_upper=upper,
    )


def main() -> None:
    grids = (8, 16, 32, 64, 128, 256)
    root_seed = 109
    children = np.random.SeedSequence(root_seed).spawn(len(grids) + 2)
    pricer = base_case_pricer()
    pilot = CoupledGridPilot(pricer, n_paths=32_768, batch_size=4_096)
    level_rows = []
    for level, (coarse, fine) in enumerate(zip((None, *grids[:-1]), grids, strict=True)):
        child = children[level]
        rng = np.random.Generator(np.random.PCG64(child))
        estimate, seconds = pilot.measure_level(rng, fine_intervals=fine, coarse_intervals=coarse)
        level_rows.append(
            dict(
                level=level, coarse_intervals=coarse, fine_intervals=fine, n_paths=pilot.n_paths,
                batch_size=pilot.batch_size, root_seed=root_seed, bit_generator="PCG64",
                spawn_key=json.dumps(child.spawn_key), **_statistics(estimate),
                compute_seconds=seconds, seconds_per_sample=seconds / pilot.n_paths,
                simulated_transitions=pilot.n_paths * fine,
            )
        )

    diagnostic = CoupledGridPilot(pricer, n_paths=16_384, batch_size=pilot.batch_size)
    fine_child, coarse_child = children[-2:]
    coupled, uncoupled, paired = diagnostic.compare_corrections(
        np.random.Generator(np.random.PCG64(fine_child)),
        np.random.Generator(np.random.PCG64(coarse_child)),
        coarse_intervals=32,
    )
    ratio = uncoupled.sample_variance / coupled.sample_variance
    diagnostic_rows = [
        dict(
            quantity=quantity, coarse_intervals=32, fine_intervals=64, n_paths=diagnostic.n_paths,
            batch_size=diagnostic.batch_size, root_seed=root_seed, bit_generator="PCG64",
            fine_spawn_key=json.dumps(fine_child.spawn_key),
            independent_coarse_spawn_key=json.dumps(coarse_child.spawn_key),
            **_statistics(estimate), uncoupled_to_coupled_variance_ratio=ratio,
        )
        for quantity, estimate in (
            ("coupled", coupled), ("uncoupled", uncoupled), ("coupled_minus_uncoupled", paired)
        )
    ]

    print(" Grid pair         Mean     Variance           SE        Approx. 95% interval"
          "    Seconds    s/sample   Transitions")
    for row in level_rows:
        fine = row["fine_intervals"]
        coarse = row["coarse_intervals"]
        label = str(fine) if coarse is None else f"{coarse}→{fine}"
        print(
            f"{label:>10}  {row['mean']:+.8f}  {row['sample_variance']:11.5g}  "
            f"{row['standard_error']:.8f}  "
            f"[{row['interval_lower']:+.8f}, {row['interval_upper']:+.8f}]  "
            f"{row['compute_seconds']:9.6f}  {row['seconds_per_sample']:10.4g}  "
            f"{row['simulated_transitions']:11,}"
        )
    print(f"32→64 coupled mean = {coupled.price:+.8f}, variance = {coupled.sample_variance:.8g}")
    print(f"32→64 uncoupled mean = {uncoupled.price:+.8f}, variance = {uncoupled.sample_variance:.8g}")
    print(f"Uncoupled / coupled variance = {ratio:,.2f}")
    print(f"Coupled minus uncoupled mean = {paired.price:+.8f}, paired SE = {paired.standard_error:.8f}")

    levels_file = Path("scratch/runs/p10-09-levels.csv")
    diagnostic_file = Path("scratch/runs/p10-09-diagnostic.csv")
    write_csv(levels_file, fieldnames=list(level_rows[0]), rows=level_rows)
    write_csv(diagnostic_file, fieldnames=list(diagnostic_rows[0]), rows=diagnostic_rows)
    print(f"Results saved to {levels_file} and {diagnostic_file}")


if __name__ == "__main__":
    main()
