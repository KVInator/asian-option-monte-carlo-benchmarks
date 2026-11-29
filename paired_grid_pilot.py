"""Measure signed payoff changes between nested trapezoidal grids."""

from collections.abc import Iterator
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from asian_mc import MonteCarloEstimate, PathObservation, PlainAsianMonteCarlo, base_case_pricer
from pilot_csv import write_csv


@dataclass(frozen=True)
class GridPairSummary:
    coarse_intervals: int
    fine_intervals: int
    n_paths: int
    seed: int
    batch_size: int
    mean_difference: float
    standard_error: float
    interval_lower: float
    interval_upper: float


@dataclass(frozen=True)
class PairedGridPilot:
    pricer: PlainAsianMonteCarlo
    interval_counts: tuple[int, ...]

    def __post_init__(self) -> None:
        if len(self.interval_counts) < 2 or self.interval_counts[0] < 1:
            raise ValueError("Provide at least two positive interval counts.")
        if any(fine <= coarse or fine % coarse for coarse, fine in self.grid_pairs):
            raise ValueError("Interval counts must increase and each must divide the next.")

    @property
    def grid_pairs(self) -> tuple[tuple[int, int], ...]:
        return tuple(zip(self.interval_counts, self.interval_counts[1:]))

    def payoffs_on_grids(
        self, finest_paths: NDArray[np.float64], *, observe: PathObservation | None = None
    ) -> Iterator[NDArray[np.float64]]:
        """Evaluate the payoff or supplied observable on each nested grid in order."""
        finest_intervals = self.interval_counts[-1]
        if finest_paths.ndim != 2 or finest_paths.shape[1] != finest_intervals + 1:
            raise ValueError("Expected one spot column per finest-grid node, including endpoints.")

        evaluate = self.pricer.discounted_payoffs if observe is None else observe
        for intervals in self.interval_counts:
            stride = finest_intervals // intervals
            yield evaluate(finest_paths[:, ::stride])

    def corrections(
        self, finest_paths: NDArray[np.float64], *, observe: PathObservation | None = None
    ) -> NDArray[np.float64]:
        """Return fine-minus-coarse observations, one column per grid pair."""
        payoffs = self.payoffs_on_grids(finest_paths, observe=observe)
        coarse_payoffs = next(payoffs)
        differences = np.empty((finest_paths.shape[0], len(self.grid_pairs)), dtype=np.float64)
        for column, fine_payoffs in enumerate(payoffs):
            differences[:, column] = fine_payoffs - coarse_payoffs
            coarse_payoffs = fine_payoffs
        return differences

    def run(self, *, n_paths: int, batch_size: int, seed: int) -> list[GridPairSummary]:
        """Simulate on the finest grid and retain only the pathwise differences."""
        if n_paths < 2 or batch_size < 1:
            raise ValueError("Use at least two paths and a positive batch size.")

        finest_intervals = self.interval_counts[-1]
        rng = np.random.Generator(np.random.PCG64(seed))
        differences = np.empty((n_paths, len(self.grid_pairs)), dtype=np.float64)
        for start in range(0, n_paths, batch_size):
            stop = min(start + batch_size, n_paths)
            finest_paths = self.pricer.model.paths_from_shocks(
                rng.standard_normal(size=(stop - start, finest_intervals))
            )
            differences[start:stop] = self.corrections(finest_paths)
            del finest_paths

        summaries = []
        for (coarse, fine), sample in zip(self.grid_pairs, differences.T, strict=True):
            estimate = MonteCarloEstimate.from_discounted_payoffs(sample)
            lower, upper = estimate.sampling_interval_95
            summaries.append(
                GridPairSummary(
                    coarse_intervals=coarse,
                    fine_intervals=fine,
                    n_paths=n_paths,
                    seed=seed,
                    batch_size=batch_size,
                    mean_difference=estimate.price,
                    standard_error=estimate.standard_error,
                    interval_lower=lower,
                    interval_upper=upper,
                )
            )
        return summaries


def main() -> None:
    pilot = PairedGridPilot(base_case_pricer(), interval_counts=(8, 16, 32, 64, 128, 256))
    n_paths, batch_size, seed = 65_536, 4_096, 105
    summaries = pilot.run(n_paths=n_paths, batch_size=batch_size, seed=seed)
    output_path = Path("scratch/runs/p10-05-paired-grid.csv")
    write_csv(
        output_path,
        fieldnames=[field.name for field in fields(GridPairSummary)],
        rows=(asdict(summary) for summary in summaries),
    )

    print(f"Paths = {n_paths:,}, batch size = {batch_size:,}, PCG64 seed = {seed}")
    print(
        f"{'Grid pair':>9}  {'Mean difference':>15}  {'Paired SE':>11}  "
        "Approx. 95% sampling interval"
    )
    for summary in summaries:
        pair = f"{summary.coarse_intervals}→{summary.fine_intervals}"
        print(
            f"{pair:>9}  {summary.mean_difference:+15.8f}  {summary.standard_error:11.8f}  "
            f"[{summary.interval_lower:+.8f}, {summary.interval_upper:+.8f}]"
        )
    print(f"Summary saved to {output_path}")


if __name__ == "__main__":
    main()
