"""High-resolution fixed-grid reference and independent paired refinement check."""

from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from math import hypot, sqrt
from pathlib import Path
from time import perf_counter

import numpy as np
from numpy.typing import NDArray

from asian_options.control import FittedControlVariate
from asian_options.experiments.csv_io import write_csv
from asian_options.gbm import RiskNeutralGBM
from asian_options.geometric import GeometricAsianControl
from asian_options.monte_carlo import (
    MonteCarloEstimate,
    PlainAsianMonteCarlo,
    base_case_pricer,
)

PayoffVector = NDArray[np.float64]


def _sample_fields(sample: MonteCarloEstimate) -> dict[str, float]:
    lower, upper = sample.sampling_interval_95
    return dict(mean=sample.price, standard_error=sample.standard_error,
                interval_lower=lower, interval_upper=upper)


@dataclass
class SampleMoments:
    """Merge path batches using centered sums of squared deviations."""

    count: int = 0
    mean: float = 0.0
    m2: float = 0.0

    def update(self, values: NDArray[np.float64]) -> None:
        if values.ndim != 1 or not values.size or not np.isfinite(values).all():
            raise ValueError("Expected a nonempty vector of finite payoff observations.")
        batch_mean = float(values.mean())
        batch_m2 = float(values.var() * values.size)
        total = self.count + values.size
        delta = batch_mean - self.mean
        self.m2 += batch_m2 + delta**2 * self.count * values.size / total
        self.mean += delta * values.size / total
        self.count = total

    def estimate(self) -> MonteCarloEstimate:
        if self.count < 2:
            raise ValueError("A sampling estimate requires at least two observations.")
        return MonteCarloEstimate.from_sample_statistics(
            self.mean, sqrt(self.m2 / (self.count - 1)), self.count
        )


@dataclass(frozen=True)
class ReferenceRun:
    name: str
    grids: tuple[int, ...]
    fit_paths: int
    evaluation_paths: int
    batch_size: int

    def __post_init__(self) -> None:
        if min(self.fit_paths, self.evaluation_paths) < 2 or self.batch_size < 1:
            raise ValueError("Use two or more paths per phase and a positive batch size.")
        if len(self.grids) < 2 or self.grids[0] < 1 or any(
            fine <= coarse or fine % coarse for coarse, fine in zip(self.grids, self.grids[1:])
        ):
            raise ValueError("Expected increasing, nested positive grid sizes.")

    def path_batches(
        self, model: RiskNeutralGBM, seed: np.random.SeedSequence, n_paths: int,
    ) -> Iterator[tuple[slice, NDArray[np.float64]]]:
        """Draw batches at the finest resolution for a single phase."""
        rng = np.random.Generator(np.random.PCG64(seed))
        finest = self.grids[-1]
        for start in range(0, n_paths, self.batch_size):
            size = min(n_paths - start, self.batch_size)
            yield slice(start, start + size), model.paths_from_shocks(rng.standard_normal((size, finest)))

    def _batches(
        self, pricer: PlainAsianMonteCarlo, controls: Sequence[GeometricAsianControl],
        seed: np.random.SeedSequence, n_paths: int,
    ) -> Iterator[tuple[slice, list[tuple[PayoffVector, PayoffVector]]]]:
        finest = self.grids[-1]
        for batch, paths in self.path_batches(pricer.model, seed, n_paths):
            payoffs = []
            for control in controls:
                nodes = paths[:, :: finest // control.n_intervals]
                payoffs.append((pricer.discounted_payoffs(nodes), control.discounted_payoffs(nodes)))
            del nodes, paths
            yield batch, payoffs

    def run(
        self, pricer: PlainAsianMonteCarlo, fit_seed: np.random.SeedSequence,
        evaluation_seed: np.random.SeedSequence,
    ) -> tuple[list[dict], dict[int, MonteCarloEstimate], dict[tuple[int, int], MonteCarloEstimate]]:
        before = perf_counter()
        controls = [GeometricAsianControl(pricer.model, pricer.strike, m) for m in self.grids]
        pilot = np.empty((len(controls), 2, self.fit_paths))
        for batch, payoffs in self._batches(pricer, controls, fit_seed, self.fit_paths):
            for i, (x, y) in enumerate(payoffs):
                pilot[i, 0, batch], pilot[i, 1, batch] = x, y
        fits = [
            FittedControlVariate.fit(x, y, expected_control=control.expected_payoff())
            for control, (x, y) in zip(controls, pilot, strict=True)
        ]
        del pilot
        fit_seconds = perf_counter() - before

        before = perf_counter()
        prices = [SampleMoments() for _ in self.grids]
        differences = [SampleMoments() for _ in self.grids[1:]]
        for _, payoffs in self._batches(pricer, controls, evaluation_seed, self.evaluation_paths):
            previous = None
            for i, (fit, (x, y)) in enumerate(zip(fits, payoffs, strict=True)):
                adjusted = fit.adjust(x, y)
                prices[i].update(adjusted)
                if previous is not None:
                    differences[i - 1].update(adjusted - previous)
                previous = adjusted
        estimates = {m: sample.estimate() for m, sample in zip(self.grids, prices, strict=True)}
        pairs = zip(self.grids, self.grids[1:])
        corrections = {pair: sample.estimate() for pair, sample in zip(pairs, differences, strict=True)}
        evaluation_seconds = perf_counter() - before

        settings = dict(
            run=self.name, **asdict(pricer.model), strike=pricer.strike,
            root_seed=fit_seed.entropy, bit_generator="PCG64",
            fit_key=fit_seed.spawn_key, evaluation_key=evaluation_seed.spawn_key,
            finest_intervals=self.grids[-1], fit_paths=self.fit_paths,
            evaluation_paths=self.evaluation_paths, batch_size=self.batch_size,
            fit_seconds=fit_seconds, evaluation_seconds=evaluation_seconds,
        )
        rows = []
        for grid, fit in zip(self.grids, fits, strict=True):
            rows.append(dict(**settings, quantity="price", intervals=grid, coarse_intervals=None,
                             beta=fit.beta, exact_geometric=fit.expected_control,
                             **_sample_fields(estimates[grid])))
        for (coarse, fine), sample in corrections.items():
            rows.append(dict(**settings, quantity="correction", intervals=fine, coarse_intervals=coarse,
                             beta=None, exact_geometric=None, **_sample_fields(sample)))
        return rows, estimates, corrections


def main() -> None:
    pricer = base_case_pricer()
    main_fit, main_eval, check_fit, check_eval = np.random.SeedSequence(107).spawn(4)
    main_run = ReferenceRun("main", (256, 512, 1024), 8192, 131072, 2048)
    check_run = ReferenceRun("independent", (1024, 2048), 8192, 65536, 2048)
    main_rows, main_prices, _ = main_run.run(pricer, main_fit, main_eval)
    check_rows, check_prices, corrections = check_run.run(pricer, check_fit, check_eval)
    rows = main_rows + check_rows
    output = Path("scratch/runs/atm-price-reference.csv")
    write_csv(output, fieldnames=list(rows[0]), rows=rows)
    print("Run          Quantity       Grid       Mean          SE       Approx. 95% sampling interval")
    for row in rows:
        grid = str(row["intervals"])
        if row["coarse_intervals"] is not None:
            grid = f"{row['coarse_intervals']}→{grid}"
        print(f"{row['run']:12} {row['quantity']:10} {grid:>10}  {row['mean']:+.9f}  "
              f"{row['standard_error']:.9f}  [{row['interval_lower']:+.9f}, {row['interval_upper']:+.9f}]")

    candidate, independent = main_prices[1024], check_prices[1024]
    half_width = 1.96 * candidate.standard_error
    combined_se = hypot(candidate.standard_error, independent.standard_error)
    z = (candidate.price - independent.price) / combined_se
    last = corrections[1024, 2048]
    grid_diagnostic = 2 * (abs(last.price) + 1.96 * last.standard_error)
    budget = 0.00125
    supported = half_width <= budget and grid_diagnostic <= budget and abs(z) <= 1.96
    diagnostics = dict(
        candidate=candidate.price, sampling_half_width=half_width, component_budget=budget,
        independent_1024=independent.price, combined_se=combined_se, discrepancy_se=z,
        grid_diagnostic=grid_diagnostic, provisional_target=0.025, supported=supported,
    )
    write_csv(output.with_name("atm-price-diagnostics.csv"), fieldnames=list(diagnostics), rows=[diagnostics])
    print(f"Sampling half-width = {half_width:.9f}, budget = {budget}, pass = {half_width <= budget}")
    print(f"Main minus independent at 1024 = {candidate.price - independent.price:+.9f}, "
          f"combined SE = {combined_se:.9f}, discrepancy = {z:+.4f} SE")
    print(f"Grid diagnostic = {grid_diagnostic:.9f}, budget = {budget}, pass = {grid_diagnostic <= budget}")
    print(f"Candidate supported for provisional 0.025 target = {supported}")
    print(f"Results saved to {output}")


if __name__ == "__main__":
    main()
