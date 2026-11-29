"""Estimate controlled spot-delta references and paired grid corrections."""

import argparse
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from math import hypot
from pathlib import Path
from time import perf_counter

import numpy as np
from numpy.typing import NDArray

from asian_options.control import FittedControlVariate
from asian_options.delta import AsianSpotDelta
from asian_options.experiments.csv_io import write_csv
from asian_options.experiments.price_reference import ReferenceRun, SampleMoments
from asian_options.gbm import RiskNeutralGBM
from asian_options.geometric import GeometricAsianControl
from asian_options.monte_carlo import MonteCarloEstimate, base_case_pricer
from asian_options.payoffs import FixedStrikeAsianCall

HALF_WIDTH_BUDGET = 0.00025
RMSE_TARGETS = (0.010, 0.005, 0.0025)
STRIKES = (100, 120)


@dataclass(frozen=True)
class DeltaReferenceRun:
    settings: ReferenceRun
    model: RiskNeutralGBM
    strikes: tuple[float, ...]

    def __post_init__(self) -> None:
        if not self.strikes or len(set(self.strikes)) != len(self.strikes):
            raise ValueError("Provide one or more distinct strikes.")

    def _samples(
        self, deltas: tuple[AsianSpotDelta, ...], grids: tuple[GeometricAsianControl, ...],
        seed: np.random.SeedSequence, n_paths: int,
    ) -> Iterator[tuple[slice, NDArray[np.float64]]]:
        finest = self.settings.grids[-1]
        for batch, paths in self.settings.path_batches(self.model, seed, n_paths):
            values = np.empty((len(deltas), len(grids), 2, paths.shape[0]))
            for j, grid in enumerate(grids):
                nodes = paths[:, ::finest // grid.n_intervals]
                arithmetic = FixedStrikeAsianCall.average_paths(nodes)
                geometric = grid.geometric_averages(nodes)
                for i, delta in enumerate(deltas):
                    values[i, j, 0] = delta.pathwise(arithmetic)
                    values[i, j, 1] = delta.pathwise(geometric)
            del nodes, paths
            yield batch, values

    def run(
        self, fit_seed: np.random.SeedSequence, evaluation_seed: np.random.SeedSequence
    ) -> tuple[list[dict], list[dict]]:
        start = perf_counter()
        spec = self.settings
        model = self.model
        deltas = tuple(
            AsianSpotDelta(FixedStrikeAsianCall(k, model.rate, model.maturity), model.initial_spot)
            for k in self.strikes
        )
        controls = tuple(
            tuple(GeometricAsianControl(model, k, m) for m in spec.grids)
            for k in self.strikes
        )
        # The averaging nodes and weights are shared across strikes.
        grids = controls[0]
        pilot = np.empty((len(deltas), len(grids), 2, spec.fit_paths))
        for batch, values in self._samples(deltas, grids, fit_seed, spec.fit_paths):
            pilot[..., batch] = values
        fits = [
            [
                FittedControlVariate.fit(*pilot[i, j], expected_control=control.expected_delta())
                for j, control in enumerate(row)
            ]
            for i, row in enumerate(controls)
        ]
        del pilot
        fit_seconds = perf_counter() - start

        start = perf_counter()
        plain = [[SampleMoments() for _ in grids] for _ in deltas]
        controlled = [[SampleMoments() for _ in grids] for _ in deltas]
        differences = [[SampleMoments() for _ in grids[1:]] for _ in deltas]
        for _, values in self._samples(deltas, grids, evaluation_seed, spec.evaluation_paths):
            for i, row in enumerate(fits):
                previous = None
                for j, fit in enumerate(row):
                    x, y = values[i, j]
                    adjusted = fit.adjust(x, y)
                    plain[i][j].update(x)
                    controlled[i][j].update(adjusted)
                    if previous is not None:
                        differences[i][j - 1].update(adjusted - previous)
                    previous = adjusted
        eval_seconds = perf_counter() - start

        settings = dict(
            run=spec.name, **asdict(model), root_seed=fit_seed.entropy, bit_generator="PCG64",
            fit_key=fit_seed.spawn_key, evaluation_key=evaluation_seed.spawn_key,
            finest_intervals=spec.grids[-1], fit_paths=spec.fit_paths,
            evaluation_paths=spec.evaluation_paths, batch_size=spec.batch_size,
            fit_seconds=fit_seconds, evaluation_seconds=eval_seconds,
        )
        references, refinements = [], []
        for i, strike in enumerate(self.strikes):
            for j, intervals in enumerate(spec.grids):
                estimate = controlled[i][j].estimate()
                raw_variance = plain[i][j].estimate().sample_variance
                variance = estimate.sample_variance
                half_width = 1.96 * estimate.standard_error
                references.append(dict(
                    **settings, strike=strike, intervals=intervals, beta=fits[i][j].beta,
                    exact_geometric_delta=fits[i][j].expected_control,
                    plain_variance=raw_variance, controlled_variance=variance,
                    variance_ratio=raw_variance / variance if variance else None,
                    **interval_fields(estimate, "delta"), half_width=half_width,
                    half_width_budget=HALF_WIDTH_BUDGET, budget_met=half_width <= HALF_WIDTH_BUDGET,
                ))
            for j, (coarse, fine) in enumerate(zip(spec.grids, spec.grids[1:])):
                refinements.append(dict(
                    **settings, strike=strike, coarse_intervals=coarse, fine_intervals=fine,
                    **interval_fields(differences[i][j].estimate(), "mean_correction"),
                ))
        return references, refinements


def interval_fields(estimate: MonteCarloEstimate, mean_field: str) -> dict[str, float]:
    lower, upper = estimate.sampling_interval_95
    return {mean_field: estimate.price, "standard_error": estimate.standard_error,
            "interval_lower": lower, "interval_upper": upper}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Check both runs on a separate small sample.")
    args = parser.parse_args()
    model = base_case_pricer().model
    root_seed = 11301 if args.smoke else 113
    fit = 512 if args.smoke else 16_384
    seeds = np.random.SeedSequence(root_seed).spawn(4)
    main_spec = ReferenceRun("main", (256, 512, 1024), fit, 4_097 if args.smoke else 1_048_576, 2_048)
    check_spec = ReferenceRun("independent", (1024, 2048), fit, 2_049 if args.smoke else 262_144, 2_048)
    print(f"Delta targets {RMSE_TARGETS}, sampling half-width budget {HALF_WIDTH_BUDGET}", flush=True)
    main_refs, main_pairs = DeltaReferenceRun(main_spec, model, STRIKES).run(*seeds[:2])
    check_refs, check_pairs = DeltaReferenceRun(check_spec, model, STRIKES).run(*seeds[2:])
    references = main_refs + check_refs
    refinements = main_pairs + check_pairs
    diagnostics = []
    for strike in STRIKES:
        main, check = (
            next(row for row in rows if row["strike"] == strike and row["intervals"] == 1024)
            for rows in (main_refs, check_refs)
        )
        difference = main["delta"] - check["delta"]
        combined_se = hypot(main["standard_error"], check["standard_error"])
        diagnostics.append(dict(
            strike=strike, intervals=1024, root_seed=root_seed,
            main_delta=main["delta"], independent_delta=check["delta"],
            difference=difference, combined_se=combined_se, discrepancy_se=difference / combined_se,
        ))

    output = Path("scratch/runs")
    suffix = "-smoke" if args.smoke else ""
    for name, rows in (("references", references), ("refinements", refinements), ("diagnostics", diagnostics)):
        write_csv(output / f"delta-reference-{name}{suffix}.csv", fieldnames=list(rows[0]), rows=rows)

    print("Run           Strike   Grid       Delta          SE        Approx. 95% interval"
          "      Var ratio   Budget")
    for row in references:
        print(f"{row['run']:12} {row['strike']:7g} {row['intervals']:6}  {row['delta']:.9f}  "
              f"{row['standard_error']:.9f}  [{row['interval_lower']:.9f}, {row['interval_upper']:.9f}]  "
              f"{row['variance_ratio']:8.2f}   {'met' if row['budget_met'] else 'missed'}")
    for row in refinements:
        print(f"{row['run']:12} K={row['strike']:<3g} {row['coarse_intervals']}→{row['fine_intervals']}: "
              f"{row['mean_correction']:+.9e} ± {row['standard_error']:.9e} SE")
    for row in diagnostics:
        print(f"K={row['strike']:g}, main minus independent = {row['discrepancy_se']:+.4f} combined SEs")
    print(f"Evidence saved to {output}/delta-reference-*{suffix}.csv")


if __name__ == "__main__":
    main()
