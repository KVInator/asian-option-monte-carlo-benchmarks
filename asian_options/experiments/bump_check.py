"""Compare the fixed-grid pathwise delta with common-shock spot bumps."""

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np

from asian_options.delta import AsianSpotDelta
from asian_options.experiments.csv_io import write_csv
from asian_options.gbm import RiskNeutralGBM
from asian_options.monte_carlo import MonteCarloEstimate, base_case_pricer
from asian_options.payoffs import FixedStrikeAsianCall


def sweep(
    model: RiskNeutralGBM, delta: AsianSpotDelta, bumps: tuple[float, ...], *,
    n_paths: int, batch_size: int, n_intervals: int, seed: int,
) -> list[dict[str, float | int | str]]:
    if n_paths < 2 or batch_size < 1 or n_intervals < 1:
        raise ValueError("Use at least two paths and positive batch and interval counts.")
    if (delta.initial_spot, delta.call.rate, delta.call.maturity) != (
        model.initial_spot, model.rate, model.maturity
    ):
        raise ValueError("Delta and GBM must agree on initial spot, rate and maturity.")

    rng = np.random.Generator(np.random.PCG64(seed))
    averages = np.empty(n_paths)
    for start in range(0, n_paths, batch_size):
        stop = min(start + batch_size, n_paths)
        shocks = rng.standard_normal((stop - start, n_intervals))
        averages[start:stop] = delta.call.average_paths(model.paths_from_shocks(shocks))

    pathwise = delta.pathwise(averages)
    pathwise_estimate = MonteCarloEstimate.from_discounted_payoffs(pathwise)
    rows = []
    for h in bumps:
        bumped, changed = delta.central_bump(averages, h)
        bumped_estimate = MonteCarloEstimate.from_discounted_payoffs(bumped)
        paired = MonteCarloEstimate.from_discounted_payoffs(bumped - pathwise)
        lower, upper = paired.sampling_interval_95
        rows.append(dict(
            **asdict(model), strike=delta.call.strike, n_intervals=n_intervals,
            n_paths=n_paths, batch_size=batch_size, seed=seed, bit_generator="PCG64",
            spot_bump=h, pathwise_delta=pathwise_estimate.price,
            pathwise_se=pathwise_estimate.standard_error,
            bump_delta=bumped_estimate.price, bump_se=bumped_estimate.standard_error,
            paired_gap=paired.price, paired_se=paired.standard_error,
            interval_lower=lower, interval_upper=upper,
            exercise_status_changes=int(np.count_nonzero(changed)),
        ))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Check the sweep with 65 paths and a separate seed.")
    args = parser.parse_args()
    pricer = base_case_pricer()
    model = pricer.model
    call = FixedStrikeAsianCall(pricer.strike, model.rate, model.maturity)
    rows = sweep(
        model, AsianSpotDelta(call, model.initial_spot), (5.0, 1.0, 0.1, 0.01, 0.001),
        n_paths=65 if args.smoke else 65_536, batch_size=16 if args.smoke else 4_096,
        n_intervals=256, seed=11201 if args.smoke else 112,
    )
    suffix = "-smoke" if args.smoke else ""
    output = Path(f"scratch/runs/delta-bump-check{suffix}.csv")
    write_csv(output, fieldnames=list(rows[0]), rows=rows)

    print(f"Pathwise delta = {rows[0]['pathwise_delta']:.9f}, SE = {rows[0]['pathwise_se']:.9f}")
    print("  Bump    Bump delta       Bump SE       Paired gap      Paired SE"
          "           Approx. 95% paired interval    Exercise changes")
    for row in rows:
        print(
            f"{row['spot_bump']:6g}  {row['bump_delta']:.9f}  {row['bump_se']:.9f}   "
            f"{row['paired_gap']:+.9e}  {row['paired_se']:.9e}  "
            f"[{row['interval_lower']:+.9e}, {row['interval_upper']:+.9e}]  "
            f"{row['exercise_status_changes']:7,}"
        )
    print(f"Results saved to {output}")


if __name__ == "__main__":
    main()
