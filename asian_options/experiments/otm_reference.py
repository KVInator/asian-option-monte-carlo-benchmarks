"""Estimate strike-120 prices and paired grid corrections."""

import argparse
from dataclasses import replace
from math import hypot
from pathlib import Path

import numpy as np

from asian_options.experiments.csv_io import write_csv
from asian_options.experiments.price_reference import ReferenceRun
from asian_options.monte_carlo import base_case_pricer

REFERENCE_GRIDS = (256, 1_024)
HALF_WIDTH_BUDGET = 0.00125
CHECK_THRESHOLD = 1.96
STRIKE = 120
ROOT_SEED = 115
MAIN_RUN = ReferenceRun("main", (256, 512, 1_024), 8_192, 262_144, 2_048)
INDEPENDENT_RUN = ReferenceRun("independent", (256, 1_024, 2_048), 8_192, 131_072, 2_048)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Check both runs with fewer paths and separate seeds.")
    smoke = parser.parse_args().smoke

    pricer = replace(base_case_pricer(), strike=STRIKE)
    root_seed = 11501 if smoke else ROOT_SEED
    main_fit, main_eval, check_fit, check_eval = np.random.SeedSequence(root_seed).spawn(4)
    main_run = replace(MAIN_RUN, fit_paths=257, evaluation_paths=4_097) if smoke else MAIN_RUN
    check_run = replace(INDEPENDENT_RUN, fit_paths=257, evaluation_paths=2_049) if smoke else INDEPENDENT_RUN
    main_rows, main_prices, _ = main_run.run(pricer, main_fit, main_eval)
    check_rows, check_prices, _ = check_run.run(pricer, check_fit, check_eval)

    rows = main_rows + check_rows
    print("Run          Quantity       Grid       Mean          SE          Half-width   Approx. 95% sampling interval")
    for row in rows:
        row["half_width"] = 1.96 * row["standard_error"]
        grid = str(row["intervals"])
        if row["quantity"] == "correction":
            grid = f"{row['coarse_intervals']}→{grid}"
        print(f"{row['run']:12} {row['quantity']:10} {grid:>10}  {row['mean']:+.9f}  "
              f"{row['standard_error']:.9f}  {row['half_width']:.9f}  "
              f"[{row['interval_lower']:+.9f}, {row['interval_upper']:+.9f}]")

    diagnostics = []
    for grid in REFERENCE_GRIDS:
        main_price, check_price = main_prices[grid], check_prices[grid]
        half_width = 1.96 * main_price.standard_error
        difference = main_price.price - check_price.price
        combined_se = hypot(main_price.standard_error, check_price.standard_error)
        discrepancy = difference / combined_se
        budget_met = half_width <= HALF_WIDTH_BUDGET
        needs_diagnosis = abs(discrepancy) > CHECK_THRESHOLD
        diagnostics.append(dict(
            strike=pricer.strike, root_seed=root_seed, intervals=grid,
            main_price=main_price.price, independent_price=check_price.price,
            main_half_width=half_width, half_width_budget=HALF_WIDTH_BUDGET, budget_met=budget_met,
            main_minus_independent=difference, combined_se=combined_se,
            discrepancy_se=discrepancy, threshold_se=CHECK_THRESHOLD, needs_diagnosis=needs_diagnosis,
        ))
        print(f"{grid:4} intervals   Budget {'met' if budget_met else 'missed'} ({HALF_WIDTH_BUDGET:g})"
              f"   Main minus independent = {difference:+.9f}, combined SE = {combined_se:.9f}"
              f"   {discrepancy:+.4f} combined SEs   Diagnosis required = {needs_diagnosis}")

    output = Path("scratch/runs")
    suffix = "-smoke" if smoke else ""
    for name, records in (("reference", rows), ("diagnostics", diagnostics)):
        write_csv(output / f"otm-price-{name}{suffix}.csv", fieldnames=list(records[0]), rows=records)
    print(f"Evidence saved to {output}/otm-price-*{suffix}.csv (root seed {root_seed})")


if __name__ == "__main__":
    main()
