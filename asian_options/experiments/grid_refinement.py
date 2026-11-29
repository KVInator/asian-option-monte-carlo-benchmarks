"""Measure arithmetic price changes on adjacent nested grids."""

from dataclasses import asdict, fields
from pathlib import Path

from asian_options.experiments.csv_io import write_csv
from asian_options.grids import GridPairSummary, NestedGridStudy
from asian_options.monte_carlo import base_case_pricer


def main() -> None:
    pilot = NestedGridStudy(base_case_pricer(), interval_counts=(8, 16, 32, 64, 128, 256))
    n_paths, batch_size, seed = 65_536, 4_096, 105
    summaries = pilot.run(n_paths=n_paths, batch_size=batch_size, seed=seed)
    output_path = Path("scratch/runs/paired-grid.csv")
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
