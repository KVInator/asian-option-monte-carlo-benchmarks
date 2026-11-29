"""Compare price accuracy and one-shot quote cost at strike 100 or 120."""

import argparse
import csv
import json
from dataclasses import asdict, replace
from math import isclose
from pathlib import Path

import numpy as np

from asian_options.experiments.benchmark import (
    MATRIX,
    TERMINAL_GRID,
    TOLERANCES,
    BenchmarkReference,
    CandidateScore,
    PriceBenchmark,
    ToleranceResult,
)
from asian_options.experiments.csv_io import write_csv
from asian_options.experiments.otm_reference import (
    HALF_WIDTH_BUDGET,
    MAIN_RUN,
    REFERENCE_GRIDS,
    ROOT_SEED,
    STRIKE,
)
from asian_options.experiments.reporting import (
    candidate_fields,
    quote_fields,
    score_context,
    score_fields,
    tolerance_fields,
)
from asian_options.monte_carlo import (
    PlainAsianMonteCarlo,
    base_case_pricer,
    normal_sampling_interval_95,
)
from asian_options.multilevel import DirectComparison, LevelMeasurement, MultilevelRun

RUNS = Path("scratch/runs")


def read_references(path: Path, pricer: PlainAsianMonteCarlo) -> tuple[BenchmarkReference, BenchmarkReference]:
    """Read the two main reference prices for the same model and contract."""
    otm = pricer.strike == STRIKE
    command = "asian_options.experiments.otm_reference" if otm else "asian_options.experiments.price_reference"
    regenerate = f"Generate {path} with scratch/.venv/bin/python -B -m {command}."
    if not path.is_file():
        raise FileNotFoundError(regenerate)
    grids = REFERENCE_GRIDS if otm else (TERMINAL_GRID, 1_024)
    inputs = dict(**asdict(pricer.model), strike=pricer.strike)
    provenance = dict(root_seed=str(ROOT_SEED if otm else 107), bit_generator="PCG64")
    if otm:
        provenance.update(
            fit_key="(0,)", evaluation_key="(1,)", finest_intervals=str(MAIN_RUN.grids[-1]),
            fit_paths=str(MAIN_RUN.fit_paths), evaluation_paths=str(MAIN_RUN.evaluation_paths),
            batch_size=str(MAIN_RUN.batch_size),
        )
    references = {}
    with path.open(newline="") as source:
        for row in csv.DictReader(source):
            if row["run"] != "main" or row["quantity"] != "price":
                continue
            grid = int(row["intervals"])
            if grid not in grids:
                continue
            if grid in references:
                raise ValueError(f"Duplicate main reference for {grid} intervals in {path}.")
            if (any(row.get(name) != value for name, value in provenance.items())
                    or any(float(row[name]) != value for name, value in inputs.items())
                    or (otm and row.get("coarse_intervals") != "")):
                raise ValueError(f"Contract or full-run provenance mismatch at {grid} intervals. {regenerate}")
            reference = BenchmarkReference(
                float(row["mean"]), float(row["interval_lower"]), float(row["interval_upper"])
            )
            if otm:
                se = float(row["standard_error"])
                lower, upper = normal_sampling_interval_95(reference.price, se)
                if se <= 0 or not all(isclose(a, b, rel_tol=0, abs_tol=1e-12) for a, b in (
                    (reference.lower, lower), (reference.upper, upper),
                    (float(row["half_width"]), reference.half_width),
                )):
                    raise ValueError(f"Inconsistent reference uncertainty at {grid} intervals. {regenerate}")
                if reference.half_width > HALF_WIDTH_BUDGET:
                    raise ValueError(f"Reference at {grid} intervals exceeds the {HALF_WIDTH_BUDGET} half-width budget.")
            references[grid] = reference
    if set(references) != set(grids):
        raise ValueError(f"Expected main prices at {grids} intervals. {regenerate}")
    return references[grids[0]], references[grids[1]]


def audit_fields(
    mlmc: MultilevelRun, direct: LevelMeasurement, seconds: float
) -> dict[str, object]:
    comparison = DirectComparison.compare(mlmc, direct.estimate)
    return dict(
        mlmc_sampling_se_target=0.020, mlmc_price=mlmc.price, mlmc_se=mlmc.realized_se,
        mlmc_pilot_spawn_keys=json.dumps([level.spawn_key for level in mlmc.pilot]),
        mlmc_production_spawn_keys=json.dumps([level.spawn_key for level in mlmc.production]),
        direct_spawn_key=json.dumps(direct.spawn_key), direct_paths=direct.n_paths,
        direct_price=direct.estimate.price, direct_se=direct.estimate.standard_error,
        mlmc_minus_direct=comparison.difference, combined_se=comparison.combined_se,
        discrepancy_se=comparison.discrepancy_se, needs_diagnosis=comparison.needs_diagnosis,
        audit_seconds=seconds,
    )


def run_benchmark(benchmark: PriceBenchmark, output: Path) -> None:
    otm = benchmark.pricer.strike == STRIKE
    prefix, reference = ("otm-price-benchmark", "otm-price") if otm else ("atm-price-benchmark", "atm-price")
    primary, sensitivity = read_references(RUNS / f"{reference}-reference.csv", benchmark.pricer)
    quote_seed, warmup_seed, order_seed, bootstrap_seed, audit_seed = (
        np.random.SeedSequence(benchmark.root_seed).spawn(5)
    )
    audit = audit_fields(*benchmark.audit(audit_seed))
    quotes = benchmark.collect(quote_seed, warmup_seed, order_seed)
    bootstrap_keys = bootstrap_seed.spawn(len(benchmark.candidates))
    scores = [
        CandidateScore.from_quotes(
            candidate, [quote for quote in quotes if quote.candidate_index == index],
            primary, sensitivity, seed,
        )
        for index, (candidate, seed) in enumerate(zip(benchmark.candidates, bootstrap_keys, strict=True))
    ]
    decisions = [ToleranceResult.select(scores, target) for target in TOLERANCES]
    settings = dict(
        root_seed=benchmark.root_seed, bit_generator="PCG64",
        terminal_intervals=TERMINAL_GRID, batch_size=benchmark.batch_size,
    )
    if otm:
        settings["strike"] = benchmark.pricer.strike
    quote_rows = [
        dict(**settings, **candidate_fields(benchmark.candidates[quote.candidate_index]),
             **quote_fields(quote))
        for quote in quotes
    ]
    score_rows = [
        dict(
            **settings, **score_fields(score),
            **score_context(index, benchmark.n_quotes, seed.spawn_key, order_seed.spawn_key,
                            warmup_seed.spawn_key, primary, sensitivity),
        )
        for index, (score, seed) in enumerate(zip(scores, bootstrap_keys, strict=True))
    ]
    for name, rows in (
        ("quotes", quote_rows), ("summary", score_rows),
        ("tolerances", [tolerance_fields(result) for result in decisions]),
        ("audit", [settings | audit]),
    ):
        write_csv(output / f"{prefix}-{name}.csv", fieldnames=list(rows[0]), rows=rows)

    print(f"{len(quotes)} scored quotes at {TERMINAL_GRID} intervals, root seed {benchmark.root_seed}")
    print(f"{'Configuration':>28}  {'RMSE':>9}  {'Screen':>9}  {'RMSE 1024':>9}  {'Median ms (IQR)':>23}")
    for score in scores:
        print(
            f"{score.candidate.label:>28}  {score.primary.rmse:9.6f}  {score.primary.screen:9.6f}  "
            f"{score.sensitivity.rmse:9.6f}  {1e3 * score.median_seconds:8.3f} "
            f"[{1e3 * score.time_q25:.3f}, {1e3 * score.time_q75:.3f}]"
        )
    for decision in decisions:
        label = decision.winner.candidate.label if decision.winner else "No eligible configuration"
        print(f"Target {decision.target:.3f}  {label}")
    print(f"Independent MLMC audit discrepancy = {audit['discrepancy_se']:+.4f} combined SEs, "
          f"diagnosis required = {audit['needs_diagnosis']}")
    print(f"Results saved to {output}/{prefix}-*.csv")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strike", type=int, choices=(100, STRIKE), default=100,
                        help="Quote strike 100 or 120.")
    parser.add_argument("--smoke", action="store_true", help="Run three quotes on the first candidate per method.")
    args = parser.parse_args()
    otm = args.strike == STRIKE
    root_seed = 116 if otm else 111
    smoke_seed = 11601 if otm else 11101
    smoke_folder = "otm-price-benchmark-smoke" if otm else "atm-price-benchmark-smoke"
    benchmark = PriceBenchmark(
        replace(base_case_pricer(), strike=args.strike), MATRIX[::4] if args.smoke else MATRIX,
        n_quotes=3 if args.smoke else 32, batch_size=512 if args.smoke else 4_096,
        root_seed=smoke_seed if args.smoke else root_seed,
    )
    run_benchmark(benchmark, RUNS / smoke_folder if args.smoke else RUNS)


if __name__ == "__main__":
    main()
