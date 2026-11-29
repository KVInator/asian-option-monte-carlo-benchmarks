"""Run the P10-13B strike-specific delta accuracy and one-shot cost comparison."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from asian_mc import base_case_pricer
from delta_benchmark import MATRIX, DeltaBenchmark, read_delta_references
from delta_reference_experiment import RMSE_TARGETS, STRIKES
from pilot_csv import write_csv
from price_benchmark import (
    BOOTSTRAP_DRAWS, TERMINAL_GRID, CandidateScore, ToleranceResult, collect_quotes,
)
from price_error_cost import candidate_fields, quote_fields, score_fields, tolerance_fields


RUNS = Path("scratch/runs")


def run_benchmark(*, smoke: bool) -> None:
    base = base_case_pricer()
    references = read_delta_references(RUNS / "p10-13a-references.csv", base.model)
    candidates = MATRIX[::4] if smoke else MATRIX
    n_quotes = 3 if smoke else 32
    root_seed = 11401 if smoke else 114
    output = RUNS / "p10-13b-smoke" if smoke else RUNS
    quote_rows, score_rows, level_rows, decision_rows = [], [], [], []
    for strike, strike_seed in zip(STRIKES, np.random.SeedSequence(root_seed).spawn(len(STRIKES)), strict=True):
        benchmark = DeltaBenchmark(replace(base, strike=strike), root_seed)
        quote_seed, warmup_seed, order_seed, bootstrap_seed = strike_seed.spawn(4)
        primary, sensitivity = references[strike]
        settings = dict(
            strike=strike, root_seed=root_seed, bit_generator="PCG64",
            terminal_intervals=TERMINAL_GRID, batch_size=benchmark.batch_size,
        )
        print(f"K={strike}, {len(candidates) * n_quotes} quotes at {TERMINAL_GRID} intervals", flush=True)
        quotes = collect_quotes(candidates, n_quotes, quote_seed, warmup_seed, order_seed, benchmark.quote)
        for quote in quotes:
            run = quote.multilevel
            candidate = candidates[quote.candidate_index]
            quote_rows.append(dict(
                **settings, **candidate_fields(candidate), **quote_fields(quote, "delta"),
                predicted_se=run.predicted_se if run else None,
                achieved_se=run.realized_se if run else None,
            ))
            if run is not None:
                for pilot, production in zip(run.pilot, run.production, strict=True):
                    level_rows.append(dict(
                        **settings, **candidate_fields(candidate), replication=quote.replication,
                        spawn_key=json.dumps(quote.spawn_key),
                        coarse_intervals=production.coarse_intervals,
                        fine_intervals=production.fine_intervals,
                        pilot_spawn_key=json.dumps(pilot.spawn_key),
                        production_spawn_key=json.dumps(production.spawn_key),
                        pilot_paths=pilot.n_paths, production_paths=production.n_paths,
                        pilot_variance=pilot.estimate.sample_variance,
                        production_variance=production.estimate.sample_variance,
                        production_mean=production.estimate.price,
                        variance_contribution=production.variance_contribution,
                        pilot_transitions=pilot.transitions, production_transitions=production.transitions,
                    ))

        scores = []
        for index, (candidate, seed) in enumerate(zip(candidates, bootstrap_seed.spawn(len(candidates)), strict=True)):
            group = [quote for quote in quotes if quote.candidate_index == index]
            score = CandidateScore.from_quotes(candidate, group, primary, sensitivity, seed)
            scores.append(score)
            achieved = [quote.multilevel.realized_se for quote in group if quote.multilevel is not None]
            score_rows.append(dict(
                **settings, **score_fields(score), candidate_index=index, n_quotes=n_quotes,
                bootstrap_draws=BOOTSTRAP_DRAWS, bootstrap_spawn_key=json.dumps(seed.spawn_key),
                order_spawn_key=json.dumps(order_seed.spawn_key),
                warmup_spawn_key=json.dumps((*warmup_seed.spawn_key, index)),
                reference_256=primary.price, reference_256_lower=primary.lower,
                reference_256_upper=primary.upper, reference_256_half_width=primary.half_width,
                reference_1024=sensitivity.price, reference_1024_lower=sensitivity.lower,
                reference_1024_upper=sensitivity.upper, reference_1024_half_width=sensitivity.half_width,
                median_achieved_se=float(np.median(achieved)) if achieved else None,
            ))
        for target in RMSE_TARGETS:
            decision = ToleranceResult.select(scores, target)
            alternate = ToleranceResult.select(
                [replace(score, primary=score.sensitivity, sensitivity=score.primary) for score in scores],
                target,
            )
            decision_rows.append(dict(
                **settings, **tolerance_fields(decision),
                median_bootstrap_lower=decision.winner.median_interval[0] if decision.winner else None,
                median_bootstrap_upper=decision.winner.median_interval[1] if decision.winner else None,
                median_transitions=decision.winner.median_transitions if decision.winner else None,
                rmse_1024=alternate.winner.primary.rmse if alternate.winner else None,
                screen_1024=alternate.winner.primary.screen if alternate.winner else None,
                close_timings_1024=json.dumps(alternate.close_timings),
                unresolved_1024=json.dumps(alternate.unresolved),
                changed_eligibility=json.dumps([
                    score.candidate.label for score in scores
                    if (score.primary.screen <= target) != (score.sensitivity.screen <= target)
                ]),
            ))
            label = decision.winner.candidate.label if decision.winner else "No eligible configuration"
            print(f"  Target {target:g}  {label}", flush=True)

    for name, rows in (
        ("quotes", quote_rows), ("summary", score_rows), ("tolerances", decision_rows), ("mlmc-levels", level_rows),
    ):
        write_csv(output / f"p10-13b-{name}.csv", fieldnames=list(rows[0]), rows=rows)
    print(f"{len(quote_rows)} scored quotes, root seed {root_seed}; evidence saved to {output}/p10-13b-*.csv")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Run three quotes at the first budget per method and strike.")
    run_benchmark(smoke=parser.parse_args().smoke)


if __name__ == "__main__":
    main()
