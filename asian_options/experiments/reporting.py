"""Serialize shared quote, score and tolerance records."""

import json

from asian_options.experiments.benchmark import (
    BOOTSTRAP_DRAWS,
    BenchmarkReference,
    Candidate,
    CandidateScore,
    Quote,
    ToleranceResult,
)


def candidate_fields(candidate: Candidate) -> dict[str, str | int | float]:
    return dict(configuration=candidate.label, method=candidate.method, budget=candidate.budget)


def quote_fields(quote: Quote, quantity: str = "price") -> dict[str, object]:
    return {
        "candidate_index": quote.candidate_index, "replication": quote.replication,
        "execution_order": quote.execution_order, "spawn_key": json.dumps(quote.spawn_key),
        quantity: quote.price, "seconds": quote.seconds, "transitions": quote.transitions,
    }


def score_fields(score: CandidateScore) -> dict[str, float | str | int]:
    return dict(
        **candidate_fields(score.candidate), rmse=score.primary.rmse,
        rmse_bootstrap_p05=score.primary.bootstrap_p05,
        rmse_bootstrap_p95=score.primary.bootstrap_p95, screen=score.primary.screen,
        rmse_1024=score.sensitivity.rmse, screen_1024=score.sensitivity.screen,
        median_seconds=score.median_seconds, time_q25=score.time_q25, time_q75=score.time_q75,
        median_bootstrap_lower=score.median_interval[0],
        median_bootstrap_upper=score.median_interval[1], median_transitions=score.median_transitions,
    )


def tolerance_fields(result: ToleranceResult) -> dict[str, object]:
    winner, sensitivity = result.winner, result.sensitivity_winner
    return dict(
        target=result.target, winner=winner.candidate.label if winner else None,
        rmse=winner.primary.rmse if winner else None,
        screen=winner.primary.screen if winner else None,
        median_seconds=winner.median_seconds if winner else None,
        time_q25=winner.time_q25 if winner else None, time_q75=winner.time_q75 if winner else None,
        close_timings=json.dumps(result.close_timings), unresolved=json.dumps(result.unresolved),
        winner_1024=sensitivity.candidate.label if sensitivity else None,
    )


def score_context(
    index: int, n_quotes: int, bootstrap_key: tuple[int, ...],
    order_key: tuple[int, ...], warmup_key: tuple[int, ...],
    primary: BenchmarkReference, sensitivity: BenchmarkReference,
) -> dict[str, object]:
    return dict(
        candidate_index=index, n_quotes=n_quotes, bootstrap_draws=BOOTSTRAP_DRAWS,
        bootstrap_spawn_key=json.dumps(bootstrap_key),
        order_spawn_key=json.dumps(order_key),
        warmup_spawn_key=json.dumps((*warmup_key, index)),
        reference_256=primary.price, reference_256_lower=primary.lower,
        reference_256_upper=primary.upper, reference_256_half_width=primary.half_width,
        reference_1024=sensitivity.price, reference_1024_lower=sensitivity.lower,
        reference_1024_upper=sensitivity.upper, reference_1024_half_width=sensitivity.half_width,
    )
