"""Run and score independent quotes for the base-case 256-interval price."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from math import isfinite
from time import perf_counter

import numpy as np
from numpy.typing import NDArray

from asian_options.control import ControlledAsianMonteCarlo
from asian_options.monte_carlo import PlainAsianMonteCarlo
from asian_options.multilevel import (
    LevelMeasurement,
    MultilevelMonteCarlo,
    MultilevelRun,
)
from asian_options.sampling import SamplingMethod, replication_price

GRIDS = (8, 16, 32, 64, 128, 256)
TERMINAL_GRID = GRIDS[-1]
CONTROL_FIT_PATHS = 256
ALLOCATION_PATHS = 2_048
BOOTSTRAP_DRAWS = 10_000
TOLERANCES = (0.10, 0.05, 0.025)


class QuoteMethod(StrEnum):
    PLAIN = "Plain MC"
    CONTROL = "Geometric control"
    SOBOL = "Scrambled Sobol"
    MULTILEVEL = "MLMC"


@dataclass(frozen=True)
class Candidate:
    method: QuoteMethod
    budget: int | float

    @property
    def label(self) -> str:
        if self.method is QuoteMethod.MULTILEVEL:
            se = f"{self.budget:.4f}"
            return f"{self.method} SE {se.removesuffix('0')}"
        unit = "points" if self.method is QuoteMethod.SOBOL else "paths"
        return f"{self.method} {self.budget:,} {unit}"


MATRIX = tuple(
    Candidate(method, budget)
    for method, budgets in (
        (QuoteMethod.PLAIN, (8_192, 32_768, 131_072, 262_144)),
        (QuoteMethod.CONTROL, (16, 32, 128, 512)),
        (QuoteMethod.SOBOL, (256, 1_024, 4_096, 16_384)),
        (QuoteMethod.MULTILEVEL, (0.080, 0.040, 0.020, 0.010)),
    )
    for budget in budgets
)


@dataclass(frozen=True)
class Quote:
    candidate_index: int
    replication: int
    execution_order: int
    spawn_key: tuple[int, ...]
    price: float
    seconds: float
    transitions: int
    multilevel: MultilevelRun | None = None


def collect_quotes(
    candidates: Sequence[Candidate], n_quotes: int, quote_seed: np.random.SeedSequence,
    warmup_seed: np.random.SeedSequence, order_seed: np.random.SeedSequence,
    measure: Callable[[Candidate, tuple[int, ...]], tuple[float, int, MultilevelRun | None]],
) -> list[Quote]:
    """Warm up each candidate and time fresh quotes in randomized order."""
    for candidate, seed in zip(candidates, warmup_seed.spawn(len(candidates)), strict=True):
        measure(candidate, seed.spawn_key)
    seeds = [group.spawn(n_quotes) for group in quote_seed.spawn(len(candidates))]
    order_rng = np.random.Generator(np.random.PCG64(order_seed))
    quotes = []
    for order, slot in enumerate(order_rng.permutation(len(candidates) * n_quotes), 1):
        index, replication = divmod(int(slot), n_quotes)
        key = seeds[index][replication].spawn_key
        start = perf_counter()
        value, transitions, multilevel = measure(candidates[index], key)
        seconds = perf_counter() - start
        quotes.append(Quote(index, replication + 1, order, key, value, seconds, transitions, multilevel))
    return quotes


@dataclass(frozen=True)
class PriceBenchmark:
    pricer: PlainAsianMonteCarlo
    candidates: tuple[Candidate, ...]
    n_quotes: int
    batch_size: int
    root_seed: int

    def __post_init__(self) -> None:
        if not self.candidates or len(set(self.candidates)) != len(self.candidates):
            raise ValueError("Provide distinct candidate configurations.")
        if self.n_quotes < 2 or not 1 <= self.batch_size <= 4_096:
            raise ValueError("Use at least two quotes and a batch size from 1 to 4,096.")

    def _multilevel(self, eps: float, seed: np.random.SeedSequence) -> MultilevelRun:
        pilot, production = seed.spawn(2)
        return MultilevelMonteCarlo(
            self.pricer, GRIDS, pilot_paths=ALLOCATION_PATHS, batch_size=self.batch_size, eps=eps
        ).run(pilot, production)

    def price(self, candidate: Candidate, spawn_key: tuple[int, ...]) -> tuple[float, int]:
        """Replay one independent quote and count the simulated GBM transitions."""
        if candidate.method in (QuoteMethod.PLAIN, QuoteMethod.SOBOL):
            method = (SamplingMethod.PLAIN_MC if candidate.method is QuoteMethod.PLAIN
                      else SamplingMethod.SCRAMBLED_SOBOL)
            n_paths = int(candidate.budget)
            price = replication_price(
                self.pricer, method, n_paths=n_paths, n_intervals=TERMINAL_GRID,
                root_seed=self.root_seed, spawn_key=spawn_key, batch_size=self.batch_size,
            )
            return price, n_paths * TERMINAL_GRID

        seed = np.random.SeedSequence(self.root_seed, spawn_key=spawn_key)
        if candidate.method is QuoteMethod.CONTROL:
            n_paths = int(candidate.budget)
            price = ControlledAsianMonteCarlo(self.pricer, TERMINAL_GRID).price(
                n_pilot=CONTROL_FIT_PATHS, n_evaluation=n_paths,
                batch_size=self.batch_size, seed=seed,
            )
            return price, (CONTROL_FIT_PATHS + n_paths) * TERMINAL_GRID

        run = self._multilevel(float(candidate.budget), seed)
        return run.price, sum(level.transitions for level in (*run.pilot, *run.production))

    def collect(
        self, quote_seed: np.random.SeedSequence, warmup_seed: np.random.SeedSequence,
        order_seed: np.random.SeedSequence,
    ) -> list[Quote]:
        """Warm up each configuration, then time the prescribed quotes in randomized order."""
        return collect_quotes(
            self.candidates, self.n_quotes, quote_seed, warmup_seed, order_seed,
            lambda candidate, key: (*self.price(candidate, key), None),
        )

    def audit(self, seed: np.random.SeedSequence) -> tuple[MultilevelRun, LevelMeasurement, float]:
        """Run the separate MLMC and direct MC check used to validate the fixed-grid target."""
        start = perf_counter()
        mlmc_seed, direct_seed = seed.spawn(2)
        mlmc = self._multilevel(0.020, mlmc_seed)
        direct = LevelMeasurement.measure(
            self.pricer, direct_seed, coarse_intervals=None, fine_intervals=TERMINAL_GRID,
            n_paths=131_072, batch_size=self.batch_size,
        )
        return mlmc, direct, perf_counter() - start


@dataclass(frozen=True)
class BenchmarkReference:
    price: float
    lower: float
    upper: float

    def __post_init__(self) -> None:
        if not all(isfinite(x) for x in (self.price, self.lower, self.upper)):
            raise ValueError("Reference price and interval must be finite.")
        if not self.lower <= self.price <= self.upper:
            raise ValueError("The reference sampling interval must contain its price.")

    @property
    def half_width(self) -> float:
        return (self.upper - self.lower) / 2


@dataclass(frozen=True)
class Accuracy:
    rmse: float
    bootstrap_p05: float
    bootstrap_p95: float
    reference_half_width: float

    @classmethod
    def from_prices(
        cls, prices: NDArray[np.float64], reference: BenchmarkReference, resamples: NDArray[np.int64]
    ) -> "Accuracy":
        squared_errors = (prices - reference.price)**2
        bootstrap_rmse = np.sqrt(squared_errors[resamples].mean(axis=1))
        p05, p95 = np.quantile(bootstrap_rmse, (0.05, 0.95))
        return cls(float(np.sqrt(squared_errors.mean())), float(p05), float(p95),
                   reference.half_width)

    @property
    def screen(self) -> float:
        return self.bootstrap_p95 + self.reference_half_width

    def unresolved(self, target: float) -> bool:
        plausible_low = max(0.0, self.bootstrap_p05 - self.reference_half_width)
        return min(self.rmse, plausible_low) <= target < self.screen


@dataclass(frozen=True)
class CandidateScore:
    candidate: Candidate
    primary: Accuracy
    sensitivity: Accuracy
    median_seconds: float
    time_q25: float
    time_q75: float
    median_interval: tuple[float, float]
    median_transitions: float

    @classmethod
    def from_quotes(
        cls, candidate: Candidate, quotes: Sequence[Quote], primary: BenchmarkReference,
        sensitivity: BenchmarkReference, seed: np.random.SeedSequence,
    ) -> "CandidateScore":
        ordered = sorted(quotes, key=lambda quote: quote.replication)
        prices = np.array([quote.price for quote in ordered])
        seconds = np.array([quote.seconds for quote in ordered])
        rng = np.random.Generator(np.random.PCG64(seed))
        resamples = rng.integers(len(quotes), size=(BOOTSTRAP_DRAWS, len(quotes)))
        time_q25, median, time_q75 = np.quantile(seconds, (0.25, 0.5, 0.75))
        lower, upper = np.quantile(np.median(seconds[resamples], axis=1), (0.025, 0.975))
        return cls(
            candidate, Accuracy.from_prices(prices, primary, resamples),
            Accuracy.from_prices(prices, sensitivity, resamples),
            float(median), float(time_q25), float(time_q75), (float(lower), float(upper)),
            float(np.median([quote.transitions for quote in ordered])),
        )


@dataclass(frozen=True)
class ToleranceResult:
    target: float
    winner: CandidateScore | None
    sensitivity_winner: CandidateScore | None
    close_timings: tuple[str, ...]
    unresolved: tuple[str, ...]

    @classmethod
    def select(cls, scores: Sequence[CandidateScore], target: float) -> "ToleranceResult":
        ordered = sorted(scores, key=lambda score: score.median_seconds)
        eligible = [score for score in ordered if score.primary.screen <= target]
        winner = eligible[0] if eligible else None
        sensitivity_winner = next(
            (score for score in ordered if score.sensitivity.screen <= target), None
        )
        close = ()
        if winner is not None:
            low, high = winner.median_interval
            close = tuple(
                score.candidate.label for score in eligible[1:]
                if score.median_interval[0] <= high and low <= score.median_interval[1]
            )
        unresolved = tuple(score.candidate.label for score in ordered
                           if score.primary.unresolved(target))
        return cls(target, winner, sensitivity_winner, close, unresolved)
