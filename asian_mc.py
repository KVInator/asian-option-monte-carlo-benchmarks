"""Estimate a fixed-grid arithmetic Asian call price by plain Monte Carlo."""

from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite, sqrt

import numpy as np
from numpy.typing import ArrayLike, NDArray

from asian_payoff import FixedStrikeAsianCall
from gbm import RiskNeutralGBM


PathObservation = Callable[[NDArray[np.float64]], NDArray[np.float64]]


def normal_sampling_interval_95(mean: float, standard_error: float) -> tuple[float, float]:
    """Return the approximate 95% interval using a normal critical value."""
    half_width = 1.96 * standard_error
    return mean - half_width, mean + half_width


@dataclass(frozen=True)
class MonteCarloEstimate:
    """Sample statistics for independent discounted payoffs or payoff differences."""

    price: float
    sample_standard_deviation: float
    standard_error: float

    @classmethod
    def from_discounted_payoffs(cls, payoffs: ArrayLike) -> "MonteCarloEstimate":
        values = np.asarray(payoffs)
        if values.ndim != 1 or values.size < 2:
            raise ValueError("Expected a one-dimensional sample of at least two payoffs.")
        if values.dtype.kind not in "fiu" or not np.isfinite(values).all():
            raise ValueError("Discounted payoffs must be finite real numbers.")

        sample_standard_deviation = float(values.std(ddof=1, dtype=np.float64))
        return cls.from_sample_statistics(
            float(values.mean(dtype=np.float64)), sample_standard_deviation, values.size
        )

    @classmethod
    def from_sample_statistics(cls, mean: float, sd: float, n_paths: int) -> "MonteCarloEstimate":
        """Summarize a sample given its mean and standard deviation with divisor N-1."""
        if n_paths < 2:
            raise ValueError("Expected at least two paths.")
        return cls(
            price=mean, sample_standard_deviation=sd, standard_error=sd / sqrt(n_paths),
        )

    @property
    def sample_variance(self) -> float:
        """Sample variance of the payoffs or payoff differences."""
        return self.sample_standard_deviation**2

    @property
    def sampling_interval_95(self) -> tuple[float, float]:
        """Approximate 95% sampling interval for the simulated payoff's mean."""
        return normal_sampling_interval_95(self.price, self.standard_error)


@dataclass(frozen=True)
class PlainAsianMonteCarlo:
    """Price an Asian call on a GBM grid with one independent batch."""

    model: RiskNeutralGBM
    strike: float

    def __post_init__(self) -> None:
        if not isfinite(self.strike):
            raise ValueError("Strike must be finite.")

    def estimate(
        self, rng: np.random.Generator, *, n_paths: int, n_intervals: int
    ) -> MonteCarloEstimate:
        """Draw one shock per path and interval using the supplied generator."""
        if n_paths < 2:
            raise ValueError("Monte Carlo requires at least two paths.")
        if n_intervals < 1:
            raise ValueError("Monte Carlo requires at least one time interval.")

        shocks = rng.standard_normal(size=(n_paths, n_intervals))
        payoffs = self.discounted_payoffs_from_shocks(shocks)
        return MonteCarloEstimate.from_discounted_payoffs(payoffs)

    def discounted_payoffs_from_shocks(self, shocks: ArrayLike) -> NDArray[np.float64]:
        """Return one discounted arithmetic payoff per row of chronological GBM shocks."""
        paths = self.model.paths_from_shocks(shocks)
        return self.discounted_payoffs(paths)

    def discounted_payoffs(self, paths: NDArray[np.float64]) -> NDArray[np.float64]:
        """Evaluate one discounted payoff per row of equally spaced spot observations."""
        call = FixedStrikeAsianCall(
            strike=self.strike, rate=self.model.rate, maturity=self.model.maturity
        )
        return call.evaluate_paths(paths)[1]


def base_case_pricer() -> PlainAsianMonteCarlo:
    """Build the roadmap's at-the-money benchmark pricer."""
    model = RiskNeutralGBM(
        initial_spot=100, rate=0.05, dividend_yield=0.02, volatility=0.20, maturity=1
    )
    return PlainAsianMonteCarlo(model=model, strike=100)


def main() -> None:
    pricer = base_case_pricer()
    n_paths = 16_384
    n_intervals = 64
    rng = np.random.Generator(np.random.PCG64(42))
    result = pricer.estimate(rng, n_paths=n_paths, n_intervals=n_intervals)
    lower, upper = result.sampling_interval_95

    print(f"Paths = {n_paths:,}")
    print(f"Time intervals = {n_intervals}")
    print(f"Price = {result.price:.8f}")
    print(f"Sample standard deviation = {result.sample_standard_deviation:.8f}")
    print(f"Standard error = {result.standard_error:.8f}")
    print(
        "Approximate 95% sampling interval for the fixed-grid price "
        f"= [{lower:.8f}, {upper:.8f}]"
    )


if __name__ == "__main__":
    main()
