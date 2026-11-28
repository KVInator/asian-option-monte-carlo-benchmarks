"""Value the geometric Asian call on the arithmetic payoff's trapezoidal grid."""

from dataclasses import dataclass
from math import erfc, exp, isfinite, log, sqrt

import numpy as np
from numpy.typing import NDArray

from gbm import RiskNeutralGBM


@dataclass(frozen=True)
class GeometricAsianControl:
    """Fixed-strike discounted geometric payoff and its exact grid expectation."""

    model: RiskNeutralGBM
    strike: float
    n_intervals: int

    def __post_init__(self) -> None:
        if self.n_intervals < 1:
            raise ValueError("The geometric control requires at least one interval.")
        if not isfinite(self.strike) or self.strike <= 0:
            raise ValueError("The geometric control requires a finite, positive strike.")

    def log_moments(self) -> tuple[float, float]:
        """Mean and variance of the trapezoidally weighted log spot."""
        model = self.model
        mean = log(model.initial_spot) + (
            model.rate - model.dividend_yield - 0.5 * model.volatility**2
        ) * model.maturity / 2
        variance = model.volatility**2 * model.maturity * (
            1 / 3 - 1 / (12 * self.n_intervals**2)
        )
        return mean, variance

    def expected_payoff(self) -> float:
        """Exact discounted call expectation for these grid weights."""
        mean, variance = self.log_moments()
        discount = exp(-self.model.rate * self.model.maturity)
        if variance == 0:
            return discount * max(exp(mean) - self.strike, 0.0)

        deviation = sqrt(variance)
        d2 = (mean - log(self.strike)) / deviation
        d1 = d2 + deviation
        sqrt_two = sqrt(2)
        return discount * (
            exp(mean + variance / 2) * (0.5 * erfc(-d1 / sqrt_two))
            - self.strike * (0.5 * erfc(-d2 / sqrt_two))
        )

    def discounted_payoffs(self, paths: NDArray[np.float64]) -> NDArray[np.float64]:
        """Evaluate one payoff per row of equally spaced positive spots."""
        if paths.ndim != 2 or paths.shape[0] == 0 or paths.shape[1] != self.n_intervals + 1:
            raise ValueError(
                "Expected one spot column per geometric grid node, including endpoints."
            )
        if not np.isfinite(paths).all() or np.any(paths <= 0):
            raise ValueError("The geometric control requires finite, positive spots.")

        logs = np.log(paths)
        weighted_sum = 0.5 * logs[:, 0] + logs[:, 1:-1].sum(axis=1) + 0.5 * logs[:, -1]
        geometric_average = np.exp(weighted_sum / self.n_intervals)
        discount = exp(-self.model.rate * self.model.maturity)
        return discount * np.maximum(geometric_average - self.strike, 0.0)
