"""Value the geometric Asian call on the arithmetic payoff's trapezoidal grid."""

from dataclasses import dataclass
from math import erfc, exp, isfinite, log, sqrt

import numpy as np
from numpy.typing import NDArray

from asian_options.gbm import RiskNeutralGBM
from asian_options.payoffs import FixedStrikeAsianCall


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
        mean = log(model.initial_spot) + self._log_growth()
        variance = model.volatility**2 * model.maturity * (
            1 / 3 - 1 / (12 * self.n_intervals**2)
        )
        return mean, variance

    def _log_growth(self) -> float:
        model = self.model
        return (model.rate - model.dividend_yield - 0.5 * model.volatility**2) * model.maturity / 2

    def _deterministic_average(self) -> float:
        return self.model.initial_spot * exp(self._log_growth())

    def _exercised_first_moment(self, mean: float, variance: float) -> float:
        """Return E[G 1{G>K}] by tilting the normal law of log G."""
        if variance == 0:
            average = self._deterministic_average()
            return average if average > self.strike else 0.0
        deviation = sqrt(variance)
        d1 = (mean - log(self.strike)) / deviation + deviation
        return exp(mean + variance / 2) * (0.5 * erfc(-d1 / sqrt(2)))

    def expected_delta(self) -> float:
        """Exact geometric call spot delta, with the left derivative at deterministic strike."""
        moment = self._exercised_first_moment(*self.log_moments())
        return exp(-self.model.rate * self.model.maturity) * moment / self.model.initial_spot

    def expected_payoff(self) -> float:
        """Exact discounted call expectation for these grid weights."""
        mean, variance = self.log_moments()
        discount = exp(-self.model.rate * self.model.maturity)
        if variance == 0:
            return discount * max(self._deterministic_average() - self.strike, 0.0)

        d2 = (mean - log(self.strike)) / sqrt(variance)
        return discount * (
            self._exercised_first_moment(mean, variance)
            - self.strike * (0.5 * erfc(-d2 / sqrt(2)))
        )

    def geometric_averages(self, paths: NDArray[np.float64]) -> NDArray[np.float64]:
        """Geometric averages on the same trapezoidal nodes as the arithmetic call."""
        if paths.ndim != 2 or paths.shape[0] == 0 or paths.shape[1] != self.n_intervals + 1:
            raise ValueError(
                "Expected one spot column per geometric grid node, including endpoints."
            )
        if not np.isfinite(paths).all() or np.any(paths <= 0):
            raise ValueError("The geometric control requires finite, positive spots.")
        averages = np.exp(FixedStrikeAsianCall.average_paths(np.log(paths)))
        # Preserve exact strike equality on flat paths through the log/exp round trip.
        return np.where(np.all(paths == paths[:, :1], axis=1), paths[:, 0], averages)

    def discounted_payoffs(self, paths: NDArray[np.float64]) -> NDArray[np.float64]:
        """Evaluate one payoff per row of equally spaced positive spots."""
        discount = exp(-self.model.rate * self.model.maturity)
        return discount * np.maximum(self.geometric_averages(paths) - self.strike, 0.0)
