"""Discount a fixed-strike arithmetic Asian call on a supplied path."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import exp

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class FixedStrikeAsianCall:
    """Unit-notional call with a continuously compounded annual rate."""

    strike: float
    rate: float
    maturity: float  # Years.

    def evaluate(self, spots: Sequence[float]) -> tuple[float, float]:
        """Return the trapezoidal average and discounted payoff in price units.

        Spots are equally spaced from inception through expiry, inclusive.
        """
        averages, payoffs = self.evaluate_paths(np.asarray(spots, dtype=np.float64)[None, :])
        return float(averages[0]), float(payoffs[0])

    def evaluate_paths(
        self, paths: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return one trapezoidal average and discounted payoff per path row."""
        averages = self.average_paths(paths)
        return averages, self.payoffs_from_averages(averages)

    @staticmethod
    def average_paths(paths: NDArray[np.float64]) -> NDArray[np.float64]:
        """Average equally spaced nodes with half weight at inception and expiry."""
        if paths.ndim != 2 or paths.shape[0] == 0 or paths.shape[1] < 2:
            raise ValueError("Expected at least one path with at least two observations.")
        weighted_sum = (
            0.5 * paths[:, 0] + paths[:, 1:-1].sum(axis=1, dtype=np.float64) + 0.5 * paths[:, -1]
        )
        return weighted_sum / (paths.shape[1] - 1)

    @property
    def discount_factor(self) -> float:
        return exp(-self.rate * self.maturity)

    def payoffs_from_averages(self, averages: NDArray[np.float64]) -> NDArray[np.float64]:
        """Discount call payoffs for a vector of arithmetic averages."""
        return self.discount_factor * np.maximum(averages - self.strike, 0.0)


def main() -> None:
    call = FixedStrikeAsianCall(strike=100, rate=0.05, maturity=1)
    average, payoff = call.evaluate([100, 110, 140])
    print(f"Trapezoidal average = {average:g}")
    print(f"Discounted payoff = {payoff:.8f}")


if __name__ == "__main__":
    main()
