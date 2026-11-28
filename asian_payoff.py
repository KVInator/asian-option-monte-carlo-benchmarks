"""Discount a fixed-strike arithmetic Asian call on a supplied path."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import exp, fsum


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
        intervals = len(spots) - 1
        if intervals < 1:
            raise ValueError("A path requires at least two observations.")

        weighted_sum = 0.5 * spots[0] + fsum(spots[1:-1]) + 0.5 * spots[-1]
        average = weighted_sum / intervals
        payoff = exp(-self.rate * self.maturity) * max(average - self.strike, 0.0)
        return average, payoff


def main() -> None:
    call = FixedStrikeAsianCall(strike=100, rate=0.05, maturity=1)
    average, payoff = call.evaluate([100, 110, 140])
    print(f"Trapezoidal average = {average:g}")
    print(f"Discounted payoff = {payoff:.8f}")


if __name__ == "__main__":
    main()
