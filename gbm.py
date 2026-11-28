"""Simulate exact risk-neutral GBM spot prices on an equally spaced grid."""

from dataclasses import dataclass
from math import isfinite, sqrt

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class RiskNeutralGBM:
    """Constant-parameter GBM with annualized inputs.

    Spot is in price units, rate and dividend yield are continuously
    compounded, volatility is per square root of a year, and maturity is in years.
    """

    initial_spot: float
    rate: float
    dividend_yield: float
    volatility: float
    maturity: float

    def __post_init__(self) -> None:
        for name, value in (
            ("Initial spot", self.initial_spot),
            ("Rate", self.rate),
            ("Dividend yield", self.dividend_yield),
            ("Volatility", self.volatility),
            ("Maturity", self.maturity),
        ):
            if not isfinite(value):
                raise ValueError(f"{name} must be finite.")
        if self.initial_spot <= 0:
            raise ValueError("Initial spot must be positive.")
        if self.volatility < 0:
            raise ValueError("Volatility must be nonnegative.")
        if self.maturity <= 0:
            raise ValueError("Maturity must be positive.")

    def paths_from_shocks(self, shocks: ArrayLike) -> NDArray[np.float64]:
        """Map a nonempty (n_paths, n_intervals) matrix of finite real shocks to spots.

        Each row supplies one path's standard-normal shocks in time order.
        The result has shape (n_paths, n_intervals + 1) and starts at the
        initial spot in column zero. Subsequent columns are spaced by T / n_intervals.
        """
        normals = np.asarray(shocks)
        if normals.ndim != 2 or 0 in normals.shape:
            raise ValueError(
                "Shocks must have shape (n_paths, n_intervals) with both dimensions positive."
            )
        if normals.dtype.kind not in "fiu":
            raise ValueError("Shocks must contain real numbers.")
        normals = normals.astype(np.float64, copy=False)
        if not np.isfinite(normals).all():
            raise ValueError("Shocks must be finite.")

        n_paths, n_intervals = normals.shape
        dt = self.maturity / n_intervals
        drift = (self.rate - self.dividend_yield - 0.5 * self.volatility**2) * dt
        log_increments = drift + self.volatility * sqrt(dt) * normals

        spots = np.empty((n_paths, n_intervals + 1), dtype=np.float64)
        spots[:, 0] = self.initial_spot
        spots[:, 1:] = self.initial_spot * np.exp(np.cumsum(log_increments, axis=1))
        return spots


def demo_paths() -> NDArray[np.float64]:
    model = RiskNeutralGBM(
        initial_spot=100, rate=0.07, dividend_yield=0.03, volatility=0.20, maturity=0.50
    )
    rng = np.random.Generator(np.random.PCG64(42))
    return model.paths_from_shocks(rng.standard_normal(size=(2, 2)))


if __name__ == "__main__":
    print(np.array2string(demo_paths(), precision=8, floatmode="fixed"))
