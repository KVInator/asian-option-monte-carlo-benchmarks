"""Pathwise and common-random-number spot deltas for an arithmetic Asian call."""

from dataclasses import dataclass
from math import isfinite

import numpy as np
from numpy.typing import NDArray

from asian_options.payoffs import FixedStrikeAsianCall


@dataclass(frozen=True)
class AsianSpotDelta:
    call: FixedStrikeAsianCall
    initial_spot: float

    def __post_init__(self) -> None:
        if not isfinite(self.initial_spot) or self.initial_spot <= 0:
            raise ValueError("Initial spot must be finite and positive.")

    @staticmethod
    def _validate_averages(averages: NDArray[np.float64]) -> None:
        if averages.ndim != 1 or not averages.size or not np.isfinite(averages).all():
            raise ValueError("Expected a nonempty vector of finite path averages.")

    def pathwise(self, averages: NDArray[np.float64]) -> NDArray[np.float64]:
        """Differentiate at fixed shocks, using the left derivative at exact strike."""
        self._validate_averages(averages)
        return self.call.discount_factor * (averages / self.initial_spot) * (averages > self.call.strike)

    def from_paths(self, paths: NDArray[np.float64]) -> NDArray[np.float64]:
        """Evaluate one arithmetic call delta per equally spaced path row."""
        return self.pathwise(self.call.average_paths(paths))

    def central_bump(
        self, averages: NDArray[np.float64], h: float
    ) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
        """Return one central difference and exercise-change flag per original path."""
        self._validate_averages(averages)
        if not isfinite(h) or not 0 < h < self.initial_spot:
            raise ValueError("The absolute spot bump must be positive and smaller than initial spot.")
        up_spot = self.initial_spot + h
        down_spot = self.initial_spot - h
        if not isfinite(up_spot) or not down_spot < self.initial_spot < up_spot:
            raise ValueError("Both bumped spots must be finite and distinct from initial spot.")

        up = averages * (up_spot / self.initial_spot)
        down = averages * (down_spot / self.initial_spot)
        bumped = (self.call.payoffs_from_averages(up) - self.call.payoffs_from_averages(down)) / (2 * h)
        changed = (up > self.call.strike) != (down > self.call.strike)
        return bumped, changed
