"""Fit a geometric Asian control and compare it with plain Monte Carlo."""

from dataclasses import dataclass
from math import inf, isfinite
from time import perf_counter

import numpy as np
from numpy.typing import NDArray

from asian_options.geometric import GeometricAsianControl
from asian_options.monte_carlo import MonteCarloEstimate, PlainAsianMonteCarlo


@dataclass(frozen=True)
class FittedControlVariate:
    beta: float
    expected_control: float
    pilot_control_variance: float

    @classmethod
    def fit(
        cls,
        arithmetic: NDArray[np.float64],
        geometric: NDArray[np.float64],
        *,
        expected_control: float,
    ) -> "FittedControlVariate":
        """Estimate Cov(X, Y) / Var(Y) from matched pilot payoffs."""
        if arithmetic.ndim != 1 or arithmetic.size < 2 or geometric.shape != arithmetic.shape:
            raise ValueError("Fit requires at least two matched pairs of payoffs.")
        if not (np.isfinite(arithmetic).all() and np.isfinite(geometric).all()):
            raise ValueError("Pilot payoffs must be finite.")
        if not isfinite(expected_control):
            raise ValueError("The exact control expectation must be finite.")

        # Shifting first makes the centering exact for a constant geometric payoff sample.
        centered_control = geometric - geometric[0]
        centered_control -= centered_control.mean()
        control_sum_squares = float(centered_control @ centered_control)
        if control_sum_squares == 0.0:
            return cls(beta=0.0, expected_control=expected_control, pilot_control_variance=0.0)

        centered_arithmetic = arithmetic - arithmetic.mean()
        return cls(
            beta=float(centered_arithmetic @ centered_control) / control_sum_squares,
            expected_control=expected_control,
            pilot_control_variance=control_sum_squares / (arithmetic.size - 1),
        )

    def adjust(
        self, arithmetic: NDArray[np.float64], geometric: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Apply the fitted coefficient without updating it on these paths."""
        if arithmetic.ndim != 1 or geometric.shape != arithmetic.shape:
            raise ValueError("Adjustment requires matched payoff vectors.")
        return arithmetic - self.beta * (geometric - self.expected_control)


@dataclass(frozen=True)
class _PayoffSample:
    arithmetic: NDArray[np.float64]
    geometric: NDArray[np.float64]
    common_seconds: float
    geometric_seconds: float


@dataclass(frozen=True)
class _ControlledSample:
    fit: FittedControlVariate
    evaluation: _PayoffSample
    pilot_spawn_key: tuple[int, ...]
    evaluation_spawn_key: tuple[int, ...]
    valuation_seconds: float
    pilot_sample_seconds: float
    coefficient_fit_seconds: float

    def adjusted_payoffs(self) -> NDArray[np.float64]:
        return self.fit.adjust(self.evaluation.arithmetic, self.evaluation.geometric)


@dataclass(frozen=True)
class ControlPilotResult:
    fitted_control: FittedControlVariate
    plain: MonteCarloEstimate
    controlled: MonteCarloEstimate
    geometric: MonteCarloEstimate
    pilot_spawn_key: tuple[int, ...]
    evaluation_spawn_key: tuple[int, ...]
    valuation_seconds: float
    pilot_sample_seconds: float
    coefficient_fit_seconds: float
    common_evaluation_seconds: float
    added_control_seconds: float

    @property
    def geometric_discrepancy_se(self) -> float | None:
        if self.geometric.standard_error == 0.0:
            return None
        return (
            (self.geometric.price - self.fitted_control.expected_control)
            / self.geometric.standard_error
        )

    @property
    def variance_ratio(self) -> float | None:
        plain_sd = self.plain.sample_standard_deviation
        controlled_sd = self.controlled.sample_standard_deviation
        if controlled_sd == 0.0:
            return inf if plain_sd > 0.0 else None
        return (plain_sd / controlled_sd) ** 2

    @property
    def one_shot_controlled_seconds(self) -> float:
        return (
            self.valuation_seconds + self.pilot_sample_seconds + self.coefficient_fit_seconds
            + self.common_evaluation_seconds + self.added_control_seconds
        )


@dataclass(frozen=True)
class ControlledAsianMonteCarlo:
    pricer: PlainAsianMonteCarlo
    n_intervals: int

    def _draw_payoffs(
        self,
        control: GeometricAsianControl,
        rng: np.random.Generator,
        *,
        n_paths: int,
        batch_size: int,
    ) -> _PayoffSample:
        arithmetic = np.empty(n_paths, dtype=np.float64)
        geometric = np.empty(n_paths, dtype=np.float64)
        common_seconds = geometric_seconds = 0.0
        for start in range(0, n_paths, batch_size):
            stop = min(start + batch_size, n_paths)
            before = perf_counter()
            paths = self.pricer.model.paths_from_shocks(
                rng.standard_normal(size=(stop - start, control.n_intervals))
            )
            arithmetic[start:stop] = self.pricer.discounted_payoffs(paths)
            common_seconds += perf_counter() - before

            before = perf_counter()
            geometric[start:stop] = control.discounted_payoffs(paths)
            geometric_seconds += perf_counter() - before
            del paths
        return _PayoffSample(arithmetic, geometric, common_seconds, geometric_seconds)

    def _fit_and_draw(
        self, *, n_pilot: int, n_evaluation: int, batch_size: int, seed: np.random.SeedSequence
    ) -> _ControlledSample:
        if min(n_pilot, n_evaluation) < 2 or batch_size < 1:
            raise ValueError("Use at least two paths per phase and a positive batch size.")
        control = GeometricAsianControl(self.pricer.model, self.pricer.strike, self.n_intervals)
        pilot_seed, evaluation_seed = seed.spawn(2)
        pilot_rng = np.random.Generator(np.random.PCG64(pilot_seed))
        evaluation_rng = np.random.Generator(np.random.PCG64(evaluation_seed))

        before = perf_counter()
        exact = control.expected_payoff()
        valuation_seconds = perf_counter() - before
        before = perf_counter()
        pilot = self._draw_payoffs(control, pilot_rng, n_paths=n_pilot, batch_size=batch_size)
        pilot_sample_seconds = perf_counter() - before
        before = perf_counter()
        fit = FittedControlVariate.fit(pilot.arithmetic, pilot.geometric, expected_control=exact)
        coefficient_fit_seconds = perf_counter() - before
        del pilot

        evaluation = self._draw_payoffs(
            control, evaluation_rng, n_paths=n_evaluation, batch_size=batch_size
        )
        return _ControlledSample(
            fit, evaluation, pilot_seed.spawn_key, evaluation_seed.spawn_key,
            valuation_seconds, pilot_sample_seconds, coefficient_fit_seconds,
        )

    def price(
        self, *, n_pilot: int, n_evaluation: int, batch_size: int, seed: np.random.SeedSequence
    ) -> float:
        """Fit on independent pilot paths and return the controlled evaluation mean."""
        sample = self._fit_and_draw(
            n_pilot=n_pilot, n_evaluation=n_evaluation, batch_size=batch_size, seed=seed
        )
        return float(sample.adjusted_payoffs().mean())

    def run(
        self, *, n_pilot: int, n_evaluation: int, batch_size: int, root_seed: int
    ) -> ControlPilotResult:
        sample = self._fit_and_draw(
            n_pilot=n_pilot, n_evaluation=n_evaluation, batch_size=batch_size,
            seed=np.random.SeedSequence(root_seed),
        )
        evaluation = sample.evaluation
        before = perf_counter()
        plain = MonteCarloEstimate.from_discounted_payoffs(evaluation.arithmetic)
        common_seconds = evaluation.common_seconds + (perf_counter() - before)

        before = perf_counter()
        adjusted = sample.adjusted_payoffs()
        controlled = MonteCarloEstimate.from_discounted_payoffs(adjusted)
        added_control_seconds = evaluation.geometric_seconds + (perf_counter() - before)
        geometric = MonteCarloEstimate.from_discounted_payoffs(evaluation.geometric)
        return ControlPilotResult(
            fitted_control=sample.fit,
            plain=plain,
            controlled=controlled,
            geometric=geometric,
            pilot_spawn_key=sample.pilot_spawn_key,
            evaluation_spawn_key=sample.evaluation_spawn_key,
            valuation_seconds=sample.valuation_seconds,
            pilot_sample_seconds=sample.pilot_sample_seconds,
            coefficient_fit_seconds=sample.coefficient_fit_seconds,
            common_evaluation_seconds=common_seconds,
            added_control_seconds=added_control_seconds,
        )
