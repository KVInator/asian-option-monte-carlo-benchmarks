"""One-shot delta quotes on the matched 256-interval grid."""

import csv
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from asian_options.control import FittedControlVariate
from asian_options.delta import AsianSpotDelta
from asian_options.experiments.benchmark import (
    ALLOCATION_PATHS,
    CONTROL_FIT_PATHS,
    GRIDS,
    TERMINAL_GRID,
    BenchmarkReference,
    Candidate,
    QuoteMethod,
)
from asian_options.experiments.delta_reference import STRIKES
from asian_options.gbm import RiskNeutralGBM
from asian_options.geometric import GeometricAsianControl
from asian_options.monte_carlo import PlainAsianMonteCarlo
from asian_options.multilevel import MultilevelMonteCarlo, MultilevelRun
from asian_options.payoffs import FixedStrikeAsianCall
from asian_options.sampling import SamplingMethod, replication_mean

MATRIX = tuple(
    Candidate(method, budget)
    for method, budgets in (
        (QuoteMethod.PLAIN, (4_096, 16_384, 65_536, 131_072)),
        (QuoteMethod.CONTROL, (128, 512, 2_048, 4_096)),
        (QuoteMethod.SOBOL, (1_024, 4_096, 16_384, 65_536)),
        (QuoteMethod.MULTILEVEL, (0.008, 0.004, 0.002, 0.0015)),
    )
    for budget in budgets
)


def read_delta_references(
    path: Path, model: RiskNeutralGBM
) -> dict[int, tuple[BenchmarkReference, BenchmarkReference]]:
    """Load the documented full main run, matching the market and each strike."""
    regenerate = "Run scratch/.venv/bin/python -B -m asian_options.experiments.delta_reference."
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. {regenerate}")
    grids = (TERMINAL_GRID, 1_024)
    expected = {(strike, grid) for strike in STRIKES for grid in grids}
    settings = dict(
        root_seed="113", bit_generator="PCG64", fit_key="(0,)", evaluation_key="(1,)",
        finest_intervals="1024", fit_paths="16384", evaluation_paths="1048576", batch_size="2048",
    )
    references = {}
    with path.open(newline="") as source:
        for row in csv.DictReader(source):
            if row["run"] != "main":
                continue
            key = (float(row["strike"]), int(row["intervals"]))
            if key not in expected:
                continue
            if (key in references or any(row[name] != value for name, value in settings.items())
                    or any(float(row[name]) != value for name, value in asdict(model).items())):
                raise ValueError(f"Invalid or duplicate full-run reference {key} in {path}. {regenerate}")
            references[key] = BenchmarkReference(
                float(row["delta"]), float(row["interval_lower"]), float(row["interval_upper"])
            )
    if set(references) != expected:
        raise ValueError(f"Expected the full main references for both strikes and grids in {path}. {regenerate}")
    return {k: (references[k, grids[0]], references[k, grids[1]]) for k in STRIKES}


@dataclass(frozen=True)
class DeltaBenchmark:
    pricer: PlainAsianMonteCarlo
    root_seed: int
    batch_size: int = 4_096

    def __post_init__(self) -> None:
        if not 1 <= self.batch_size <= 4_096:
            raise ValueError("Use a batch size from 1 to 4,096.")

    def _control_samples(
        self, delta: AsianSpotDelta, control: GeometricAsianControl,
        seed: np.random.SeedSequence, n_paths: int,
    ) -> NDArray[np.float64]:
        rng = np.random.Generator(np.random.PCG64(seed))
        samples = np.empty((2, n_paths))
        start = 0
        for shocks in SamplingMethod.PLAIN_MC.shock_batches(
            rng, n_paths=n_paths, n_intervals=TERMINAL_GRID, batch_size=self.batch_size,
        ):
            paths = self.pricer.model.paths_from_shocks(shocks)
            stop = start + paths.shape[0]
            samples[0, start:stop] = delta.from_paths(paths)
            samples[1, start:stop] = delta.pathwise(control.geometric_averages(paths))
            start = stop
            del paths
        return samples

    def quote(
        self, candidate: Candidate, spawn_key: tuple[int, ...]
    ) -> tuple[float, int, MultilevelRun | None]:
        """Replay one strike's quote and report all simulated transitions."""
        model = self.pricer.model
        strike = self.pricer.strike
        delta = AsianSpotDelta(FixedStrikeAsianCall(strike, model.rate, model.maturity), model.initial_spot)
        if candidate.method in (QuoteMethod.PLAIN, QuoteMethod.SOBOL):
            method = (SamplingMethod.PLAIN_MC if candidate.method is QuoteMethod.PLAIN
                      else SamplingMethod.SCRAMBLED_SOBOL)
            n_paths = int(candidate.budget)
            mean = replication_mean(
                lambda shocks: delta.from_paths(model.paths_from_shocks(shocks)), method,
                n_paths=n_paths, n_intervals=TERMINAL_GRID, root_seed=self.root_seed,
                spawn_key=spawn_key, batch_size=self.batch_size,
            )
            return mean, n_paths * TERMINAL_GRID, None

        pilot, evaluation = np.random.SeedSequence(self.root_seed, spawn_key=spawn_key).spawn(2)
        if candidate.method is QuoteMethod.CONTROL:
            n_paths = int(candidate.budget)
            control = GeometricAsianControl(model, strike, TERMINAL_GRID)
            samples = self._control_samples(delta, control, pilot, CONTROL_FIT_PATHS)
            fit = FittedControlVariate.fit(*samples, expected_control=control.expected_delta())
            samples = self._control_samples(delta, control, evaluation, n_paths)
            return float(fit.adjust(*samples).mean()), (CONTROL_FIT_PATHS + n_paths) * TERMINAL_GRID, None

        run = MultilevelMonteCarlo(
            self.pricer, GRIDS, pilot_paths=ALLOCATION_PATHS, batch_size=self.batch_size,
            eps=float(candidate.budget),
        ).run(pilot, evaluation, observe=delta.from_paths)
        return run.mean, sum(level.transitions for level in (*run.pilot, *run.production)), run
