"""Compare sampling dispersion and compute time on one arithmetic Asian grid."""

import json
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass, fields
from enum import StrEnum
from math import fsum, sqrt
from pathlib import Path
from statistics import fmean, median, stdev
from time import perf_counter

import numpy as np
from numpy.typing import NDArray
from scipy.special import ndtri
from scipy.stats import qmc, t

from asian_mc import PlainAsianMonteCarlo, base_case_pricer
from pilot_csv import write_csv


SOBOL_BITS = 30


def midpoint_normal_shocks(points: NDArray[np.float64]) -> NDArray[np.float64]:
    """Apply the inverse normal CDF at the midpoints of the 30-bit Sobol cells."""
    return ndtri(points + 2.0 ** (-SOBOL_BITS - 1))


class SamplingMethod(StrEnum):
    PLAIN_MC = "plain_mc"
    SCRAMBLED_SOBOL = "scrambled_sobol"

    def normal_shocks(
        self, rng: np.random.Generator, *, n_paths: int, n_intervals: int
    ) -> NDArray[np.float64]:
        """Draw a (paths, intervals) matrix of shocks in chronological order."""
        return next(self.shock_batches(
            rng, n_paths=n_paths, n_intervals=n_intervals, batch_size=n_paths
        ))

    def shock_batches(
        self, rng: np.random.Generator, *, n_paths: int, n_intervals: int, batch_size: int
    ) -> Iterator[NDArray[np.float64]]:
        """Draw contiguous row batches from one sampling design."""
        if min(n_paths, n_intervals, batch_size) < 1:
            raise ValueError("Use positive path, interval and batch counts.")
        if self is SamplingMethod.PLAIN_MC:
            for start in range(0, n_paths, batch_size):
                yield rng.standard_normal((min(batch_size, n_paths - start), n_intervals))
            return

        if n_paths > 2**SOBOL_BITS or n_paths & (n_paths - 1):
            raise ValueError("Sobol path count must be a power of two up to 2**30.")
        sampler = qmc.Sobol(d=n_intervals, scramble=True, bits=SOBOL_BITS, rng=rng)
        if batch_size >= n_paths:
            yield midpoint_normal_shocks(sampler.random_base2(n_paths.bit_length() - 1))
            return

        # Consecutive blocks from the same sampler partition its first n_paths points.
        block_size = 1 << (batch_size.bit_length() - 1)
        for _ in range(n_paths // block_size):
            yield midpoint_normal_shocks(sampler.random(n=block_size))


def replication_generator(root_seed: int, spawn_key: tuple[int, ...]) -> np.random.Generator:
    """Reconstruct the child stream from its recorded root entropy and spawn key."""
    child = np.random.SeedSequence(root_seed, spawn_key=spawn_key)
    return np.random.Generator(np.random.PCG64(child))


def replication_price(
    pricer: PlainAsianMonteCarlo,
    method: SamplingMethod,
    *,
    n_paths: int,
    n_intervals: int,
    root_seed: int,
    spawn_key: tuple[int, ...],
    batch_size: int | None = None,
) -> float:
    """Return one fixed-grid price using the specified sampling design and seed."""
    return replication_mean(
        pricer.discounted_payoffs_from_shocks, method, n_paths=n_paths, n_intervals=n_intervals,
        root_seed=root_seed, spawn_key=spawn_key, batch_size=batch_size,
    )


def replication_mean(
    from_shocks: Callable[[NDArray[np.float64]], NDArray[np.float64]], method: SamplingMethod, *,
    n_paths: int, n_intervals: int, root_seed: int, spawn_key: tuple[int, ...],
    batch_size: int | None = None,
) -> float:
    """Average one observation per shock row with bounded batches from a single design."""
    rng = replication_generator(root_seed, spawn_key)
    if batch_size is None:
        batch_size = n_paths
    batches = method.shock_batches(
        rng, n_paths=n_paths, n_intervals=n_intervals, batch_size=batch_size
    )
    return fsum(from_shocks(shocks).sum() for shocks in batches) / n_paths


@dataclass(frozen=True)
class Replication:
    method: SamplingMethod
    n_paths: int
    n_intervals: int
    replication_id: int
    root_seed: int
    spawn_key: tuple[int, ...]
    bit_generator: str
    price: float
    compute_seconds: float


@dataclass(frozen=True)
class ReplicationSummary:
    """Single-run dispersion and uncertainty in the mean of independent runs."""

    mean_price: float
    estimate_sd: float
    grand_mean_se: float
    interval_95: tuple[float, float]
    median_compute_seconds: float

    @classmethod
    def from_replications(cls, replications: Sequence[Replication]) -> "ReplicationSummary":
        n = len(replications)
        if n < 2:
            raise ValueError("A summary requires at least two replications.")
        if len({(run.method, run.n_paths, run.n_intervals) for run in replications}) != 1:
            raise ValueError("A summary requires a common method, path count and grid size.")

        prices = [run.price for run in replications]
        mean_price = fmean(prices)
        estimate_sd = stdev(prices)
        grand_mean_se = estimate_sd / sqrt(n)
        half_width = float(t.ppf(0.975, df=n - 1)) * grand_mean_se
        return cls(
            mean_price=mean_price,
            estimate_sd=estimate_sd,
            grand_mean_se=grand_mean_se,
            interval_95=(mean_price - half_width, mean_price + half_width),
            median_compute_seconds=median(run.compute_seconds for run in replications),
        )


def run_pilot(
    pricer: PlainAsianMonteCarlo,
    *,
    path_counts: Sequence[int],
    n_intervals: int,
    n_replications: int,
    root_seed: int,
) -> list[Replication]:
    """Assign children in method, path count and then replication ID order."""
    if not path_counts or len(set(path_counts)) != len(path_counts):
        raise ValueError("Path counts must be nonempty and distinct.")
    if n_intervals < 1 or n_replications < 2:
        raise ValueError("Use a positive interval count and at least two replications.")

    root = np.random.SeedSequence(root_seed)
    children = iter(root.spawn(len(SamplingMethod) * len(path_counts) * n_replications))
    replications = []
    for method in SamplingMethod:
        for n_paths in path_counts:
            for replication_id in range(1, n_replications + 1):
                child = next(children)
                start = perf_counter()
                price = replication_price(
                    pricer, method, n_paths=n_paths, n_intervals=n_intervals,
                    root_seed=root_seed, spawn_key=child.spawn_key,
                )
                compute_seconds = perf_counter() - start
                replications.append(
                    Replication(
                        method=method, n_paths=n_paths, n_intervals=n_intervals,
                        replication_id=replication_id, root_seed=root_seed,
                        spawn_key=child.spawn_key, bit_generator="PCG64",
                        price=price, compute_seconds=compute_seconds,
                    )
                )
    return replications


def main() -> None:
    path_counts = (1_024, 4_096, 16_384)
    n_intervals = 64
    n_replications = 16
    replications = run_pilot(
        base_case_pricer(), path_counts=path_counts, n_intervals=n_intervals,
        n_replications=n_replications, root_seed=108,
    )
    output = Path("scratch/runs/p10-08-scrambled-sobol.csv")
    write_csv(
        output, fieldnames=[field.name for field in fields(Replication)],
        rows=(asdict(run) | {"spawn_key": json.dumps(run.spawn_key)} for run in replications),
    )

    print(f"{n_intervals} intervals, {n_replications} replications per method and path count")
    print(
        f"{'Method':16} {'Paths':>6}  {'Mean price':>10}  {'Run SD':>9}  {'Mean SE':>9}  "
        f"{'Approx. 95% t interval for mean':>32}  {'Median seconds':>14}"
    )
    for method in SamplingMethod:
        for n_paths in path_counts:
            summary = ReplicationSummary.from_replications(
                [run for run in replications if run.method is method and run.n_paths == n_paths]
            )
            lower, upper = summary.interval_95
            interval = f"[{lower:.6f}, {upper:.6f}]"
            print(
                f"{method:16} {n_paths:6,}  {summary.mean_price:10.6f}  "
                f"{summary.estimate_sd:9.6f}  {summary.grand_mean_se:9.6f}  {interval:>32}  "
                f"{summary.median_compute_seconds:14.6f}"
            )
    print(f"Replications saved to {output}")


if __name__ == "__main__":
    main()
