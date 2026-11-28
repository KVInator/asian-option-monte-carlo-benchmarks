"""Measure plain Monte Carlo sampling dispersion and compute time on one grid."""

import csv
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields
from math import sqrt
from pathlib import Path
from statistics import fmean, median, stdev
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from asian_mc import PlainAsianMonteCarlo, base_case_pricer


@dataclass(frozen=True)
class Replication:
    n_paths: int
    n_intervals: int
    replication_id: int
    root_seed: int
    spawn_key: tuple[int, ...]
    bit_generator: str
    price: float
    standard_error: float
    compute_seconds: float


@dataclass(frozen=True)
class ReplicationSummary:
    """Price dispersion (sample SD), RMS standard error, and median wall time."""

    mean_price: float
    estimate_sd: float
    rms_standard_error: float
    median_compute_seconds: float

    @classmethod
    def from_replications(cls, replications: Sequence[Replication]) -> "ReplicationSummary":
        if len(replications) < 2:
            raise ValueError("A summary requires at least two replications.")
        if len({(run.n_paths, run.n_intervals) for run in replications}) != 1:
            raise ValueError("A summary requires a common path count and grid size.")

        prices = [run.price for run in replications]
        return cls(
            mean_price=fmean(prices),
            estimate_sd=stdev(prices),
            rms_standard_error=sqrt(fmean(run.standard_error**2 for run in replications)),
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
    """Run one child stream per pair in path-count order, then replication ID order."""
    if not path_counts or len(set(path_counts)) != len(path_counts):
        raise ValueError("Path counts must be nonempty and distinct.")
    if n_replications < 2:
        raise ValueError("The pilot requires at least two replications per path count.")

    root = np.random.SeedSequence(root_seed)
    children = iter(root.spawn(len(path_counts) * n_replications))
    replications = []
    for n_paths in path_counts:
        for replication_id in range(1, n_replications + 1):
            child = next(children)
            rng = np.random.Generator(np.random.PCG64(child))
            start = perf_counter()
            result = pricer.estimate(rng, n_paths=n_paths, n_intervals=n_intervals)
            compute_seconds = perf_counter() - start
            replications.append(
                Replication(
                    n_paths=n_paths,
                    n_intervals=n_intervals,
                    replication_id=replication_id,
                    root_seed=root_seed,
                    spawn_key=child.spawn_key,
                    bit_generator=type(rng.bit_generator).__name__,
                    price=result.price,
                    standard_error=result.standard_error,
                    compute_seconds=compute_seconds,
                )
            )
    return replications


def write_csv(path: Path, replications: Sequence[Replication]) -> None:
    """Write the full CSV before replacing any previous result at the output path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temporary_directory:
        temporary_path = Path(temporary_directory) / path.name
        with temporary_path.open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=[field.name for field in fields(Replication)])
            writer.writeheader()
            for replication in replications:
                row = asdict(replication)
                row["spawn_key"] = json.dumps(replication.spawn_key)
                writer.writerow(row)
        temporary_path.replace(path)


def main() -> None:
    path_counts = (1_024, 4_096, 16_384)
    output_path = Path("scratch/runs/p10-04-fixed-grid.csv")
    replications = run_pilot(
        base_case_pricer(),
        path_counts=path_counts,
        n_intervals=64,
        n_replications=16,
        root_seed=104,
    )
    write_csv(output_path, replications)
    print(
        f"{'Paths':>7}  {'Mean price':>10}  {'Estimate SD':>11}  "
        f"{'RMS SE':>10}  {'Median seconds':>14}"
    )
    for n_paths in path_counts:
        summary = ReplicationSummary.from_replications(
            [run for run in replications if run.n_paths == n_paths]
        )
        print(
            f"{n_paths:>7,}  {summary.mean_price:10.6f}  {summary.estimate_sd:11.6f}  "
            f"{summary.rms_standard_error:10.6f}  {summary.median_compute_seconds:14.6f}"
        )
    print(f"Replications saved to {output_path}")


if __name__ == "__main__":
    main()
