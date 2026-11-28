# Current checkpoint

## P10-04 · Vary the path count on a fixed grid

Run from the repository root with the existing Mac virtual environment. The pilot ran on a MacBook Pro with Apple M2, macOS 27.2.1, Python 3.11.8, and NumPy 2.3.1.

```sh
scratch/.venv/bin/python -B fixed_grid_pilot.py
```

The [pilot](fixed_grid_pilot.py) uses the P10-03 base case with spot and strike 100, maturity one year, rate 0.05, dividend yield 0.02, and volatility 0.20. It runs 16 replications per path count on a 64-interval trapezoidal grid. Each path has 64 transitions. `perf_counter` measures wall time for the estimate call, including shock generation, simulation, payoff evaluation, and payoff statistics. Generator setup, CSV writing, and summary reporting run outside the timer.

The local results are in [scratch/runs/p10-04-fixed-grid.csv](scratch/runs/p10-04-fixed-grid.csv). Root `SeedSequence(104)` spawned one child sequence per PCG64 stream in ascending path-count order, then 1-based replication order. Each row records the root seed and a JSON spawn key. For replay, pass the seed and key tuple to `SeedSequence` and initialize `PCG64` from it.

| Paths | Mean price | Estimate SD | RMS SE | Median seconds |
| ---: | ---: | ---: | ---: | ---: |
| 1,024 | 5.177246 | 0.208212 | 0.237472 | 0.002983 |
| 4,096 | 5.186923 | 0.090789 | 0.118536 | 0.012077 |
| 16,384 | 5.181180 | 0.082603 | 0.058975 | 0.048559 |

Each quadrupling should halve sampling dispersion for the fixed-grid price. RMS SE fell by factors of 2.00 and 2.01. Across-replication sample SD fell by 2.29 and 1.10, with sampling variability from 16 estimates per count. Median compute time rose by factors of 4.05 and 4.02 on this pilot run.

All 18 tests passed with `scratch/.venv/bin/python -B -m unittest discover -s tests -v`. The [fixture](tests/test_fixed_grid_pilot.py) checked mean 3, sample SD 2, RMS SE `sqrt(3)/10`, and median 4 seconds. All 48 CSV rows had distinct child streams, and replay from the recorded seeds reproduced every price and standard error exactly.

## Next step

**P10-05 · Paired grid refinement.** Reuse common simulated paths across grids and measure signed adjacent-grid payoff differences with paired sampling intervals. See the [roadmap](ROADMAP.md).
