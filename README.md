# Asian Option Simulation Benchmarks

How much computation does it take to estimate the price or spot delta of a continuously averaged arithmetic Asian call to a stated tolerance? The benchmark starts with risk-neutral geometric Brownian motion (GBM). It compares simulation methods on the same contract and tracks two sources of numerical error: sampling uncertainty and the bias from approximating the time average on a grid.

## Matched ATM price comparison

On the 256-interval base case, geometric control gave the fastest observed eligible median at each RMSE target. Every quote includes a fresh 256-path coefficient fit. Each row uses 32 independent quotes on macOS arm64.

| RMSE target | Evaluation paths | Point RMSE | Eligibility screen | Median quote (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 0.10 | 16 | 0.04827 | 0.05776 | 1.512 |
| 0.05 | 32 | 0.03017 | 0.03769 | 1.578 |
| 0.025 | 128 | 0.01910 | 0.02406 | 1.940 |

At 0.10 the 16- and 32-path timings were close. The finer reference gave the same selections. The plot and tolerance table cover plain MC, geometric control, scrambled Sobol and MLMC. [Executed comparison notebook](notebooks/price_error_cost.ipynb) · [Methodology and run commands](docs/methodology.md#matched-atm-price-accuracy-and-cost)

## Matched strike-120 price comparison

Geometric control selected the same evaluation budgets at strike 120 on the same absolute RMSE scale. Each quote includes an independent 256-path fit.

| RMSE target | Evaluation paths | Point RMSE | Eligibility screen | Median quote (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 0.10 | 16 | 0.05486 | 0.07308 | 1.540 |
| 0.05 | 32 | 0.03022 | 0.03607 | 1.638 |
| 0.025 | 128 | 0.01746 | 0.02343 | 1.925 |

At 0.10 the 16- and 32-path median intervals overlap. The 1,024-grid reference preserved every eligibility decision. [Executed ATM and OTM comparison](notebooks/price_error_cost.ipynb) · [Methodology and run commands](docs/methodology.md#matched-strike-120-price-accuracy-and-cost)

## Matched spot-delta comparison

On the same 256-interval grid, geometric control gave the fastest eligible median at all three RMSE targets at strikes 100 and 120. The 1,024-interval sensitivity check preserved all selections.

| Delta RMSE target | Strike 100 evaluation paths / median ms | Strike 120 evaluation paths / median ms |
| ---: | ---: | ---: |
| 0.010 | 128 / 2.162 | 128 / 2.108 |
| 0.005 | 512 / 3.967 | 512 / 3.936 |
| 0.0025 | 2,048 / 10.954 | 4,096 / 20.735 |

Each quote includes its own 256-path coefficient fit. At strike 120, the 2,048-path configuration had point RMSE 0.002071 and its uncertainty screen was 0.002542. [Executed spot delta notebook](notebooks/spot_delta.ipynb) · [Methodology and run commands](docs/methodology.md#matched-spot-delta-accuracy-and-cost)

## Fixed-grid spot delta

The ATM pathwise delta was **0.546233424** with SE **0.002060295** on 256 intervals. The common-shock sweep resolved a negative gap for the five-unit bump. The smaller paired intervals span zero. [Executed spot delta notebook](notebooks/spot_delta.ipynb) · [Derivation and sweep](docs/methodology.md#pathwise-spot-delta)

## Plain Monte Carlo baseline

The base case is an at-the-money call with spot and strike 100, one-year maturity, a 5% continuously compounded risk-free rate, a 2% dividend yield and 20% annualized volatility. The simulator samples exact GBM values at grid nodes and uses the trapezoidal rule for the arithmetic average.

| Experiment | Result | Interpretation |
| --- | --- | --- |
| Seeded price, 16,384 paths and 64 intervals | Price **5.13332146**. Standard error **0.05912383**. Approximate 95% sampling interval **[5.01743875, 5.24920417]**. | The interval targets the expected discounted payoff on the 64-interval grid. |
| Fixed grid, 16 replications per sample size | RMS standard error **0.237472 → 0.118536 → 0.058975** at **1,024 → 4,096 → 16,384** paths. | Each quadrupling of the path count roughly halved the reported standard error. |
| Paired grid refinement, 65,536 paths | **8→16** intervals changed the mean payoff by **+0.00461420**, with a pointwise 95% sampling interval of **[+0.00099279, +0.00823561]**. | The four finer pairs have intervals that span zero. Bias relative to continuous averaging remains unresolved. |

[Methodology and results](docs/methodology.md) gives the pricing equations, experimental settings, full tables, validation checks and interpretation. The [baseline notebook](notebooks/plain_mc_baseline.ipynb) plots the sampling and refinement results from the generated CSVs.

## Reproduce the baseline

Create a virtual environment and install the pinned dependencies once per checkout.

```sh
python3 -m venv scratch/.venv
scratch/.venv/bin/python -m pip install -r requirements.txt
```

Run these commands from the repository root using the existing environment.

```sh
scratch/.venv/bin/python -B asian_mc.py
scratch/.venv/bin/python -B fixed_grid_pilot.py
scratch/.venv/bin/python -B paired_grid_pilot.py
scratch/.venv/bin/python -B -m unittest discover -s tests -v
```

The pilots write their CSVs to `scratch/runs/`. To view the results interactively, install the [notebook dependencies](notebooks/requirements.txt) with `scratch/.venv/bin/python -m pip install -r notebooks/requirements.txt` and select that interpreter as the notebook kernel.

The [roadmap](ROADMAP.md) covers geometric control variates, a high-resolution reference, randomized quasi-Monte Carlo, multilevel Monte Carlo, and matched price and delta comparisons. [STATUS.md](STATUS.md) records the current checkpoint.
