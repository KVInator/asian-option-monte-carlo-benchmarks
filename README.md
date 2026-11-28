# Asian Option Simulation Benchmarks

How much computation does it take to estimate the price or spot delta of a continuously averaged arithmetic Asian call to a stated tolerance? The benchmark starts with risk-neutral geometric Brownian motion (GBM). It compares simulation methods on the same contract and tracks two sources of numerical error: sampling uncertainty and the bias from approximating the time average on a grid.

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
