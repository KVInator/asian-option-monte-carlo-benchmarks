# Asian Option Simulation Benchmarks

The release compares plain Monte Carlo, Monte Carlo with a geometric Asian control, scrambled Sobol and multilevel Monte Carlo for fixed-strike arithmetic Asian calls. The synthetic case uses risk-neutral GBM with initial spot 100, maturity one year, rate 5%, dividend yield 2% and annualized volatility 20%. The strikes are 100 and 120.

## Release findings

The comparisons score price and pathwise spot delta on the same 256-interval trapezoidal grid, including both endpoints. The targets are absolute RMSE in price units or delta units. A configuration qualifies when the 95th percentile of bootstrapped quote RMSE plus the reference sampling half-width is at or below the target.

One-shot cost is the median wall time of 32 independent quotes per configuration. The timer covers setup through estimation, including the geometric control fit, Sobol scrambling or MLMC allocation as applicable. Reference construction, warm-up, audits and file writes run outside quote timing.

Geometric control gave the lowest observed eligible median in all 12 cases in the clean-checkout run. The table gives evaluation paths and median milliseconds. Every controlled quote also pays for a fresh 256-path fit.

| Quantity | Absolute RMSE target | Strike 100 paths / ms | Strike 120 paths / ms |
| --- | ---: | ---: | ---: |
| Price | 0.10 | 16 / 1.602 | 16 / 1.570 |
| Price | 0.05 | 32 / 1.670 | 32 / 1.690 |
| Price | 0.025 | 128 / 2.063 | 128 / 1.909 |
| Delta | 0.010 | 128 / 2.235 | 128 / 2.250 |
| Delta | 0.005 | 512 / 4.075 | 512 / 3.986 |
| Delta | 0.0025 | 2,048 / 11.251 | 4,096 / 21.094 |

At the 0.10 price target, median timing intervals overlap for the 16- and 32-path configurations at both strikes. Using the 1,024-grid references preserved all selections and eligibility flags. Bias relative to continuous averaging remains unresolved. [Release audit, uncertainty and timing changes](docs/methodology.md#clean-checkout-release-verification)

## Notebooks

- [Plain Monte Carlo baseline](notebooks/plain_mc_baseline.ipynb) covers fixed-grid sampling and paired grid refinements.
- [Price references](notebooks/price_reference.ipynb) shows the controlled references and independent checks at both strikes.
- [Matched price accuracy and cost](notebooks/price_error_cost.ipynb) shows price error versus time and tolerance selections.
- [Spot delta](notebooks/spot_delta.ipynb) covers the bump check, references and matched accuracy versus cost.

## Reproduce the release

Run this block from the root of a fresh checkout, or a detached worktree of the release commit. Use Python 3.11.8, as in the verified macOS arm64 run. If needed, set `RELEASE_PYTHON` to that interpreter's absolute path. The block creates a fresh virtual environment, runs the tests and all notebook inputs in order, and executes each notebook in its own kernel. Generated CSVs, dependency records and caches go under `scratch/`. The notebook outputs are updated in the verification checkout.

```sh
(
set -eu
mkdir -p scratch/runs scratch/cache
git rev-parse HEAD > scratch/runs/source-commit.txt
release_python="${RELEASE_PYTHON:-python3}"
"$release_python" --version
"$release_python" -m venv scratch/.venv
export PIP_CACHE_DIR="$PWD/scratch/cache/pip"
py=scratch/.venv/bin/python
"$py" -m pip install -r notebooks/requirements.txt
"$py" -m pip check
"$py" -m pip freeze > scratch/runs/dependencies.txt

"$py" -B -m unittest discover -s tests -v
"$py" -B fixed_grid_pilot.py
"$py" -B paired_grid_pilot.py
"$py" -B reference_experiment.py
"$py" -B otm_reference_experiment.py
"$py" -B price_error_cost.py
"$py" -B price_error_cost.py --strike 120
"$py" -B spot_delta_experiment.py
"$py" -B delta_reference_experiment.py
"$py" -B delta_error_cost.py

export JUPYTER_PATH="$PWD/scratch/cache/jupyter/share/jupyter"
export JUPYTER_RUNTIME_DIR="$PWD/scratch/cache/jupyter"
export JUPYTER_CONFIG_DIR="$PWD/scratch/cache/jupyter/config"
export IPYTHONDIR="$PWD/scratch/cache/ipython"
export MPLCONFIGDIR="$PWD/scratch/cache/matplotlib"
export PYTHONDONTWRITEBYTECODE=1
"$py" -B -m ipykernel install --prefix "$PWD/scratch/cache/jupyter" --name asian-release
"$py" -B - <<'PY'
from pathlib import Path

import nbformat
from nbclient import NotebookClient

for path in sorted(Path("notebooks").glob("*.ipynb")):
    book = nbformat.read(path, as_version=4)
    NotebookClient(book, kernel_name="asian-release", timeout=60, record_timing=False).execute()
    nbformat.validate(book)
    nbformat.write(book, path)
    print(f"Executed {path}")
PY
)
```

The [roadmap](ROADMAP.md) covers geometric control variates, a high-resolution reference, randomized quasi-Monte Carlo, multilevel Monte Carlo, and matched price and delta comparisons. [STATUS.md](STATUS.md) records the current checkpoint.
