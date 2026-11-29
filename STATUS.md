# Current checkpoint

## P10-14B · Matched strike-120 price accuracy and cost

Geometric control gave the fastest eligible median at all three targets. At 0.10, 0.05 and 0.025, the selected evaluation budgets were 16, 32 and 128 paths, with medians of 1.540, 1.638 and 1.925 ms. The 16- and 32-path median intervals overlap at 0.10. The 1,024-grid reference preserves all selections and eligibility flags.

Run from the repo root with `scratch/.venv`. On a clean checkout create it with `python3 -m venv scratch/.venv` and run `scratch/.venv/bin/python -m pip install -r notebooks/requirements.txt`.

```sh
scratch/.venv/bin/python -B otm_reference_experiment.py
scratch/.venv/bin/python -B price_error_cost.py --strike 120 --smoke
time scratch/.venv/bin/python -B price_error_cost.py --strike 120
scratch/.venv/bin/python -B -m unittest discover -s tests -v
```

This checkpoint reused the verified P10-14A reference CSV (commit `ade37bd`). The full run used root 116 and completed 512 quotes in 60.85 s on macOS 27.2.1 arm64 with Python 3.11.8, NumPy 2.3.1 and SciPy 1.17.0. All 57 tests passed. The 12 smoke quotes and one full quote per configuration at both strikes replayed exactly. All scores and decisions were recomputed from the saved quotes. The ATM CSVs were preserved byte for byte. Strike-120 evidence is in `scratch/runs/p10-14b-*.csv`. [Methodology and tables](docs/methodology.md#matched-strike-120-price-accuracy-and-cost)

### Re-execute the notebook

Generate both contracts' CSVs for a clean checkout. The existing ATM commands are `scratch/.venv/bin/python -B reference_experiment.py` and `scratch/.venv/bin/python -B price_error_cost.py`. The [executed comparison notebook](notebooks/price_error_cost.ipynb) used ipykernel 7.4.0 and Matplotlib 3.10.8 in the virtual environment, with nbclient 0.8.0 and nbformat 5.10.4 in the terminal Python. Install the kernel once per checkout.

```sh
scratch/.venv/bin/python -B -m ipykernel install --prefix "$PWD/scratch/cache/jupyter" --name asian-price
JUPYTER_PATH="$PWD/scratch/cache/jupyter/share/jupyter" \
JUPYTER_RUNTIME_DIR="$PWD/scratch/cache/jupyter" \
IPYTHONDIR="$PWD/scratch/cache/ipython" MPLCONFIGDIR="$PWD/scratch/cache/matplotlib" \
PYTHONDONTWRITEBYTECODE=1 python3 -B - <<'PY'
import nbformat as nb
from nbclient import NotebookClient

path = "notebooks/price_error_cost.ipynb"
book = nb.read(path, as_version=4)
NotebookClient(book, kernel_name="asian-price", timeout=60, record_timing=False).execute()
nb.validate(book)
nb.write(book, path)
PY
```

## Next step

**P10-14C · Clean-checkout release verification.** Reproduce the documented release runs and consolidate what the four-method price and delta comparisons establish. [Roadmap](ROADMAP.md)
