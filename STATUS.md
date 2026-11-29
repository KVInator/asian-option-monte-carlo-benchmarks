# Current checkpoint

## P10-13B · Matched spot-delta accuracy and cost

Geometric control gave the fastest eligible quote at all six strike-by-target combinations. At delta RMSE 0.0025, strike 100 selected 2,048 evaluation paths (RMSE 0.001911, screen 0.002438, median 10.954 ms) and strike 120 selected 4,096 (RMSE 0.001481, screen 0.001942, median 20.735 ms). The 1,024-grid check preserved every eligible set. The comparison targets fixed-grid delta.

Run from the repository root. Use the existing virtual environment. For a clean checkout, first run `python3 -m venv scratch/.venv` and `scratch/.venv/bin/python -m pip install -r notebooks/requirements.txt`.

```sh
scratch/.venv/bin/python -B delta_reference_experiment.py
scratch/.venv/bin/python -B spot_delta_experiment.py
scratch/.venv/bin/python -B delta_error_cost.py --smoke
time scratch/.venv/bin/python -B delta_error_cost.py
scratch/.venv/bin/python -B -m unittest discover -s tests -v
```

The first two commands regenerate the input CSVs for a clean checkout. This checkpoint reused the verified P10-13A and P10-12 artifacts. The benchmark recorded 1,024 quotes at PCG64 root 114 and took 98.78 s on macOS 27.2.1 arm64 with Python 3.11.8, NumPy 2.3.1 and SciPy 1.17.0. The maximum Sobol probe peaked at 242.4 MiB RSS. The matrix and batching stayed as specified. All 55 tests passed. All 24 smoke quotes and one full quote per configuration and strike replayed exactly. The CSV check recomputed scores on both grids and verified all 1,536 MLMC level rows. Evidence is under `scratch/runs/p10-13b-*.csv`. [Methodology and decisions](docs/methodology.md#matched-spot-delta-accuracy-and-cost)

### Re-execute the notebook

The [executed notebook](notebooks/spot_delta.ipynb) uses ipykernel 7.4.0 and Matplotlib 3.10.8 in the virtual environment. The following runner uses nbclient 0.8.0 and nbformat 5.10.4 in the terminal Python. Install the kernel once per checkout.

```sh
scratch/.venv/bin/python -B -m ipykernel install --prefix "$PWD/scratch/cache/jupyter" --name asian-price
JUPYTER_PATH="$PWD/scratch/cache/jupyter/share/jupyter" \
JUPYTER_RUNTIME_DIR="$PWD/scratch/cache/jupyter" \
IPYTHONDIR="$PWD/scratch/cache/ipython" MPLCONFIGDIR="$PWD/scratch/cache/matplotlib" \
PYTHONDONTWRITEBYTECODE=1 python3 -B - <<'PY'
import nbformat as nb
from nbclient import NotebookClient

path = "notebooks/spot_delta.ipynb"
book = nb.read(path, as_version=4)
NotebookClient(book, kernel_name="asian-price", timeout=60, record_timing=False).execute()
nb.validate(book)
nb.write(book, path)
PY
```

## Next step

**P10-14 · Release verification.** Reproduce the release configuration from a clean checkout and consolidate the findings. The separate OTM price comparison remains a release item and needs its own reference. [Roadmap](ROADMAP.md)
