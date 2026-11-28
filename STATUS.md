# Current checkpoint

## P10-11 · Matched ATM price accuracy and cost

Run from the repository root with the existing virtual environment. The comparison used macOS 27.2.1 arm64, Python 3.11.8, NumPy 2.3.1 and SciPy 1.17.0.

```sh
PIP_CACHE_DIR=scratch/cache/pip scratch/.venv/bin/python -m pip install -r notebooks/requirements.txt
scratch/.venv/bin/python -B reference_experiment.py
scratch/.venv/bin/python -B price_error_cost.py --smoke
scratch/.venv/bin/python -B price_error_cost.py
scratch/.venv/bin/python -B -m unittest discover -s tests -v
```

The smoke run verified the CSV schema and replayed all 12 quotes. The full run kept the frozen 16 configurations and scored 512 quotes. With a fresh 256-path fit per quote, geometric control gave the lowest eligible median at each target. The evaluation counts were **16, 32 and 128** with medians of **1.512, 1.578 and 1.940 ms** for RMSE targets **0.10, 0.05 and 0.025**. The first two timing intervals overlap. The 1,024-interval reference returned the same selections.

All 45 tests passed. Full score verification replayed one quote per configuration and recomputed the screens and selections. Results are in `scratch/runs/p10-11-{quotes,summary,tolerances,audit}.csv`. The independent MLMC audit was −0.1855 combined SEs from direct MC. [Methodology](docs/methodology.md#matched-atm-price-accuracy-and-cost) · [Executed notebook](notebooks/price_error_cost.ipynb)

### Re-execute the notebook

The terminal execution used the existing `python3` with nbclient 0.8.0 and nbformat 5.10.4. The fresh virtual-environment kernel used ipykernel 7.4.0 and Matplotlib 3.10.8. In a notebook client, select `scratch/.venv/bin/python` and restart the kernel before running all cells.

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

**P10-12 · Pathwise spot delta.** Cross-check against a central bump using common random numbers. The out-of-the-money price comparison remains a separate release item with its own reference. [Roadmap](ROADMAP.md)
