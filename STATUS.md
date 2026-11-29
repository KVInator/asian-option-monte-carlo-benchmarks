# Current checkpoint

## P10-14A · Strike-120 price reference

The main 256-grid price is **0.432620592** with sampling half-width **0.000602863**. The main 1,024-grid price is **0.432625508** with half-width **0.000602937**. Both meet the 0.00125 budget. Main minus independent is +0.5317 and +0.5538 combined SEs, respectively, below the 1.96 diagnosis threshold. All four paired grid-sensitivity intervals span zero.

Run from the repo root with `scratch/.venv`. On a clean checkout, create it with `python3 -m venv scratch/.venv` and install `notebooks/requirements.txt` using its Python.

```sh
scratch/.venv/bin/python -B otm_reference_experiment.py --smoke
time scratch/.venv/bin/python -B otm_reference_experiment.py
scratch/.venv/bin/python -B -m unittest discover -s tests -v
```

The run used the predeclared PCG64 root 115 and path counts, taking 13.602 s on macOS 27.2.1 arm64 with Python 3.11.8 and NumPy 2.3.1. The 256-grid fixture and both smoke run replays passed. All 56 tests passed. The isolated ATM rerun reproduced all saved numerical fields, and both original CSVs were preserved byte for byte. The new evidence is under `scratch/runs/p10-14a-*.csv`. [Methodology and tables](docs/methodology.md#strike-120-price-reference)

### Re-execute the notebook

For a clean checkout, also generate the ATM input CSVs with `scratch/.venv/bin/python -B reference_experiment.py`. The [executed notebook](notebooks/price_reference.ipynb) used ipykernel 7.4.0 and Matplotlib 3.10.8 in the virtual environment, with nbclient 0.8.0 and nbformat 5.10.4 in the terminal Python. Install the kernel once per checkout.

```sh
scratch/.venv/bin/python -B -m ipykernel install --prefix "$PWD/scratch/cache/jupyter" --name asian-price
JUPYTER_PATH="$PWD/scratch/cache/jupyter/share/jupyter" \
JUPYTER_RUNTIME_DIR="$PWD/scratch/cache/jupyter" \
IPYTHONDIR="$PWD/scratch/cache/ipython" MPLCONFIGDIR="$PWD/scratch/cache/matplotlib" \
PYTHONDONTWRITEBYTECODE=1 python3 -B - <<'PY'
import nbformat as nb
from nbclient import NotebookClient

path = "notebooks/price_reference.ipynb"
book = nb.read(path, as_version=4)
NotebookClient(book, kernel_name="asian-price", timeout=60, record_timing=False).execute()
nb.validate(book)
nb.write(book, path)
PY
```

## Next step

**P10-14B · Matched strike-120 price accuracy and cost.** Use the 256-grid main reference for scoring and the 1,024-grid main reference for sensitivity. P10-14C follows with release verification. [Roadmap](ROADMAP.md)
