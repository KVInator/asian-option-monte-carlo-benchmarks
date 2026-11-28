# Current checkpoint

## P10-12 · Pathwise spot delta

Run from the repository root with the existing virtual environment.

```sh
scratch/.venv/bin/python -B spot_delta_experiment.py --smoke
scratch/.venv/bin/python -B spot_delta_experiment.py
scratch/.venv/bin/python -B -m unittest discover -s tests -v
```

The 256-interval ATM pathwise delta was **0.546233424** with SE **0.002060295** on 65,536 paths in batches of 4,096 with PCG64 seed 112. The five-unit bump had a negative paired gap of **−0.002827311** with approximate 95% interval **[−0.004051750, −0.001602873]**. The smaller bump intervals span zero. Only four paths switched exercise at 0.001.

All 49 tests passed on macOS arm64 with Python 3.11.8 and NumPy 2.3.1. Independent bumped repricing reproduced the 65-path smoke statistics within `5e-11` and matched the exercise counts. The sweep is in `scratch/runs/p10-12-spot-delta.csv`. [Derivation and verification](docs/methodology.md#pathwise-spot-delta) · [Executed notebook](notebooks/spot_delta.ipynb)

### Re-execute the notebook

Select `scratch/.venv/bin/python` with the [pinned notebook dependencies](notebooks/requirements.txt) and run all cells from a fresh kernel. The terminal run used the `asian-price` kernelspec from P10-11, nbclient 0.8.0, nbformat 5.10.4, ipykernel 7.4.0 and Matplotlib 3.10.8.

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

**P10-13 · Delta reference and matched comparison.** Establish the fine-grid delta reference and compare the four methods on the matched cases. [Roadmap](ROADMAP.md)
