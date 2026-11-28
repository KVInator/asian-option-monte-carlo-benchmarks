# Current checkpoint

## P10-13A · Spot-delta references

Run from the repository root in the existing virtual environment.

```sh
scratch/.venv/bin/python -B delta_reference_experiment.py --smoke
scratch/.venv/bin/python -B delta_reference_experiment.py
scratch/.venv/bin/python -B -m unittest discover -s tests -v
```

The 256-interval scoring references are **0.550323123** at strike 100 and **0.081830203** at strike 120. The main 1,024-interval candidates are **0.550297792** and **0.081857826**. All six main estimates meet the **0.00025** sampling half-width budget. All four independent estimates miss it. The independent 1,024-grid checks differ from the main estimates by −0.2997 and −0.0999 combined SEs (main minus independent). All paired refinement intervals span zero.

The full design kept the requested path counts and used PCG64 seed 113 and batches of 2,048. Smoke replay verified the saved statistics. All 52 tests passed, including central differentiation of the geometric price, deterministic equality and the one-interval arithmetic delta. The reference, refinement and diagnostic CSVs are under `scratch/runs/p10-13a-*.csv`. [Methodology and tables](docs/methodology.md#controlled-spot-delta-references) · [Executed delta notebook](notebooks/spot_delta.ipynb)

### Re-execute the notebook

Generate the original fixed-grid sweep with `scratch/.venv/bin/python -B spot_delta_experiment.py` when its CSV needs regenerating. Generate the new reference CSVs with the command above. The notebook ran in a fresh virtual-environment kernel with ipykernel 7.4.0 and Matplotlib 3.10.8. The terminal runner used nbclient 0.8.0 and nbformat 5.10.4.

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

**P10-13B · Matched delta accuracy and cost.** Compare all four methods at delta RMSE targets 0.010, 0.005, and 0.0025 using the 256-grid ATM and OTM references. The OTM price comparison remains a separate release item. [Roadmap](ROADMAP.md)
