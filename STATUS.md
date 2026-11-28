# Current checkpoint

## P10-09 · Coupled grid corrections

Run from the repository root in the existing virtual environment. Verified on macOS arm64 with Python 3.11.8 and NumPy 2.3.1.

```sh
scratch/.venv/bin/python -B coupled_grid_pilot.py
scratch/.venv/bin/python -B -m unittest discover -s tests -v
```

The base-case pilot used 32,768 samples per level, batches of 4,096 and independent PCG64 children of `SeedSequence(109)`. From 8 → 16 through 128 → 256, correction variance fell **3.96–4.12× per doubling**. Only 8 → 16 excluded zero in its pointwise 95% sampling interval. In the separate 16,384-row 32 → 64 diagnostic, the uncoupled variance was **8,211.93×** the coupled variance and the mean difference was about one paired SE.

The timer covers batched draws, simulation, payoffs, subtraction and storing observations. Setup, statistics and CSV writing are outside the timer. Results and timings are in `scratch/runs/p10-09-levels.csv` and `scratch/runs/p10-09-diagnostic.csv`. All 39 tests passed, including the summed-shock identity and signed variance fixture. [Methodology and tables](docs/methodology.md#coupled-grid-corrections)

## Next step

**P10-10 · MLMC telescoping estimator.** Use these level variance and cost measurements to allocate samples and validate the level sum against a direct fine-grid price. See the [roadmap](ROADMAP.md).
