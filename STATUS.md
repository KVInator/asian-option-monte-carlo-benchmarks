# Current checkpoint

## P10-08 · Scrambled Sobol

Run from the repository root in the existing virtual environment. The first command installs the pinned dependency. Verified on macOS arm64 with Python 3.11.8, NumPy 2.3.1 and SciPy 1.17.0.

```sh
PIP_CACHE_DIR=scratch/cache/pip scratch/.venv/bin/python -m pip install -r requirements.txt
scratch/.venv/bin/python -B scrambled_sobol_pilot.py
scratch/.venv/bin/python -B -m unittest discover -s tests -v
```

The base-case pilot held the grid at 64 intervals and used 16 independent replications per method at 1,024, 4,096 and 16,384 paths. At 16,384 paths the run SD was **0.009204** for Sobol and **0.041990** for plain MC. Median compute times were **0.024203 s** and **0.014206 s**, respectively. The [methodology](docs/methodology.md#scrambled-sobol-on-the-64-interval-grid) gives all six summaries, the Student-t intervals and the seed mapping.

The local CSV `scratch/runs/p10-08-scrambled-sobol.csv` has 96 unique PCG64 child keys from `SeedSequence(108)`. All 96 prices replayed exactly, and all 36 tests passed.

## Next step

**P10-09 · Coupled grid corrections.** Measure per-level variance and cost on nested paths and check dispersion against uncoupled corrections. See the [roadmap](ROADMAP.md).
