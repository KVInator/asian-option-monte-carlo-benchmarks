# Current checkpoint

## P10-10 · Fixed-grid multilevel Monte Carlo

Run from the repository root in the existing virtual environment. Verified on macOS arm64 with Python 3.11.8 and NumPy 2.3.1.

```sh
scratch/.venv/bin/python -B mlmc_experiment.py
scratch/.venv/bin/python -B -m unittest discover -s tests -v
```

The 256-interval MLMC estimate was **5.19002671**, with an approximate 95% sampling interval of **[5.15191355, 5.22813986]**. The SE was **0.01991225** predicted and **0.01944549** realized, meeting the 0.020 sampling target. The 131,072-path direct estimate was **5.16111288**. MLMC minus direct was **+1.0143 combined SEs**.

The last 128 → 256 correction was +0.00086337 with interval [−0.00197643, +0.00370317]. The separate P10-07 256 → 512 interval also spans zero at a finer scale. These checks leave continuous-price bias unresolved.

Pilot, production and direct work took **0.015058 s**, **0.025908 s** and **0.458018 s**, respectively. The per-level counts, timings and `SeedSequence(110)` keys are in `scratch/runs/p10-10-levels.csv` and `scratch/runs/p10-10-summary.csv`. All 42 tests passed and the saved statistics replayed. [Methodology and tables](docs/methodology.md#fixed-grid-multilevel-monte-carlo)

## Next step

**P10-11 · Matched price accuracy and cost.** Compare repeated estimates against the numerical reference on the agreed experiment matrix. See the [roadmap](ROADMAP.md).
