# Current checkpoint

## P10-07 · Base-case price reference

From the repository root, using the existing Mac environment (Apple M2, Python 3.11.8, NumPy 2.3.1):

```sh
scratch/.venv/bin/python -B reference_experiment.py
scratch/.venv/bin/python -B -m unittest discover -s tests -v
```

The 1,024-interval controlled reference is **5.179616730**, with a 95% sampling interval of **[5.178516351, 5.180717109]**. Its half-width of **0.001100379** and the 1,024 → 2,048 grid diagnostic of **0.000007657** both meet the 0.00125 component budget. The independent 1,024-interval price was 5.179250954, a difference of +0.3767 combined SE (main minus independent). These checks support the provisional 0.025 price target. Continuous-grid bias remains subject to the first-order assumption.

PCG64 children of `SeedSequence(107)` supplied separate fit and evaluation streams for the main run (keys 0, 1) and independent check (keys 2, 3). Both used 8,192 fit paths and batches of 2,048. The main run evaluated 131,072 paths at 256, 512 and 1,024 intervals. The check evaluated 65,536 at 1,024 and 2,048. Full settings, prices, paired corrections and timings are in `scratch/runs/p10-07-reference.csv`, with the budget checks in `scratch/runs/p10-07-diagnostics.csv`.

All 31 tests passed, including the exact one-interval identity, recorded plain-MC baseline and full-sample check of the batched estimates. See the [methodology](docs/methodology.md#base-case-price-reference) and [executed notebook](notebooks/price_reference.ipynb).

## Next step

**P10-08 · Scrambled Sobol.** Estimate fixed-grid sampling uncertainty across independent scrambles. See the [roadmap](ROADMAP.md).
