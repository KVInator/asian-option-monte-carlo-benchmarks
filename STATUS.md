# Current checkpoint

## P10-05 · Paired grid refinement

Run from the repository root with the existing Mac virtual environment. Verified with Python 3.11.8 and NumPy 2.3.1.

```sh
scratch/.venv/bin/python -B paired_grid_pilot.py
```

The [pilot](paired_grid_pilot.py) uses the P10-03 base case with spot and strike 100, one-year maturity, rate 0.05, dividend yield 0.02, and volatility 0.20. It drew 65,536 independent paths on the 256-interval GBM grid from one PCG64 stream with seed 105 in 16 batches of 4,096 paths. For each grid with `m` intervals it used every `256 // m`th spot column, including inception and expiry. The paired difference is the discounted fine payoff minus the discounted coarse payoff on the same path.

The [summary CSV](scratch/runs/p10-05-paired-grid.csv) records all five estimates with the run settings. The paired SE uses the sample standard deviation of the pathwise differences divided by `sqrt(65536)`.

| Grid pair | Mean difference | Paired SE | Approx. 95% sampling interval |
| --- | ---: | ---: | ---: |
| 8→16 | +0.00461420 | 0.00184766 | [+0.00099279, +0.00823561] |
| 16→32 | +0.00179026 | 0.00092581 | [-0.00002434, +0.00360485] |
| 32→64 | -0.00002289 | 0.00046412 | [-0.00093257, +0.00088679] |
| 64→128 | +0.00019198 | 0.00023248 | [-0.00026368, +0.00064764] |
| 128→256 | +0.00010951 | 0.00011579 | [-0.00011744, +0.00033646] |

Only 8→16 resolved a change at this precision. Its interval lies above zero, and the other four intervals span zero. The intervals quantify sampling uncertainty in adjacent-grid differences. The residual bias relative to continuous averaging remains open.

All 21 tests passed with `scratch/.venv/bin/python -B -m unittest discover -s tests -v`. The [fixtures](tests/test_paired_grid_pilot.py) verified the two signed corrections, their zero mean and paired SE of `5 * exp(-0.05)` to an absolute tolerance of `1e-12`, zero corrections on constant paths, and agreement across batch sizes. An independent quadrature and statistics calculation agreed with every CSV mean, SE, and bound to `1e-13` price units.

## Next step

**P10-06 · Geometric Asian control variates.** Match the geometric payoff to the trapezoidal weights and estimate its control coefficient on independent pilot paths. See the [roadmap](ROADMAP.md).
