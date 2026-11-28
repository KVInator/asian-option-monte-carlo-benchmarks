# Current checkpoint

## P10-02 · Simulate exact GBM grid nodes

The Mac checkout was verified with Python 3.11.8 and NumPy 2.3.1, pinned in [requirements.txt](requirements.txt). Run from the repository root.

```sh
python3 -m venv scratch/.venv
scratch/.venv/bin/python -m pip install --no-cache-dir -r requirements.txt
scratch/.venv/bin/python -B gbm.py
scratch/.venv/bin/python -B -m unittest discover -s tests -v
```

The [demo](gbm.py) draws a `(2, 2)` shock matrix with NumPy's PCG64 generator and seed 42. It uses initial spot 100, annual rate 0.07, annual dividend yield 0.03, annualized volatility 0.20, and maturity 0.50 years. The `(2, 3)` spot matrix has one row per path and columns at times 0, 0.25, and 0.50 years.

```text
[[100.00000000 103.61083341  93.84490599]
 [100.00000000 108.33359462 119.61422555]]
```

All 12 tests passed. The [GBM checks](tests/test_gbm.py) match `[100, 111.07106104, 101.00501671]` for shocks `[+1, -1]` and `[100, 101.00501671, 102.02013400]` for zero volatility. These rounded paths come from the analytical log returns. Tests compare unrounded values with an absolute tolerance of `1e-12` price units, verify that batched rows match separately evaluated paths, and check same-seed replay and input validation.

## Next step

**P10-03 · Estimate a price by plain Monte Carlo.** Combine simulated paths and discounted payoffs into a sample mean, standard error, and approximate 95% sampling interval. See the [roadmap](ROADMAP.md).
