# Current checkpoint

## P10-03 · Estimate an Asian call price by plain Monte Carlo

Verified in the existing Mac `scratch/.venv` with Python 3.11.8 and NumPy 2.3.1. Run commands from the repository root.

### One-time setup for a new checkout

```sh
python3 -m venv scratch/.venv
scratch/.venv/bin/python -m pip install --no-cache-dir -r requirements.txt
```

### Demo and tests with the existing environment

```sh
scratch/.venv/bin/python -B asian_mc.py
scratch/.venv/bin/python -B -m unittest discover -s tests -v
```

The [demo](asian_mc.py) uses spot and strike 100, maturity one year, annual rate 0.05, annual dividend yield 0.02, annualized volatility 0.20, and PCG64 seed 42. The reported interval is the sample mean plus or minus 1.96 standard errors for the price on the 64-interval trapezoidal grid.

```text
Paths = 16,384
Time intervals = 64
Price = 5.13332146
Sample standard deviation = 7.56785049
Standard error = 0.05912383
Approximate 95% sampling interval for the fixed-grid price = [5.01743875, 5.24920417]
```

All 17 tests passed. The hand calculation for `[0, 2, 4, 6]` verified mean 3, sample variance `20/3`, standard error `sqrt(5/3)`, and both interval bounds. The constant-spot Asian check used 32 paths, 64 intervals, and PCG64 seed 44. It matched `9.51229424500714` with zero sampling error to an absolute tolerance of `1e-12` price units.

The [European terminal-payoff test](tests/test_asian_mc.py) used the demo model and grid, 65,536 paths, and PCG64 seed 43. The estimate was `9.29812531` with standard error `0.05435820`, or `+1.3084` standard errors from the Black–Scholes reference `9.22700550815404`. The check passed the four-standard-error threshold.

## Next step

**P10-04 · Vary the path count on a fixed grid.** Run repeated plain Monte Carlo estimates and compare empirical dispersion and reported standard errors across path counts. See the [roadmap](ROADMAP.md).
