# Current checkpoint

## P10-06 · Geometric Asian control variate

Run from the repository root in the existing Mac virtual environment. Verified on an Apple M2 with Python 3.11.8 and NumPy 2.3.1.

```sh
scratch/.venv/bin/python -B geometric_control_pilot.py
```

The P10-03 base case uses spot and strike 100, one-year maturity, rate 0.05, dividend yield 0.02 and volatility 0.20. At 64 intervals, PCG64 children of `SeedSequence(106)` supplied 8,192 fit paths (key `(0,)`) and 65,536 independent evaluation paths (key `(1,)`), in batches of 4,096. The plain and controlled estimates share every evaluation path. The fitted coefficient was `1.03505584`. The geometric evaluation mean `4.94724231` was `1.3505` standard errors below its exact value `4.985604174896`.

| Arithmetic estimator | Price | Standard error | Approx. 95% sampling interval |
| --- | ---: | ---: | ---: |
| Plain | 5.13972064 | 0.02940488 | [5.08208708, 5.19735420] |
| Controlled | 5.17942731 | 0.00079890 | [5.17786146, 5.18099316] |

The plain-to-controlled sample variance ratio was **1,354.73**. Common evaluation took `0.196891` s and the added control evaluation took `0.017833` s. One-shot controlled cost was `0.247308` s including the analytic valuation, pilot paths and coefficient fit. The [methodology](docs/methodology.md#geometric-asian-control-variate) records the derivation and timing breakdown. The [run CSV](scratch/runs/p10-06-geometric-control.csv) contains the full results and settings.

All 28 tests passed with `scratch/.venv/bin/python -B -m unittest discover -s tests -v`. Tests covered the one-interval variance, the deterministic limit, a weighted path, the exact 64-interval value, and recovery of plain estimates with a zero-variance pilot control. Independent Brownian covariance and direct quadrature verified the reported evaluation results.

## Next step

**P10-07 · Establish the numerical price reference.** Set accuracy and compute budgets, then estimate a fine-grid reference using independent streams. Quantify sampling error and investigate residual grid bias. See the [roadmap](ROADMAP.md).
