# Current checkpoint

## P10-01 · Discount one Asian payoff

Verified the P10-00 setup before implementation. The Mac checkout and the default branch `main` of the private GitHub repository `KVInator/asian-option-simulation-benchmarks` both pointed to `72ed0ff`, authored and committed by KVInator.

Run the [example](asian_payoff.py) from the repository root. It uses Python 3.11.8 and the standard library. The supplied spots are `[100, 110, 140]`, with strike 100, continuously compounded annual rate 0.05, and maturity one year. The endpoint half weights give a weighted sum of 230 across two intervals.

```sh
python3 asian_payoff.py
```

```text
Trapezoidal average = 115
Discounted payoff = 14.26844137
```

`python3 -B -m unittest discover -s tests -v` passed all five [checks](tests/test_asian_payoff.py). They cover the example, the constant path, the zero-payoff path, empty and single-observation paths, and a single interval with half-year discounting. Nonzero payoff checks use an absolute tolerance of `1e-12` price units.

## Next step

**P10-02 · Simulate exact GBM grid nodes.** Run a small seeded simulation and check the exact transition on supplied normal increments and the zero-volatility path. See the [roadmap](ROADMAP.md).
