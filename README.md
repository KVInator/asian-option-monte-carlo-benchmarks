# Arithmetic Asian Option Benchmarks

A matched accuracy and cost study of four simulation methods for fixed-strike
arithmetic Asian calls. It compares price and pathwise spot delta under
risk-neutral geometric Brownian motion. Independent quotes, controlled numerical
references, and quote-level bootstrap intervals make the comparison reproducible.

[Research notebook](notebooks/asian_option_benchmarks.ipynb) · [Reproduction](#reproduce-the-study)

![Price error versus median quote time at strikes 100 and 120](docs/figures/price-accuracy-cost.png)

Markers show point RMSE. Vertical bars extend to the eligibility screen,
horizontal bars show 95% bootstrap intervals for the median, and dashed lines
mark the targets.

## Model and estimators

The synthetic cases use spot $S_0=100$, maturity $T=1$ year, rate $r=5\%$,
dividend yield $q=2\%$, volatility $\sigma=20\%$, and strikes $K=100$ and $120$.
With $\Delta t=T/m$, the simulator uses exact GBM transitions

$$
S_{j+1}=S_j\exp\!\left[(r-q-\tfrac12\sigma^2)\Delta t+
          \sigma\sqrt{\Delta t}\,Z_{j+1}\right].
$$

The grid average uses trapezoidal weights, including both endpoints. For
$A_m=(S_0/2+\sum_{j=1}^{m-1}S_j+S_m/2)/m$, the price and delta are

$$
V_m=e^{-rT}\mathbb E[(A_m-K)^+],\qquad
\Delta_m=e^{-rT}\mathbb E\!\left[\frac{A_m}{S_0}
                                       \mathbf1_{\{A_m>K\}}\right].
$$

| Method | Estimator |
| --- | --- |
| Plain Monte Carlo | A sample mean of independent path observations. |
| Geometric control | Adjusts the sample mean with an exact geometric Asian price or delta. Each quote fits its coefficient on 256 independent pilot paths. |
| Scrambled Sobol | Uses a fresh power-of-two scrambled net for the chronological normal increments. |
| Multilevel Monte Carlo | Sums means of coupled fine-minus-coarse corrections from 8 to 256 intervals. An independent pilot allocates production samples. |

The [notebook](notebooks/asian_option_benchmarks.ipynb) derives the geometric
control, shows the common-shock bump check for delta, and reports reference
precision and paired grid refinements.

## Matched results

All configurations target the 256-interval grid. Each quantity and strike uses
16 configurations with 32 independent quotes each. For reference
$\theta_{\mathrm{ref}}$, the score is

$$
\widehat{\mathrm{RMSE}}
 =\sqrt{\frac{1}{32}\sum_{j=1}^{32}(\widehat\theta_j-\theta_{\mathrm{ref}})^2}.
$$

Eligibility requires the 95th percentile of quote-level bootstrapped RMSE plus
the reference sampling half-width to be at or below the absolute target. Cost
is median one-shot wall time, including the fit, scramble, or allocation work
used by the method. Reference construction and output generation are timed
outside the quote.

Geometric control gave the lowest eligible median for all 12 tested cases.
The table reports its evaluation paths, point RMSE and median time, including
the fresh 256-path fit.

| Quantity | Absolute RMSE target | Strike 100 paths / RMSE / ms | Strike 120 paths / RMSE / ms |
| --- | ---: | ---: | ---: |
| Price | 0.1 | 16 / 0.048270 / 1.806 | 32 / 0.030219 / 1.979 |
| Price | 0.05 | 32 / 0.030169 / 1.894 | 32 / 0.030219 / 1.979 |
| Price | 0.025 | 128 / 0.019095 / 2.386 | 128 / 0.017465 / 2.485 |
| Delta | 0.01 | 128 / 0.006748 / 2.855 | 128 / 0.006155 / 2.354 |
| Delta | 0.005 | 512 / 0.003248 / 4.914 | 512 / 0.003325 / 4.175 |
| Delta | 0.0025 | 2,048 / 0.001911 / 15.320 | 4,096 / 0.001481 / 28.095 |

![Delta error versus median quote time at strikes 100 and 120](docs/figures/delta-accuracy-cost.png)

The 1,024-interval reference check preserved all eligibility decisions. At
strike 120, the 2,048-path delta control scored 0.002071 in point RMSE and
0.002542 on the screen, leaving eligibility unresolved at the 0.0025 target.
The 0.025 price target is about 0.48% of the ATM reference and 5.78% of the
OTM reference. The strike-120 price run selected 32 paths at the 0.10 target on Linux.
The 16- and 32-path timing intervals overlap, and the earlier macOS run
selected 16 paths. Both configurations pass the accuracy screen.
Bias relative to continuous averaging remains unresolved.

## Reproduce the study

The published charts and timings use Linux x86-64, Python 3.12.14,
NumPy 2.3.1 and SciPy 1.17.0. The study accepts Python 3.11 or 3.12.
From the repository root on macOS or Linux:

~~~sh
python3 -m venv scratch/.venv
scratch/.venv/bin/python -m pip install -r notebooks/requirements.txt
scratch/.venv/bin/python -B -m unittest discover -s tests -v
scratch/.venv/bin/python -B -m asian_options.study
~~~

The study runs the reference and benchmark experiments in dependency order,
writes CSVs to `scratch/runs`, and executes the notebook in a fresh IPython session.
Use the same command with `--render-only` to regenerate the notebook and figures
from an existing full run. The CSVs record RNG streams, transition counts,
the observed timings, and the bootstrap decisions. The two README figures
come from the same full run as the executed notebook.

The [asian_options package](asian_options/) contains the GBM model, payoff
and delta observations, samplers, control variates, and multilevel estimator.
Its [experiments subpackage](asian_options/experiments/) owns reference
construction and benchmark reporting. The notebook presents the saved
evidence from those implementations.
