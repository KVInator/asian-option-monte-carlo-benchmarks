# Arithmetic Asian Option Simulation Benchmarks

A matched-accuracy comparison of **plain Monte Carlo, geometric-control
Monte Carlo, scrambled Sobol, and multilevel Monte Carlo** for fixed-strike
arithmetic Asian calls under risk-neutral geometric Brownian motion. Each method
estimates price or spot delta on the same time grid. The comparison charges
method-specific fitting and setup to every independent estimate.

[Executed research notebook](notebooks/asian_option_benchmarks.ipynb) ·
[Reproduction](#implementation-and-reproduction) ·
[Version 1.0.0](https://github.com/KVInator/asian-option-simulation-benchmarks/releases/tag/v1.0.0)

![Price RMSE versus median one-shot time for strikes 100 and 120](docs/figures/price-accuracy-cost.png)

Markers show point RMSE. The top of each vertical bar gives the accuracy screen
used to determine eligibility. Horizontal bars show 95% bootstrap intervals
for median wall time. Dashed lines mark the three price RMSE targets.

## Results at a glance

Geometric control had the lowest observed eligible median in **all 12
quantity, strike, and tolerance comparisons** in the retained Linux run.
At price RMSE 0.025 it used 128 evaluation paths at both strikes. At delta
RMSE 0.0025 it used 2,048 paths at strike 100 and 4,096 at strike 120. Every
controlled estimate also used 256 independent paths to fit its coefficient.

| Quantity and tightest target | Strike | Geometric control median [95% interval] | Fastest eligible competing method and median [95% interval] |
| --- | ---: | ---: | --- |
| Price, 0.025 | 100 | 2.386 [2.143, 2.805] ms | MLMC, 63.121 [61.475, 64.626] ms |
| Price, 0.025 | 120 | 2.485 [2.207, 2.823] ms | MLMC, 41.356 [39.858, 42.998] ms |
| Delta, 0.0025 | 100 | 15.320 [14.292, 15.880] ms | MLMC, 115.673 [109.118, 120.706] ms |
| Delta, 0.0025 | 120 | 28.095 [27.468, 29.516] ms | Scrambled Sobol, 119.662 [115.538, 123.149] ms |

Each comparison selects from a finite set of budgets. The results apply to the
tested contracts, absolute error targets, and timing environment.

## Contracts and study design

| Input or convention | Specification |
| --- | --- |
| Contract | European fixed-strike call on the arithmetic time average, settled at maturity |
| Initial spot and strikes | 100 spot units. Strike 100 is at the money (ATM) and strike 120 is out of the money (OTM) at inception. |
| Maturity, rate, dividend yield | One year, 5% rate and 2% dividend yield, both continuously compounded |
| Volatility | 20% annualized |
| Scoring grid | 256 equally spaced intervals, both endpoints included |
| Reference sensitivity | 1,024 intervals, with paired refinement checks through 2,048 |
| Timed evaluations | 16 configurations × 32 independent estimates × two strikes × two quantities = 2,048 estimates |
| Accuracy targets | Price RMSE 0.10, 0.05, 0.025. Spot delta RMSE 0.010, 0.005, 0.0025. |

All paths and reference values use synthetic inputs. The experiment holds the
model parameters fixed when comparing methods or changing the strike.

## Model and estimators

### Risk-neutral dynamics and pathwise delta

Under the pricing measure, with Brownian motion $W^{\mathbb Q}$ and
$h=T/m$, the exact transition and trapezoidal average are

```math
\begin{aligned}
dS_t &= (r-q)S_t\,dt+\sigma S_t\,dW_t^{\mathbb Q},\\
S_{j+1}
 &= S_j\exp\!\left[(r-q-\tfrac12\sigma^2)h+\sigma\sqrt h\,Z_{j+1}\right],
 \qquad Z_j\overset{\mathrm{iid}}{\sim}\mathcal N(0,1),\\
A_m &= \frac{S_0/2+\sum_{j=1}^{m-1} S_j+S_m/2}{m}.
\end{aligned}
```

Holding shocks, strike, and the other parameters fixed gives
$\partial S_j/\partial S_0=S_j/S_0$. Each path therefore contributes a
discounted payoff $X_m$ and a pathwise derivative $D_m$.

```math
X_m=e^{-rT}(A_m-K)^+,\qquad
D_m=e^{-rT}\frac{A_m}{S_0}\mathbf 1_{\{A_m>K\}}.
```

Their expectations give the fixed-grid price and spot delta. Exact transitions
eliminate stepwise GBM integration error at grid nodes. The trapezoidal rule
still approximates the continuous time average.

### Geometric control variate

Let $w_j$ be the same trapezoidal weights and
$G_m=\exp(\sum_{j=0}^{m}w_j\log S_j)$. The lognormal distribution of $G_m$
gives an exact expectation for both its discounted call payoff and its
pathwise delta. For arithmetic observation $X$ and the corresponding
geometric observation $Y$, the controlled Monte Carlo estimate is

```math
\widehat{\theta}_{\mathrm{CV}}=
\overline X-\widehat\beta\,(\overline Y-\mathbb E[Y]),\qquad
\beta^\star=\frac{\operatorname{Cov}(X,Y)}{\operatorname{Var}(Y)}.
```

An independent pilot estimates $\widehat\beta$ on matched arithmetic and
geometric observations. Conditional on the fitted coefficient, the correction
has mean zero. When arithmetic and geometric averages fall on opposite sides
of the strike, their delta observations can differ sharply. That exercise
mismatch helps explain the weaker variance reduction for delta.

### Scrambled Sobol and multilevel Monte Carlo

Plain Monte Carlo averages observations from independent normal shocks.
Scrambled Sobol uses one independently scrambled power-of-two net per estimate
and maps its points to chronological GBM shocks through the inverse normal CDF.

Multilevel Monte Carlo (MLMC) uses grids of 8, 16, 32, 64, 128, and 256
intervals. With $Y_\ell$ denoting a price or delta observation at level
$\ell$, its estimator is

```math
\widehat\theta_{\mathrm{MLMC}}
=\overline{Y}_0+\sum_{\ell=1}^{L}\overline{(Y_\ell-Y_{\ell-1})}.
```

Each difference uses nested observations of the same fine path. Independent
level means contribute $V_\ell/N_\ell$ to estimator variance. Pilot estimates
of $V_\ell$ drive allocation proportional to $\sqrt{V_\ell/C_\ell}$, where
$C_\ell$ counts simulated fine-grid transitions per observation. The
[notebook](notebooks/asian_option_benchmarks.ipynb) derives the geometric
expectations, allocation rule, and common-shock bump check.

## Reference values and statistical comparison

The scoring references use controlled Monte Carlo with independently
fitted coefficients and streams separate from the timed estimates.
The 95% sampling half-widths below use 1.96 standard errors.

| Quantity | Strike | 256-interval reference | Sampling half-width | 1,024-interval sensitivity reference |
| --- | ---: | ---: | ---: | ---: |
| Price | 100 | 5.179607625 | 0.001100306 | 5.179616730 |
| Price | 120 | 0.432620592 | 0.000602863 | 0.432625508 |
| Spot delta | 100 | 0.550323123 | 0.000149767 | 0.550297792 |
| Spot delta | 120 | 0.081830203 | 0.000163433 | 0.081857826 |

For a configuration with $R=32$ independent estimates and numerical
reference $\theta_{\mathrm{ref}}$, the score is

```math
\widehat{\mathrm{RMSE}}=
\sqrt{\frac{1}{R}\sum_{i=1}^{R}
        (\widehat\theta_i-\theta_{\mathrm{ref}})^2}.
```

The eligibility screen adds the reference sampling half-width to the 95th
percentile of RMSE across 10,000 bootstrap resamples of whole estimates. This
keeps the dependence within each Sobol net intact. The bootstrap is pointwise
and conditional on the reference. Among eligible configurations, the study
selects the lowest observed median one-shot wall time.

Timing includes coefficient fitting, scrambling, or MLMC allocation as
applicable, followed by simulation and estimation. Warm-ups, reference
construction, cross-checks, bootstrapping, and file writes are outside the
timed estimate.

## Matched price and delta results

The table gives the selected evaluation paths, point RMSE, and median
milliseconds. Each row reports geometric control, with its 256 fitting
paths included in the time.

| Quantity | Absolute RMSE target | Strike 100 paths / RMSE / ms | Strike 120 paths / RMSE / ms |
| --- | ---: | ---: | ---: |
| Price | 0.10 | 16 / 0.048270 / 1.806 | 32 / 0.030219 / 1.979 |
| Price | 0.05 | 32 / 0.030169 / 1.894 | 32 / 0.030219 / 1.979 |
| Price | 0.025 | 128 / 0.019095 / 2.386 | 128 / 0.017465 / 2.485 |
| Spot delta | 0.010 | 128 / 0.006748 / 2.855 | 128 / 0.006155 / 2.354 |
| Spot delta | 0.005 | 512 / 0.003248 / 4.914 | 512 / 0.003325 / 4.175 |
| Spot delta | 0.0025 | 2,048 / 0.001911 / 15.320 | 4,096 / 0.001481 / 28.095 |

![Spot delta RMSE versus median one-shot time for strikes 100 and 120](docs/figures/delta-accuracy-cost.png)

- At strike 120 and the 0.0025 delta target, 2,048 control evaluation paths
  gave point RMSE 0.002071 and a screen of 0.002542. The 4,096-path
  configuration met the screen.
- At the 0.10 price target, the 16- and 32-path control timings overlap at
  strike 120. Linux selected 32 paths and the earlier macOS run selected 16.
  Both configurations cleared the accuracy screen.
- The price target 0.025 is about 0.48% of the ATM reference and 5.78% of the
  OTM reference. Equal absolute tolerance implies different relative accuracy.
- Switching to the 1,024-interval reference preserved every eligibility
  decision. All four paired 1,024-to-2,048 corrections had intervals
  spanning zero. Bias relative to continuous averaging remains unresolved.

## Numerical verification

The test suite checks exact GBM transitions, trapezoidal weights, deterministic
limits, the one-interval arithmetic identity, the closed-form geometric
delta, reproducible Sobol batching, and the MLMC telescope. The notebook
retains the common-shock bump sweep and reference refinements. The release
reorganization reproduced 2,048 seeded estimates, their transition counts,
and 64 configuration-level accuracy scores.

## Implementation and reproduction

The retained plots and timing tables use Linux x86-64, Python 3.12.14,
NumPy 2.3.1 and SciPy 1.17.0. A previous run used Python 3.11.8 on macOS arm64.
Run the study from the repository root on macOS or Linux.

```sh
python3 -m venv scratch/.venv
scratch/.venv/bin/python -m pip install -r requirements.txt
scratch/.venv/bin/python -B -m unittest discover -s tests -v
scratch/.venv/bin/python -B -m asian_options.study
```

The study generates reference and benchmark CSVs under `scratch/runs` in
dependency order, records seed keys and transition counts, and executes the
research notebook in a fresh IPython session. `--render-only` rebuilds its
tables and figures from existing run CSVs. Newly rendered figures are written
to `scratch/figures`. Wall times and timing-overlap flags can vary by run.

| Location | Responsibility |
| --- | --- |
| [`asian_options/`](asian_options/) | GBM transitions, payoff and delta observations, control variates, and simulation estimators |
| [`asian_options/experiments/`](asian_options/experiments/) | Reference construction, seeded benchmark runs, scoring, and CSV reporting |
| [`tests/`](tests/) | Independent identities and reproducibility checks |
| [`notebooks/`](notebooks/) and [`docs/figures/`](docs/figures/) | Executed research narrative and retained plots |

## References

- Broadie and Glasserman (1996), [Estimating Security Price Derivatives Using Simulation](https://doi.org/10.1287/mnsc.42.2.269).
- Giles (2008), [Multilevel Monte Carlo Path Simulation](https://people.maths.ox.ac.uk/gilesm/files/OPRE_2008.pdf).
- [SciPy 1.17 Sobol sampling documentation](https://docs.scipy.org/doc/scipy-1.17.0/reference/generated/scipy.stats.qmc.Sobol.html).

## Author

Kartik Vij
