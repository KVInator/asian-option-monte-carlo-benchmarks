# Asian option simulation methodology

## Model and payoff

Let $S_t$ be the spot at time $t$. The risk-neutral dynamics are

$$
\mathrm dS_t = (r-q)S_t\,\mathrm dt + \sigma S_t\,\mathrm dW_t,
$$

with constant continuously compounded rate $r$, dividend yield $q$ and annualized volatility $\sigma$. For $t_i=iT/m$ and $h=T/m$, the simulator uses

$$
S_{t_{i+1}}
= S_{t_i}\exp\!\left[(r-q-\tfrac12\sigma^2)h
  + \sigma\sqrt{h}\,Z_i\right],
\qquad Z_i\sim\mathcal N(0,1).
$$

The shocks are independent across time steps and paths in plain Monte Carlo. This transition samples the exact GBM distribution at the nodes. The approximation enters when the continuously averaged spot $A=T^{-1}\int_0^T S_t\,\mathrm dt$ is replaced by its trapezoidal approximation

$$
A_m = \frac{\tfrac12S_0+\sum_{i=1}^{m-1}S_{t_i}+\tfrac12S_T}{m},
\qquad
Y_m = e^{-rT}\max(A_m-K,0).
$$

The mean of $Y_m$ is the value $V_m$ for that grid. The target continuous value is $V=e^{-rT}\mathbb E[\max(A-K,0)]$. The signed grid bias is $V_m-V$.

## Sampling and grid experiments

For $N$ independent payoff samples, the estimator $\widehat V_m=N^{-1}\sum_{i=1}^N Y_m^{(i)}$ is unbiased for $V_m$. The sample variance $s_m^2$ uses divisor $N-1$, so the estimated standard error is $s_m/\sqrt{N}$. The reported normal-approximation interval is $\widehat V_m \pm 1.96\,s_m/\sqrt{N}$. At a fixed grid, increasing $N$ reduces the variance of the estimate. Refining $m$ changes the expected payoff whose value is being estimated.

Every pilot uses $S_0=K=100$, $T=1$ year, $r=0.05$, $q=0.02$ and $\sigma=0.20$. The inputs are synthetic.

### Fixed grid

The pilot uses $m=64$ and 16 independent replications for each path count. PCG64 child streams are derived from root seed 104. The across-run SD estimates the dispersion of the price estimator directly. The RMS standard error is the square root of the mean of the 16 squared reported standard errors. This estimates the same dispersion by averaging the within-run variance estimates for the price.

| Paths per replication | Mean price | Across-run SD | RMS standard error | Median compute time (s) |
| ---: | ---: | ---: | ---: | ---: |
| 1,024 | 5.177246 | 0.208212 | 0.237472 | 0.002983 |
| 4,096 | 5.186923 | 0.090789 | 0.118536 | 0.012077 |
| 16,384 | 5.181180 | 0.082603 | 0.058975 | 0.048559 |

The RMS standard error fell by factors of 2.00 and 2.01 when the path count quadrupled. The across-run SD ratios were 2.29 and 1.10. With only 16 price estimates per count, the empirical SD is itself noisy. The within-run estimates use each simulated payoff sample and show the expected $N^{-1/2}$ behavior more clearly in this experiment.

The table reports the recorded MacBook Pro M2 run with Python 3.11.8 and NumPy 2.3.1. Compute time covers shock generation, simulation, payoff evaluation and statistics. Generator creation and CSV writing take place outside the timer.

### Paired grid refinement

Each of 65,536 paths is sampled at 257 nodes on the finest grid. Subsampling every $256/m$ nodes supplies the coarser grid, including inception and expiry. With fine and coarse payoffs evaluated from the same path, a paired observation is $D=Y_{\mathrm{fine}}-Y_{\mathrm{coarse}}$. The estimate of the grid-price difference is the sample mean of $D$, with estimated standard error $s_D/\sqrt{N}$. The covariance term in

$$
\operatorname{Var}(D)
= \operatorname{Var}(Y_{\mathrm{fine}}) + \operatorname{Var}(Y_{\mathrm{coarse}})
  - 2\operatorname{Cov}(Y_{\mathrm{fine}},Y_{\mathrm{coarse}})
$$

explains why sharing a path helps resolve a much smaller difference between the payoffs. The two prices respond to the same large spot movements, making the payoffs strongly related. This pilot uses PCG64 seed 105 and batches of 4,096.

| Coarse → fine intervals | Mean fine − coarse | Paired standard error | Approx. 95% sampling interval |
| --- | ---: | ---: | ---: |
| 8 → 16 | +0.00461420 | 0.00184766 | [+0.00099279, +0.00823561] |
| 16 → 32 | +0.00179026 | 0.00092581 | [−0.00002434, +0.00360485] |
| 32 → 64 | −0.00002289 | 0.00046412 | [−0.00093257, +0.00088679] |
| 64 → 128 | +0.00019198 | 0.00023248 | [−0.00026368, +0.00064764] |
| 128 → 256 | +0.00010951 | 0.00011579 | [−0.00011744, +0.00033646] |

Only the 8-to-16 interval excludes zero at the nominal, pointwise 95% level. The paired SE roughly halves from one row to the next, while the signed means on finer grids are small enough that their direction is unresolved. The table contains differences between adjacent grids and leaves $V_{256}-V$ unresolved. The intervals are pointwise, and the comparisons share paths.

## Validation and reproduction

A constant path at spot 110 with strike 100 and rate 5% has discounted payoff $10e^{-0.05}$. Tests check this exact value and zero sampling dispersion in the Monte Carlo wrapper. A separate European terminal-payoff check exercises the simulated terminal distribution and discounting against Black–Scholes. It gave 9.29812531 against an analytical value of 9.22700551, a difference of +1.3084 estimated standard errors. The paired-grid tests verify the sign and uncertainty on two hand-calculated paths, zero corrections on constant paths, and agreement across batch sizes.

Run the seeded demo with `scratch/.venv/bin/python -B asian_mc.py`. Regenerate the pilot tables using the [release commands](../README.md#reproduce-the-release). The [notebook](../notebooks/plain_mc_baseline.ipynb) reads the generated CSVs for plotting. The original pilot evidence was produced from the [plain Monte Carlo baseline commit](https://github.com/KVInator/asian-option-simulation-benchmarks/commit/0dd9486c108c0c9c605f82bd1da7741268ed088a). Wall times in the first table come from the recorded Mac run.

## Geometric Asian control variate

Let $X$ denote the discounted arithmetic payoff on the $m$-interval grid. Define the discounted geometric payoff $Y=e^{-rT}\max(G-K,0)$ on the same nodes. With endpoint weights $w_0=w_m=1/(2m)$ and interior weights $w_i=1/m$, let $L=\log G=\sum_{i=0}^m w_i\log S_{t_i}$. The weights sum to one, and by symmetry $\sum_i w_i t_i=T/2$. Writing each log spot as its deterministic drift plus the sum of its independent shocks gives

$$
L = \mu+\sigma\sqrt{T/m}\sum_{j=1}^m \frac{m-j+1/2}{m}Z_j,
\qquad
\mu=\log S_0+(r-q-\sigma^2/2)T/2.
$$

The coefficient on shock $j$ is the sum of the weights on all nodes from $j$ onward. Squaring and summing the independent shock coefficients and using $\sum_{j=1}^m(j-1/2)^2=m(4m^2-1)/12$ gives

$$
v=\operatorname{Var}(L)=\sigma^2 T\left(\frac13-\frac{1}{12m^2}\right).
$$

For $K>0$ and $v>0$, the exercise probability is $\Phi(d_2)$ with $d_2=(\mu-\log K)/\sqrt v$. Completing the square in the normal density gives $\mathbb E[e^L\mathbf 1_{L>\log K}]=e^{\mu+v/2}\Phi(d_2+\sqrt v)$, so the exact control expectation is

$$
\mathbb E[Y]=e^{-rT}\left[e^{\mu+v/2}\Phi(d_2+\sqrt v)-K\Phi(d_2)\right].
$$

At $v=0$ the expectation is $e^{-rT}\max(e^\mu-K,0)$. The [geometric valuation](../geometric_asian.py) evaluates both the closed form and the pathwise control with these weights.

Each controlled evaluation observation is $X-\widehat\beta(Y-\mathbb E[Y])$. Conditional on the independently fitted coefficient, its expectation is $\mathbb E[X]$. For a fixed coefficient the variance is $\operatorname{Var}(X)-2\beta\operatorname{Cov}(X,Y)+\beta^2\operatorname{Var}(Y)$. The pilot estimates the minimizing coefficient with the sample covariance divided by the sample variance of $Y$. A zero pilot control variance sets $\widehat\beta=0$. The [experiment](../geometric_control_pilot.py) freezes the fit for evaluation and prices both estimators on the same paths.

### Matched evaluation on the 64-interval grid

The base case uses 8,192 pilot paths and 65,536 independent evaluation paths, with 4,096 paths per batch in both phases. The PCG64 streams use the two children of NumPy `SeedSequence(106)`, with spawn keys `(0,)` for the fit and `(1,)` for evaluation. The fitted coefficient was **1.03505584**. The sampled geometric payoff mean was **1.3505 SE below** its exact expectation of **4.985604174896**.

| Evaluation payoff | Mean | Standard error | Approx. 95% sampling interval |
| --- | ---: | ---: | ---: |
| Plain arithmetic | 5.13972064 | 0.02940488 | [5.08208708, 5.19735420] |
| Controlled arithmetic | 5.17942731 | 0.00079890 | [5.17786146, 5.18099316] |
| Geometric | 4.94724231 | 0.02840540 | [4.89156773, 5.00291689] |

The plain-to-controlled sample variance ratio was **1,354.73** on the shared evaluation paths. Both arithmetic intervals quantify sampling uncertainty for the same 64-interval price.

| Timed work | Seconds |
| --- | ---: |
| Common evaluation: shocks, paths, arithmetic payoffs and plain statistics | 0.196891 |
| Added control evaluation: geometric payoffs, adjustment and controlled statistics | 0.017833 |
| Pilot simulation and both payoff vectors | 0.030926 |
| Coefficient fit on the pilot payoffs | 0.001651 |
| Analytic control valuation | 0.000006 |
| One-shot controlled total | 0.247308 |

These are wall-clock measurements from one Apple M2 MacBook Pro run with Python 3.11.8 and NumPy 2.3.1. The one-shot total sums the unrounded timed components, including pilot paths and fitting, and was 1.2561 times the common evaluation cost on this run. Timers cover the listed work. Random stream setup, geometric diagnostic statistics and file output run outside the timers. Reproduce with `scratch/.venv/bin/python -B geometric_control_pilot.py` from the repository root. The summary is written to `scratch/runs/p10-06-geometric-control.csv`.

## Base-case price reference

The main 1,024-interval controlled estimate is **5.179616730**. Its approximate 95% fixed-grid sampling interval is **[5.178516351, 5.180717109]**. For the provisional price RMSE target of 0.025, the sampling half-width and residual-grid diagnostic each have a budget of 0.00125 price units (5% of the target).

| Run | Intervals | Fit / evaluation paths | PCG64 fit / evaluation child keys | Fit / evaluation seconds |
| --- | --- | ---: | --- | ---: |
| Main | 256, 512, 1,024 | 8,192 / 131,072 | (0,) / (1,) | 0.206 / 2.976 |
| Independent | 1,024, 2,048 | 8,192 / 65,536 | (2,) / (3,) | 0.366 / 2.795 |

Both runs use the base case ($S_0=K=100$, $T=1$, $r=0.05$, $q=0.02$, $\sigma=0.20$). Each child of NumPy `SeedSequence(107)` supplies one phase. Batches of 2,048 paths are sampled on the finest grid for that run. Selecting every $m_{\max}/m$ spot column gives the $m$-interval grid on the same paths, including both endpoints. The pilot retains only the two payoff vectors per grid and fits a separate coefficient for each. During evaluation each grid uses its frozen coefficient and exact geometric payoff expectation. Running counts, means and centered sums of squares summarize the batch payoffs and their pathwise differences. The timers include simulation, payoff evaluation and the corresponding fit or statistics. CSV writes are outside both timers.

| Run | Grid | Controlled price | SE | Approx. 95% sampling interval |
| --- | ---: | ---: | ---: | --- |
| Main | 256 | 5.179607625 | 0.000561380 | [5.178507319, 5.180707931] |
| Main | 512 | 5.179610324 | 0.000561414 | [5.178509952, 5.180710695] |
| Main | 1,024 | 5.179616730 | 0.000561418 | [5.178516351, 5.180717109] |
| Independent | 1,024 | 5.179250954 | 0.000792162 | [5.177698316, 5.180803591] |
| Independent | 2,048 | 5.179251004 | 0.000792164 | [5.177698364, 5.180803645] |

The candidate's **0.001100379** sampling half-width meets its budget. The independent 1,024-interval check is lower by 0.000365776. Independence gives a combined SE of $\sqrt{SE_{\rm main}^2+SE_{\rm check}^2}=0.000970933$. The difference of **+0.3767 combined SE** is consistent with sampling variation.

| Run | Intervals | Mean fine − coarse | Paired SE | Approx. 95% sampling interval |
| --- | --- | ---: | ---: | --- |
| Main | 256 → 512 | +0.000002698 | 0.000005689 | [−0.000008452, +0.000013848] |
| Main | 512 → 1,024 | +0.000006406 | 0.000002819 | [+0.000000881, +0.000011932] |
| Independent | 1,024 → 2,048 | +0.000000050 | 0.000001928 | [−0.000003728, +0.000003828] |

Each correction subtracts the two controlled payoffs on the same path before estimating its SE. Only the 512 → 1,024 correction resolves a sign at the pointwise 95% level. If the leading grid error is first order, $V_m=V+c/m+o(1/m)$, then $V-V_m\approx 2(V_{2m}-V_m)$. Applying that factor to the last pair gives $2(|\bar D|+1.96\,SE_D)=\mathbf{0.000007657}$, within the 0.00125 grid budget. The observed refinements do not establish the order of convergence or bound the continuous-price bias. Together with the independent check, the two diagnostics support using the main estimate as the reference for the provisional 0.025 target. Differences near the reference sampling half-width remain poorly resolved.

### Payoff validation and reproduction

For one interval and $S_0=K$, the discounted trapezoidal payoff is $e^{-rT}((K+S_T)/2-K)^+=\tfrac12 e^{-rT}(S_T-K)^+$. The base-case Black–Scholes European price therefore gives an exact one-interval Asian price of **4.61350275407702**. Tests exercise this identity below, at and above the strike, and compare streamed prices and paired SEs to full-sample statistics on a small nested grid with a partial final batch.

Before changing the arithmetic payoff, five 2,048-path batches at 1,024 intervals (PCG64 seed 0) gave median times of 60.0 ms for the scalar arithmetic payoff, 29.4 ms for simulation, and 0.43 ms for a vectorized payoff on the same paths. Payoffs agreed within $10^{-12}$ price units. Single-path and batch pricing now share the vectorized trapezoidal calculation. The scalar fixtures pass and the seed-42 plain MC demo reproduces its recorded price, SD, SE and interval to eight decimal places.

Run `scratch/.venv/bin/python -B reference_experiment.py` from the repository root. The recorded run used an Apple M2, Python 3.11.8 and NumPy 2.3.1. Full-precision estimates, coefficients, analytic expectations, child keys, counts and timings are in `scratch/runs/p10-07-reference.csv`. The budget and agreement checks are in `scratch/runs/p10-07-diagnostics.csv`. The [reference notebook](../notebooks/price_reference.ipynb) plots both independent prices and the paired corrections from these files.

## Scrambled Sobol on the 64-interval grid

The pilot uses the base case with 64 intervals. For each method and path count (1,024, 4,096 and 16,384), it makes 16 independent price estimates. Plain MC draws standard normals directly. Scrambled Sobol uses SciPy's linear matrix scramble and digital shift with `d=64`, `bits=30` and `random_base2(k)` for $2^k$ points. A digital coordinate $u=j/2^{30}$ becomes $u+2^{-31}$ before applying the inverse normal CDF. This maps the extreme cells to finite normal quantiles. Each coordinate supplies one successive GBM increment. Both methods use the same path simulator, vectorized arithmetic payoff and payoff mean. [SciPy Sobol](https://docs.scipy.org/doc/scipy-1.17.0/reference/generated/scipy.stats.qmc.Sobol.html) · [SciPy inverse normal CDF](https://docs.scipy.org/doc/scipy-1.17.0/reference/generated/scipy.special.ndtri.html)

`SeedSequence(108)` assigns one PCG64 child to each run in method order (plain MC then scrambled Sobol), ascending path count, and replication ID 1 through 16. The one-element spawn keys span 0–15, 16–31 and 32–47 for plain MC, then 48–63, 64–79 and 80–95 for Sobol. The CSV stores root entropy as an integer and the spawn key as a JSON array. To replay a row, pass its root entropy and decoded key tuple to a fresh `SeedSequence(root_seed, spawn_key=spawn_key)` before building the PCG64 generator. The replay function takes these fields plus the row's method, path count and grid size. All 96 keys were distinct, and replay reproduced all 96 recorded prices exactly. [Pilot source](../scrambled_sobol_pilot.py)

The unit of replication is one complete run, including all points in a Sobol scramble. For the 16 prices, the sample SD $s$ uses divisor 15 and estimates the dispersion of a single run. The grand-mean SE is $s/4$. The approximate 95% interval for the grand mean is $\bar V \pm t_{0.975,15}\,s/4$.

| Method | Paths | Mean price | Run SD | Grand-mean SE | Approx. 95% t interval | Median seconds |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| Plain MC | 1,024 | 5.164841 | 0.275517 | 0.068879 | [5.018028, 5.311653] | 0.000797 |
| Plain MC | 4,096 | 5.152289 | 0.092007 | 0.023002 | [5.103261, 5.201316] | 0.003312 |
| Plain MC | 16,384 | 5.169032 | 0.041990 | 0.010497 | [5.146657, 5.191406] | 0.014206 |
| Scrambled Sobol | 1,024 | 5.173491 | 0.029906 | 0.007476 | [5.157555, 5.189427] | 0.002634 |
| Scrambled Sobol | 4,096 | 5.171899 | 0.017770 | 0.004443 | [5.162430, 5.181368] | 0.006835 |
| Scrambled Sobol | 16,384 | 5.180836 | 0.009204 | 0.002301 | [5.175932, 5.185741] | 0.024203 |

Plain MC's observed run SD was 9.21, 5.18 and 4.56 times the Sobol SD as the path count increased. Sobol's median compute time was 3.30, 2.06 and 1.70 times the plain MC time. These are fixed-grid pilot measurements from 16 runs per row. P10-11 will compare pricing accuracy against the numerical reference.

Timing starts before generator reconstruction and covers sampler setup, point or shock generation, inverse CDF for Sobol, path simulation, payoff evaluation and averaging. The seed schedule, CSV output and across-run summaries are outside the timer. The recorded run used macOS on arm64 with Python 3.11.8, NumPy 2.3.1 and SciPy 1.17.0. Run from the repository root with the existing virtual environment.

```sh
PIP_CACHE_DIR=scratch/cache/pip scratch/.venv/bin/python -m pip install -r requirements.txt
scratch/.venv/bin/python -B scrambled_sobol_pilot.py
scratch/.venv/bin/python -B -m unittest discover -s tests -v
```

The pilot writes `scratch/runs/p10-08-scrambled-sobol.csv`. All 36 tests passed, including exact scramble replay, distinct scrambles for distinct keys, finite midpoint normals at both digital extremes, and a hand-calculated replication summary.

## Coupled grid corrections

The base-case pilot measures $Y_8$ at level zero and $D_m=Y_m-Y_{m/2}$ at the five correction levels with $m=16,32,64,128,256$. Each level uses its own PCG64 child from `SeedSequence(109)`, with keys `(0,)` through `(5,)` in level order. It draws 32,768 paths in batches of 4,096 on that level's fine grid. Each coupled coarse path takes every second fine spot, including inception and expiry.

Two fine log increments have the same drift and diffusion sum as a coarse increment driven by $(Z_{2j}+Z_{2j+1})/\sqrt{2}$. The test checks that identity on supplied shocks. On the hand-calculated pair of paths $[100,110,140]$ and $[100,130,140]$, the corrections are $-5e^{-0.05}$ and $+5e^{-0.05}$. Their sample variance is $50e^{-0.10}$.

| Grid | Mean | Sample variance | Sampling SE | Approx. 95% sampling interval | Compute s | s/sample | Simulated transitions |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| 8 | 5.07603210 | 55.556 | 0.04117550 | [4.99532811, 5.15673609] | 0.003681 | 1.123e-7 | 262,144 |
| 8 → 16 | +0.00531162 | 0.23093 | 0.00265471 | [+0.00010839, +0.01051486] | 0.006638 | 2.026e-7 | 524,288 |
| 16 → 32 | +0.00009390 | 0.056671 | 0.00131509 | [−0.00248368, +0.00267148] | 0.013046 | 3.981e-7 | 1,048,576 |
| 32 → 64 | −0.00005630 | 0.014316 | 0.00066097 | [−0.00135181, +0.00123921] | 0.027910 | 8.518e-7 | 2,097,152 |
| 64 → 128 | +0.00062850 | 0.0035659 | 0.00032988 | [−0.00001807, +0.00127506] | 0.057233 | 1.747e-6 | 4,194,304 |
| 128 → 256 | −0.00004829 | 0.00086585 | 0.00016255 | [−0.00036689, +0.00027031] | 0.117600 | 3.589e-6 | 8,388,608 |

Across correction levels, the sample variance fell by factors of 4.07, 3.96, 4.01 and 4.12 per grid doubling, consistent with $m^{-2}$ over these grids. Only 8 → 16 excludes zero in its pointwise approximate 95% interval, and its lower endpoint is close to zero. The other correction means remain unresolved at this precision.

The separate diagnostic uses 16,384 matched rows with a 64-interval fine stream (key `(6,)`) and a separate 32-interval coarse stream (key `(7,)`). Both corrections use the same fine payoff vector. For the paired comparison, the fine payoff cancels in each row, leaving the independent coarse payoff minus the nested coarse payoff.

| 32 → 64 diagnostic | Mean | Sample variance | Sampling SE | Approx. 95% sampling interval |
| --- | ---: | ---: | ---: | --- |
| Coupled | +0.00133454 | 0.01414154 | 0.00092905 | [−0.00048640, +0.00315547] |
| Uncoupled | −0.08276766 | 116.12927 | 0.08419007 | [−0.24778020, +0.08224488] |
| Coupled minus uncoupled | +0.08410220 | 116.12600 | 0.08418888 | [−0.08090802, +0.24911241] |

The uncoupled variance was 8,211.93 times the coupled variance. The difference in the two means was about one paired SE. Both estimates target the same fixed-grid price difference.

The level timer covers the batched draws, GBM simulation, payoff evaluation, subtraction on correction levels and storing the sample vector. Generator setup, sample statistics and CSV writes are outside the timer. Seconds per sample is level compute time divided by 32,768. Simulated transitions count only work performed by GBM, so a sampled fine path contributes $m$ transitions even when its nodes also supply a coarse path. The levels took 0.226109 seconds total for 16,515,072 transitions on macOS arm64 with Python 3.11.8 and NumPy 2.3.1.

Run from the repository root in the existing virtual environment.

```sh
scratch/.venv/bin/python -B coupled_grid_pilot.py
scratch/.venv/bin/python -B -m unittest discover -s tests -v
```

The command writes `scratch/runs/p10-09-levels.csv` and `scratch/runs/p10-09-diagnostic.csv`. All 39 tests passed, and replay with aggregated coarse shocks reproduced the CSV statistics.

## Fixed-grid multilevel Monte Carlo

The experiment estimates the base-case price on 256 intervals. Level zero samples $Y_8$. Each of the five higher levels samples $Y_m-Y_{m/2}$ by subsampling nodes on the same fine path. Taking expectations and adding the terms gives $\mathbb E[Y_{256}]$. The production price sums independent level means, so its sampling variance is the sum of the level-mean variances.

The allocation pilot uses 2,048 observations per level. For pilot sample variance $v_\ell$ and cost proxy $C_\ell$ equal to the fine interval count, the frozen production allocation is

$$
S=\sum_j\sqrt{v_j C_j},
\qquad
N_\ell=\max\!\left(256,\left\lceil S\sqrt{v_\ell/C_\ell}/\epsilon^2\right\rceil\right),
\qquad \epsilon=0.020.
$$

The predicted SE uses $\sqrt{\sum_\ell v_\ell/N_\ell}$. The realized SE replaces the pilot variances with the production sample variances $s_\ell^2$. Pilot, production and the independent direct check use PCG64 stream groups from `SeedSequence(110)` with keys `(0,)`, `(1,)` and `(2,)`, respectively. Pilot and production spawn per-level keys `(0, l)` and `(1, l)` for levels 0 through 5. The direct check uses `(2,)` for all 131,072 paths at 256 intervals. All draws are batched at a maximum of 4,096 paths.

| Level grid | Pilot $v_\ell$ | $C_\ell$ | $N_\ell$ | Production mean | Production $s_\ell^2$ | $s_\ell^2/N_\ell$ | Production transitions | Sample s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 61.3499 | 8 | 190,362 | 5.19134494 | 57.6974 | 3.031e-4 | 1,522,896 | 0.019342 |
| 8 → 16 | 0.222641 | 16 | 8,109 | −0.00088535 | 0.233013 | 2.874e-5 | 129,744 | 0.001682 |
| 16 → 32 | 0.0580224 | 32 | 2,928 | +0.00326543 | 0.0541934 | 1.851e-5 | 93,696 | 0.001699 |
| 32 → 64 | 0.0140667 | 64 | 1,020 | +0.00015644 | 0.015386 | 1.508e-5 | 65,280 | 0.001054 |
| 64 → 128 | 0.00371098 | 128 | 371 | −0.00471814 | 0.00393512 | 1.061e-5 | 47,488 | 0.000680 |
| 128 → 256 | 0.000806791 | 256 | 256 | +0.00086337 | 0.000537407 | 2.099e-6 | 65,536 | 0.000865 |

The MLMC price was **5.19002671**, with an approximate 95% fixed-grid sampling interval of **[5.15191355, 5.22813986]**. The predicted SE was **0.01991225** and the realized SE was **0.01944549**, meeting the 0.020 sampling target on this run. The level-zero payoff contributed about 80% of the estimated production variance. Another pilot draw can yield different allocations and realized sampling uncertainty.

The direct price was **5.16111288** with SE **0.02084391**. Using the sum of the independent estimator variances, the combined SE was **0.02850606**. The signed MLMC-minus-direct difference was **+0.02891383**, or **+1.0143 combined SEs**, within the three-SE diagnostic threshold.

| Refinement evidence | Mean fine − coarse | SE | Approx. 95% sampling interval |
| --- | ---: | ---: | --- |
| P10-10 production, 128 → 256 | +0.00086337 | 0.00144888 | [−0.00197643, +0.00370317] |
| P10-07 controlled, 256 → 512 | +0.000002698 | 0.000005689 | [−0.000008452, +0.000013848] |

The last production level used the 256-observation floor. Its interval spans zero. P10-07 measures the next doubling with a much tighter interval that also spans zero. These are adjacent-grid comparisons. Residual bias to the continuous price remains a separate uncertainty from the 0.020 sampling SE budget.

| Phase | Simulated transitions | Wall seconds |
| --- | ---: | ---: |
| Pilot and allocation | 1,032,192 | 0.015058 |
| Production | 1,924,640 | 0.025908 |
| Direct cross-check | 33,554,432 | 0.458018 |

Per-level seconds use the same sampling timer as P10-09. Phase wall times include the samplers' setup and statistics, with the count calculation in the pilot. CSV writes and the final summary follow the timers. Timings are from one run on macOS arm64 with Python 3.11.8 and NumPy 2.3.1.

Run from the repository root in the existing virtual environment.

```sh
scratch/.venv/bin/python -B mlmc_experiment.py
scratch/.venv/bin/python -B -m unittest discover -s tests -v
```

Results and stream keys are in `scratch/runs/p10-10-levels.csv` and `scratch/runs/p10-10-summary.csv`. All 42 tests passed. Checks covered pathwise telescoping, the count and SE formulas, and the zero-variance floor. A replay using the recorded keys and summed coarse shocks reproduced the saved statistics and verified the transition counts.

## Matched ATM price accuracy and cost

All four methods target the base-case 256-interval price. The frozen configurations are plain MC with 8,192, 32,768, 131,072 and 262,144 paths, and geometric control with 16, 32, 128 and 512 evaluation paths. Each controlled quote fits its coefficient on 256 independent paths and evaluates the exact 256-interval geometric expectation. Scrambled Sobol uses 256, 1,024, 4,096 and 16,384 points. MLMC uses sampling SE targets 0.080, 0.040, 0.020 and 0.010 with levels from 8 to 256, 2,048 independent pilot paths per level and the 256-sample floor.

The experiment draws 32 independent quotes at each configuration and interleaves all 512 in a seeded random order. Starting at `SeedSequence(111)`, the PCG64 groups are `(0,)` for scored quotes, `(1,)` for one untimed warm-up per configuration, `(2,)` for order, `(3,)` for bootstrap and `(4,)` for the direct audit. For zero-based configuration and replication indices $i$ and $j$, the quote key is `(0, i, j)`. The control fit and evaluation, or MLMC allocation and production, use child keys 0 and 1 under that quote. Each MLMC child has six independent level streams. The evidence records quote, warm-up, order, bootstrap and audit keys.

One-shot wall time starts before method-specific setup and ends when a price is available. It includes the control fit, scramble setup and inverse normal transform, and MLMC sampling and allocation. The shared pricer, P10-07 reference construction, independent direct audit, warm-ups, bootstrap and file writes are outside quote time. Transition counts sum the actual fine-grid GBM steps, including fit and allocation paths. Sample work uses batches of at most 4,096 rows. A Sobol quote uses consecutive blocks from a single sampler, which reproduce the complete power-of-two net before the midpoint transform. A seeded check matches the unbatched shocks exactly. [SciPy's power-of-two Sobol draw](https://docs.scipy.org/doc/scipy-1.17.0/reference/generated/scipy.stats.qmc.Sobol.random_base2.html)

### Accuracy and selection

The benchmark reads the main P10-07 256-interval price of **5.179607625056292** and its interval **[5.178507319, 5.180707931]** from the generated reference CSV. For quote prices $Q_j$ and reference center $R$, the point RMSE is $\sqrt{\sum_j (Q_j-R)^2/32}$. The score uses 10,000 bootstrap resamples of 32 complete quotes with replacement. The eligibility screen adds the reference interval's sampling half-width **0.001100306** to the one-sided 95th percentile of bootstrapped RMSE.

The reference term is motivated by the triangle inequality. Moving the center by $\delta$ changes the RMS distance by at most $|\delta|$. This gives a practical screen using finite-sample bootstrap and reference estimates with approximate uncertainty. The reference error is shared across configurations. A configuration qualifies when its screen is at or below the target. A failing screen is flagged as unresolved when the point RMSE or the fifth bootstrap percentile less the reference half-width reaches the target.

The selected configuration has the lowest observed median among the eligible candidates. Timing spread is the interquartile range of quote times. Eligible configurations with overlapping 95% bootstrap intervals for the median are flagged as close to the selected one. Sensitivity scoring reuses the same bootstrap draws with the main P10-07 1,024-interval price **5.179616729709208** and its own half-width.

### Measured results

| Method | Quote budget | RMSE | Screen | RMSE using 1,024 | Median ms [IQR] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Plain MC | 8,192 | 0.073930 | 0.089505 | 0.073929 | 29.110 [28.907, 29.378] |
| Plain MC | 32,768 | 0.036490 | 0.043838 | 0.036488 | 116.801 [115.941, 118.013] |
| Plain MC | 131,072 | 0.021144 | 0.025272 | 0.021142 | 470.095 [467.324, 494.604] |
| Plain MC | 262,144 | 0.015093 | 0.018132 | 0.015093 | 937.001 [931.556, 977.224] |
| Geometric control | 16 | 0.048270 | 0.057758 | 0.048272 | 1.512 [1.407, 1.658] |
| Geometric control | 32 | 0.030169 | 0.037691 | 0.030173 | 1.578 [1.484, 1.664] |
| Geometric control | 128 | 0.019095 | 0.024058 | 0.019095 | 1.940 [1.793, 2.003] |
| Geometric control | 512 | 0.008056 | 0.010813 | 0.008055 | 3.589 [3.504, 3.719] |
| Scrambled Sobol | 256 | 0.247410 | 0.301764 | 0.247410 | 6.543 [6.351, 6.663] |
| Scrambled Sobol | 1,024 | 0.071718 | 0.085914 | 0.071719 | 10.937 [10.686, 11.069] |
| Scrambled Sobol | 4,096 | 0.026263 | 0.032002 | 0.026265 | 28.259 [28.000, 28.749] |
| Scrambled Sobol | 16,384 | 0.010846 | 0.013929 | 0.010846 | 97.321 [96.706, 98.588] |
| MLMC | SE 0.080 | 0.094189 | 0.117591 | 0.094189 | 18.966 [18.513, 19.131] |
| MLMC | SE 0.040 | 0.043981 | 0.054736 | 0.043981 | 23.293 [22.949, 23.630] |
| MLMC | SE 0.020 | 0.020564 | 0.024912 | 0.020564 | 43.004 [41.831, 43.641] |
| MLMC | SE 0.010 | 0.008800 | 0.011455 | 0.008799 | 123.937 [116.669, 131.661] |

Geometric control with 16, 32 and 128 evaluation paths had the smallest eligible median at targets 0.10, 0.05 and 0.025, respectively. At 0.10, the 16- and 32-path median intervals overlap at the precision of this run (1.425–1.573 ms and 1.509–1.638 ms). At 0.05, the 16-path point RMSE is below the target and its screen is above it. The same pattern occurs for plain MC at 131,072 paths against 0.025. The tolerance CSV lists all unresolved configurations. The 1,024-interval reference moved point RMSE by at most **0.00000433** and yielded the same eligible sets and selections. These comparisons leave continuous-averaging bias as a separate issue. [Executed error–cost notebook](../notebooks/price_error_cost.ipynb)

On the separate audit, MLMC at the 0.020 SE target gave 5.18716181 with realized SE 0.02029831. Independent plain MC on 131,072 paths gave 5.19256849 with SE 0.02092411. The difference was −0.00540668, or −0.1855 combined SEs, within the three-SE diagnostic threshold. The sum of timed quotes was 62.846 s on macOS 27.2.1 arm64 with Python 3.11.8, NumPy 2.3.1 and SciPy 1.17.0. The separate audit took 0.518 s.

### Reproduction

Generate the shared reference before running the comparison. The smoke command uses root seed 11101, three quotes on the first configuration of each method and batches of 512. Its files live in `scratch/runs/p10-11-smoke/`. The 12 smoke quotes replayed exactly and the scored matrix proceeded as specified.

```sh
scratch/.venv/bin/python -B reference_experiment.py
scratch/.venv/bin/python -B price_error_cost.py --smoke
scratch/.venv/bin/python -B price_error_cost.py
scratch/.venv/bin/python -B -m unittest discover -s tests -v
```

The full run writes `p10-11-quotes.csv`, `p10-11-summary.csv`, `p10-11-tolerances.csv` and `p10-11-audit.csv` under `scratch/runs/`. All 45 tests passed. The full CSV check reproduced the scores and replayed one price and transition count per configuration. The notebook uses the pinned notebook dependencies and these four-method results.

## Pathwise spot delta

Hold strike, rates, dividend yield, volatility, maturity and all shocks fixed. Every GBM node, including inception, has the form $S_{t_i}=S_0 M_i$ with $M_i$ independent of the spot input. The trapezoidal average is linear in the nodes, so $A_m=S_0\sum_i w_i M_i$ and $\partial A_m/\partial S_0=A_m/S_0$. The pathwise derivative in price units per unit spot is

$$
D_{\rm pw}=e^{-rT}\frac{A_m}{S_0}\mathbf 1_{\{A_m>K\}}.
$$

For positive volatility, conditional on the earlier shocks the final spot is a continuous random variable with positive weight in $A_m$. Thus $\Pr(A_m=K)=0$. The discounted payoff is Lipschitz in spot for each shock row, with bound $e^{-rT}A_m/S_0$ on the absolute difference quotient. This bound has finite expectation under GBM, so dominated convergence permits averaging the pathwise derivatives to obtain the fixed-grid price delta.

The implementation uses strict exercise and returns zero when $A_m=K$. At a deterministic kink, the left derivative is zero and the right derivative is $e^{-rT}A_m/S_0$. The two-sided derivative is undefined and the symmetric bump gives the midpoint of the two slopes.

### Common-shock bump sweep

For an absolute spot bump $h$, scaling the same path average by $(S_0+h)/S_0$ and $(S_0-h)/S_0$ gives the two bumped averages. The existing payoff calculation discounts both call payoffs before taking their difference divided by $2h$. The repricing test separately simulates the bumped GBM spots on the same supplied shocks and compares its deltas and exercise flags with the scaling shortcut.

For the supplied path $[100,97,98]$, the average is 98, below strike 100, and the pathwise delta is zero. A five-unit bump moves the up-side average to 102.9 and the down-side average to 93.1. The central delta is $2.9e^{-0.05}/10\approx0.275857$. [Worked example and sweep notebook](../notebooks/spot_delta.ipynb)

The base case uses 65,536 paths, batches of 4,096 and PCG64 seed 112 on the 256-interval grid. The pathwise estimate is **0.546233424** with sampling SE **0.002060295**. Each bump uses the same paths. Standard errors use the sample standard deviation divided by $\sqrt{65{,}536}$. The paired SE uses the rowwise differences $D_h-D_{\rm pw}$, and the interval is their mean plus or minus 1.96 paired SEs.

| Spot bump | Bump delta | Bump SE | Mean paired gap | Paired SE | Approx. 95% paired interval | Exercise changes |
| ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 5 | 0.543406112 | 0.001858566 | −2.82731e-3 | 6.24713e-4 | [−4.05175e-3, −1.60287e-3] | 21,842 |
| 1 | 0.546337404 | 0.002021569 | +1.03980e-4 | 2.79288e-4 | [−4.43424e-4, +6.51385e-4] | 4,460 |
| 0.1 | 0.546270211 | 0.002056677 | +3.67872e-5 | 8.65940e-5 | [−1.32937e-4, +2.06512e-4] | 417 |
| 0.01 | 0.546230018 | 0.002059895 | −3.40605e-6 | 2.90383e-5 | [−6.03210e-5, +5.35089e-5] | 46 |
| 0.001 | 0.546231578 | 0.002060267 | −1.84621e-6 | 6.14738e-6 | [−1.38951e-5, +1.02026e-5] | 4 |

Exercise changes count paths with different strict exercise status at the two bumped spots. Away from a strike crossing, the payoff is linear or flat over the bump, so the two deltas agree path by path up to roundoff. Pairing cancels this shared variation while the absolute estimates still have SE near 0.002 for the smaller bumps. Only the five-unit interval excludes zero. The other gaps change sign and their intervals span zero. At 0.001, four paths switch exercise, which limits the reliability of a normal approximation for the gap. The sweep provides fixed-grid evidence, with finer-grid delta accuracy left for P10-13.

Run from the repository root with the existing virtual environment.

```sh
scratch/.venv/bin/python -B spot_delta_experiment.py --smoke
scratch/.venv/bin/python -B spot_delta_experiment.py
scratch/.venv/bin/python -B -m unittest discover -s tests -v
```

The full sweep writes `scratch/runs/p10-12-spot-delta.csv`. The 65-path smoke run uses seed 11201 and batches of 16. Explicit bumped repricing reproduced its saved statistics within `5e-11` and matched all exercise counts. All 49 tests passed on macOS arm64 with Python 3.11.8 and NumPy 2.3.1.

## Controlled spot-delta references

For the trapezoidal geometric average $G=e^L$ with $L\sim N(\mu,v)$, holding the shocks fixed gives $\partial G/\partial S_0=G/S_0$. Completing the square multiplies the normal density of $L$ by $e^L$ to yield the density of $N(\mu+v,v)$ times $e^{\mu+v/2}$. Integrating over $L>\log K$ and multiplying by the discounted spot slope gives

$$
\Delta_{\rm geo}=\frac{e^{-rT}}{S_0}\mathbb E[G\mathbf 1_{\{G>K\}}]
=\frac{e^{-rT+\mu+v/2}}{S_0}
   \Phi\!\left(\frac{\mu+v-\log K}{\sqrt v}\right),\qquad v>0.
$$

At $v=0$ the same truncated moment is $G\mathbf 1_{\{G>K\}}$ with deterministic $G$. Equality uses the left derivative, zero. The geometric price and delta share the truncated moment in the implementation, and both averages use the same trapezoidal nodes and weights.

For each strike and grid, the pilot estimates $\widehat\beta=\operatorname{Cov}(D_{\rm arith},D_{\rm geo})/\operatorname{Var}(D_{\rm geo})$. Evaluation averages $D_{\rm arith}-\widehat\beta(D_{\rm geo}-\Delta_{\rm geo})$ with the coefficient frozen. Both strikes reuse the same simulated paths in each phase. The paired corrections subtract the coarse controlled observation from the fine controlled observation on each row, using the corresponding exact control expectation and fitted coefficient on each grid.

The predeclared comparison targets for P10-13B are **0.010, 0.005, and 0.0025** in delta RMSE. The reference sampling half-width budget is **0.00025**. The main 256-interval estimates supply the fixed-grid scoring references and the main 1,024-interval estimates are the fine-grid candidates.

| Run | Nested intervals | Fit paths | Evaluation paths | PCG64 fit / evaluation keys |
| --- | --- | ---: | ---: | --- |
| Main | 256, 512, 1,024 | 16,384 | 1,048,576 | (0,) / (1,) |
| Independent | 1,024, 2,048 | 16,384 | 262,144 | (2,) / (3,) |

The full run uses `SeedSequence(113)` and batches of at most 2,048 paths. Node subsampling includes inception and expiry. The pilot retains delta vectors for coefficient fitting. Evaluation merges per-batch counts, means, and centered sums of squares and releases each path batch. The smoke run used seed 11301, 512 fit paths and 4,097 / 2,049 evaluation paths. Its peak memory was about 302 MiB and the full run kept the requested counts.

The exact geometric delta agreed with the central derivative of the exact geometric price at both strikes and four grid sizes. For one interval, $A=(S_0+S_T)/2$ exercises at $S_T>H=2K-S_0$. When $H>0$, let $d_2=[\log(S_0/H)+(r-q-\sigma^2/2)T]/(\sigma\sqrt T)$ and $d_1=d_2+\sigma\sqrt T$. The analytical delta is

$$
\tfrac12 e^{-rT}\Phi(d_2)+\tfrac12 e^{-qT}\Phi(d_1).
$$

The first term comes from the initial spot's direct contribution to the average. Numerical integration of the one-interval pathwise implementation agreed with the formula at both strikes.

| Run | Strike | Intervals | Delta | SE | Approx. 95% sampling interval | Half-width | Variance ratio | Budget |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |
| Main | 100 | 256 | 0.550323123 | 0.000076412 | [0.550173356, 0.550472889] | 0.000149767 | 45.46 | Met |
| Main | 100 | 512 | 0.550294252 | 0.000076243 | [0.550144816, 0.550443687] | 0.000149436 | 45.66 | Met |
| Main | 100 | 1024 | 0.550297792 | 0.000076264 | [0.550148315, 0.550447268] | 0.000149477 | 45.64 | Met |
| Main | 120 | 256 | 0.081830203 | 0.000083384 | [0.081666770, 0.081993635] | 0.000163433 | 12.68 | Met |
| Main | 120 | 512 | 0.081842522 | 0.000083461 | [0.081678939, 0.082006105] | 0.000163583 | 12.66 | Met |
| Main | 120 | 1024 | 0.081857826 | 0.000083560 | [0.081694049, 0.082021603] | 0.000163777 | 12.63 | Met |
| Independent | 100 | 1024 | 0.550349096 | 0.000153237 | [0.550048752, 0.550649440] | 0.000300344 | 45.18 | Missed |
| Independent | 100 | 2048 | 0.550342090 | 0.000153151 | [0.550041915, 0.550642266] | 0.000300175 | 45.23 | Missed |
| Independent | 120 | 1024 | 0.081876511 | 0.000167417 | [0.081548374, 0.082204648] | 0.000328137 | 12.40 | Missed |
| Independent | 120 | 2048 | 0.081880901 | 0.000167476 | [0.081552648, 0.082209154] | 0.000328253 | 12.39 | Missed |

The variance ratio is the plain evaluation variance divided by the controlled evaluation variance on the same paths. The main run meets the budget at both strikes on all three grids. All four independent estimates miss it, with half-widths near 0.00030 for strike 100 and 0.00033 for strike 120. At 1,024 intervals, the main minus independent discrepancies are **−0.2997** and **−0.0999** combined SEs, respectively. Independence gives the combined SE as the square root of the sum of the squared SEs.

| Run | Strike | Grid change | Mean fine − coarse | Paired SE | Approx. 95% paired interval |
| --- | ---: | --- | ---: | ---: | --- |
| Main | 100 | 256 → 512 | -2.887089e-05 | 3.051352e-05 | [-8.867738e-05, +3.093561e-05] |
| Main | 100 | 512 → 1024 | +3.539962e-06 | 2.122089e-05 | [-3.805298e-05, +4.513290e-05] |
| Main | 120 | 256 → 512 | +1.231937e-05 | 2.035218e-05 | [-2.757090e-05, +5.220963e-05] |
| Main | 120 | 512 → 1024 | +1.530407e-05 | 1.351872e-05 | [-1.119263e-05, +4.180077e-05] |
| Independent | 100 | 1024 → 2048 | -7.005500e-06 | 3.153455e-05 | [-6.881321e-05, +5.480221e-05] |
| Independent | 120 | 1024 → 2048 | +4.390544e-06 | 2.264259e-05 | [-3.998894e-05, +4.877003e-05] |

All six paired intervals span zero. These observations quantify sensitivity to the tested grid changes. The remaining bias relative to continuous averaging is unresolved.

Run from the repository root in the existing virtual environment.

```sh
scratch/.venv/bin/python -B delta_reference_experiment.py --smoke
scratch/.venv/bin/python -B delta_reference_experiment.py
scratch/.venv/bin/python -B -m unittest discover -s tests -v
```

On macOS arm64 with Python 3.11.8 and NumPy 2.3.1, the main fit and evaluation took 0.411 and 25.972 seconds. The independent phases took 0.878 and 12.661 seconds. The full run writes `p10-13a-references.csv`, `p10-13a-refinements.csv`, and `p10-13a-diagnostics.csv` under `scratch/runs/`. Smoke replay reproduced all controlled statistics and paired corrections. All 52 tests passed. [Executed delta notebook](../notebooks/spot_delta.ipynb)

## Matched spot-delta accuracy and cost

Each quote estimates the 256-interval arithmetic pathwise spot delta for strike 100 (ATM) or 120 (OTM). All other GBM inputs match the price base case. The arithmetic-average derivative includes both endpoint nodes and uses the same exercise convention at every grid. Geometric control replaces the price control observation and expectation with their spot deltas. MLMC telescopes the pathwise delta, applying the fine-minus-coarse subtraction to observations from nested nodes of the same simulated fine path.

| Method | Frozen budgets per strike | Work charged to a fresh quote |
| --- | --- | --- |
| Plain MC | 4,096, 16,384, 65,536, 131,072 paths | Draws, simulation and delta average |
| Geometric control | 128, 512, 2,048, 4,096 evaluation paths | Exact 256-grid geometric delta, independent 256-path fit and controlled evaluation |
| Scrambled Sobol | 1,024, 4,096, 16,384, 65,536 points | Independent scramble, midpoint inverse transform, chronological simulation and delta average |
| MLMC | SE targets 0.008, 0.004, 0.002, 0.0015 | Independent 2,048-path allocation pilot per level, allocation and production on the 8-through-256 grids with a 256-path sample floor |

There are 32 scored quotes per configuration, 512 per strike. The PCG64 stream tree uses `SeedSequence(114)`. Strike indices 0 and 1 denote 100 and 120. Within strike `s`, keys `(s, 0)`, `(s, 1)`, `(s, 2)` and `(s, 3)` handle scored quotes, warm-up, execution order and bootstrap. For configuration `i` and zero-based replication `j`, the quote key is `(s, 0, i, j)`. Control fit and evaluation use children 0 and 1 of a quote. MLMC allocation and production use the same child positions with six further children for the levels. CSV keys replay the quote and its independent substreams.

One-shot wall time starts at method setup. It includes the draws, simulation, delta calculations and aggregation. The shared GBM specification, reference construction, one warm-up per configuration per strike, file work and bootstrap are outside the timer. Transitions sum the GBM grid steps on all paths, including fit and allocation. Path batches have at most 4,096 rows. Consecutive Sobol blocks come from one scramble and preserve the full power-of-two net. The separate 65,536-point probe used the smoke root 11401 and key `(2,)`. Process peak RSS rose from 94.1 to 242.4 MiB. Both the matrix and the batching proceeded as predeclared.

### Strike-specific scoring

For each strike, the full P10-13A main run supplies the 256-interval center and sampling half-width. They are 0.550323123 and 0.000149767 at strike 100, and 0.081830203 and 0.000163433 at strike 120. The benchmark checks the reference CSV for the matching market, strikes and full-run settings. The 1,024-interval sensitivity scores use centers 0.550297792 and 0.081857826 with their own half-widths.

The comparison uses the [P10-11 scoring rule](#accuracy-and-selection). RMSE is the root mean square difference of the 32 complete quote estimates from the reference center. The screen adds the reference interval's sampling half-width to the 95th percentile of RMSE over 10,000 quote-level bootstrap resamples. It is a practical allowance for both sources of uncertainty. The screen must be at or below the target for eligibility. The lowest observed eligible median wins, with close timing flagged by overlapping 95% bootstrap intervals for the medians. A failed screen is unresolved when point RMSE or the fifth RMSE bootstrap percentile less the reference half-width reaches the target. Timing IQRs describe dispersion across quotes, while the bootstrap intervals describe uncertainty in the estimated medians. The sensitivity check applies the full rule with the finer reference and reuses the resamples. Both sets of scores exclude continuous-averaging bias.

### Measured results

All six targets have at least one eligible configuration. Geometric control gave the lowest eligible median in every case.

| Strike | RMSE target | Evaluation paths | Point RMSE | Screen | Median ms [95% bootstrap interval] | Transitions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 0.010 | 128 | 0.006748 | 0.008840 | 2.162 [2.098, 2.218] | 98,304 |
| 100 | 0.005 | 512 | 0.003248 | 0.003928 | 3.967 [3.881, 4.042] | 196,608 |
| 100 | 0.0025 | 2,048 | 0.001911 | 0.002438 | 10.954 [10.894, 11.058] | 589,824 |
| 120 | 0.010 | 128 | 0.006155 | 0.007159 | 2.108 [2.075, 2.267] | 98,304 |
| 120 | 0.005 | 512 | 0.003325 | 0.004001 | 3.936 [3.894, 4.077] | 196,608 |
| 120 | 0.0025 | 4,096 | 0.001481 | 0.001942 | 20.735 [20.612, 20.913] | 1,114,112 |

No other eligible median interval overlaps a selected configuration at either reference grid. At 0.0025 the point RMSE of strike-120 control with 2,048 paths is 0.002071 and its screen is 0.002542, leaving its eligibility unresolved. Examples at strike 100 include plain MC with 65,536 paths (RMSE 0.001987, screen 0.002562) and MLMC at SE 0.0015 (RMSE 0.002184, screen 0.002772). The tolerance CSV and [executed delta notebook](../notebooks/spot_delta.ipynb) list the full unresolved sets. The 1,024-grid check moves the point RMSE by at most 0.000010 and preserves all eligibility and timing decisions.

Geometric control keeps its lead from P10-11. The fastest eligible ATM control budgets rise from 16, 32 and 128 evaluation paths for the three price targets to 128, 512 and 2,048 for the three delta targets. A price observation tends continuously to zero at the strike. Its pathwise delta jumps at exercise, so arithmetic and geometric averages on opposite sides of the strike can leave a large residual after adjustment. In P10-13A the measured 256-grid delta control variance reduction was 45.46 at strike 100 and 12.68 at strike 120. The OTM raw delta has less variance, and plain MC has lower RMSE there at every tested path count. The weaker OTM control reduction and quote-level uncertainty still raise the budget needed at the tightest target.

Among the alternatives to geometric control, chronological Sobol has the lowest eligible ATM median at the loosest price and delta targets. At the strictest ATM targets MLMC is the fastest eligible alternative in both comparisons. At the middle ATM target, Sobol is the fastest eligible price alternative and MLMC the fastest eligible delta alternative. At OTM delta 0.005, plain MC with 4,096 paths is the fastest eligible alternative at 14.307 ms. At OTM 0.0025, MLMC has no eligible configuration. The next eligible median after geometric control is Sobol at 16,384 points and 95.277 ms.

### MLMC variance and allocation

The table gives the median production observation variance across each strike's 128 MLMC quotes. The first column of variances is for the level-zero delta. Other columns are for differences on nested spot nodes.

| Strike | 8 | 8→16 | 16→32 | 32→64 | 64→128 | 128→256 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 0.27821 | 0.01567 | 0.007675 | 0.003938 | 0.001751 | 0.0006791 |
| 120 | 0.09202 | 0.007170 | 0.003632 | 0.001473 | 8.88e-8 | 1.62e-8 |

| Allocation SE target | ATM median achieved SE | OTM median achieved SE |
| ---: | ---: | ---: |
| 0.008 | 0.007584 | 0.006899 |
| 0.004 | 0.003902 | 0.003947 |
| 0.002 | 0.002026 | 0.002066 |
| 0.0015 | 0.001518 | 0.001557 |

Delta corrections can jump when only one grid exercises. Rare switches produce highly skewed per-quote variance estimates. For OTM 128→256, the mean of production variance estimates is 0.000404 and the median is about 1.62e-8. The production count sits at the 256-path floor in 100 of 128 quotes on that level. Sparse switches explain how the within-quote achieved SE can look small even when repeated quote errors remain large. At the OTM 0.0015 allocation target, the median achieved SE is 0.001557, the observed RMSE is 0.002746 and the screen is 0.003756. The screen uses repeated quote errors for eligibility.

### Reproduction

From a clean checkout, create the virtual environment and install the pinned dependencies as in [README](../README.md#reproduce-the-release). Generate the full P10-13A reference CSV first. The benchmark used the existing matching reference file. The smoke run used a separate root 11401 and three quotes on the first budget of each method and strike. All 24 quotes replayed exactly.

```sh
scratch/.venv/bin/python -B delta_reference_experiment.py
scratch/.venv/bin/python -B delta_error_cost.py --smoke
time scratch/.venv/bin/python -B delta_error_cost.py
scratch/.venv/bin/python -B -m unittest discover -s tests -v
```

The full run writes quote, summary, tolerance and MLMC level CSVs at `scratch/runs/p10-13b-*.csv`. The quote CSV retains the measured times, transitions and achieved MLMC SEs. The summary includes both reference scores, timing IQRs and median uncertainty. The level CSV records the pilot and production sample counts, variances, means and stream keys. All 55 tests passed. An independent CSV check recomputed scores and selections on both grids and replayed one full-run quote per configuration and strike. The run took 98.78 s elapsed with 94.955 s summed quote time on macOS 27.2.1 arm64, Python 3.11.8, NumPy 2.3.1 and SciPy 1.17.0. The separate OTM price comparison uses the [strike-120 reference](#strike-120-price-reference).

## Strike-120 price reference

P10-14A changes the strike to 120 and keeps the other base-case inputs fixed. P10-14B will score strike-120 price quotes against the main 256-interval estimate and use the main 1,024-interval estimate for sensitivity. P10-14C will reproduce and review the release.

Both runs use the [controlled price calculation](#base-case-price-reference) with a separate coefficient and exact geometric payoff expectation for each grid. Each run simulates the finest grid in 2,048-path batches and selects nested nodes for the other grids. The four PCG64 streams come from `SeedSequence(115)`.

| Run | Nested grids | Fit paths | Evaluation paths | Fit / evaluation child keys |
| --- | --- | ---: | ---: | --- |
| Main | 256, 512, 1,024 | 8,192 | 262,144 | (0,) / (1,) |
| Independent | 256, 1,024, 2,048 | 8,192 | 131,072 | (2,) / (3,) |

| Run | Intervals | Price | SE | Approx. 95% sampling interval | Half-width | Budget |
| --- | ---: | ---: | ---: | --- | ---: | --- |
| Main | 256 | 0.432620592 | 0.000307583 | [0.432017729, 0.433223456] | 0.000602863 | Met |
| Main | 512 | 0.432626453 | 0.000307614 | [0.432023530, 0.433229376] | 0.000602923 | — |
| Main | 1,024 | 0.432625508 | 0.000307621 | [0.432022571, 0.433228446] | 0.000602937 | Met |
| Independent | 256 | 0.432336782 | 0.000436294 | [0.431481646, 0.433191917] | 0.000855135 | — |
| Independent | 1,024 | 0.432329874 | 0.000436314 | [0.431474698, 0.433185050] | 0.000855176 | — |
| Independent | 2,048 | 0.432329702 | 0.000436316 | [0.431474522, 0.433184881] | 0.000855179 | — |

Both main references meet the 0.00125 sampling half-width budget. The independent check uses the main-minus-independent difference divided by the combined SE, $\sqrt{SE_{\rm main}^2+SE_{\rm independent}^2}$. An absolute discrepancy above 1.96 triggers diagnosis.

| Intervals | Main − independent | Combined SE | Discrepancy in combined SEs | Diagnosis required |
| ---: | ---: | ---: | ---: | --- |
| 256 | +0.000283811 | 0.000533816 | +0.5317 | No |
| 1,024 | +0.000295634 | 0.000533855 | +0.5538 | No |

The budget and independent checks support using the main 256-grid price for strike-120 scoring and the main 1,024-grid price for sensitivity.

| Run | Intervals | Fine − coarse | Paired SE | Approx. 95% sampling interval |
| --- | --- | ---: | ---: | --- |
| Main | 256 → 512 | +0.000005860 | 0.000003771 | [−0.000001531, +0.000013252] |
| Main | 512 → 1,024 | −0.000000944 | 0.000001891 | [−0.000004651, +0.000002762] |
| Independent | 256 → 1,024 | −0.000006908 | 0.000005958 | [−0.000018585, +0.000004769] |
| Independent | 1,024 → 2,048 | −0.000000172 | 0.000001385 | [−0.000002887, +0.000002542] |

Each correction subtracts the two controlled payoffs on shared evaluation paths. All four pointwise intervals span zero. These checks describe grid sensitivity, and bias relative to continuous averaging remains unresolved.

### Reproduction

Run from the repo root in the existing virtual environment. The smoke run used root 11501, 257 fit paths per run and 4,097 main and 2,049 independent evaluation paths. The smoke check supported using the predeclared full-run counts and batches.

```sh
scratch/.venv/bin/python -B otm_reference_experiment.py --smoke
time scratch/.venv/bin/python -B otm_reference_experiment.py
scratch/.venv/bin/python -B -m unittest discover -s tests -v
```

The full run took 13.602 s on macOS 27.2.1 arm64 with Python 3.11.8 and NumPy 2.3.1. It writes `scratch/runs/p10-14a-reference.csv` and `scratch/runs/p10-14a-diagnostics.csv`. The smoke files have a `-smoke` suffix. The 256-grid strike-120 fixture compares streamed results with direct weighted-payoff calculations and replays the recorded child keys. The P10-07 ATM command also ran in an isolated directory for comparison with the original evidence. For notebook reproduction, generate both the P10-07 and P10-14A CSVs from the root, then use the fresh-kernel command in [STATUS.md](../STATUS.md). [Executed price-reference notebook](../notebooks/price_reference.ipynb)

## Matched strike-120 price accuracy and cost

P10-14B repeats the [P10-11 comparison](#matched-atm-price-accuracy-and-cost) at strike 120 with the same GBM inputs, 256-interval grid, 16 configurations and 32 quotes per configuration. Each geometric-control quote includes a fresh independent 256-path fit. Each MLMC quote includes 2,048 allocation paths per level. The time per quote includes the fit, scramble or allocation where applicable. The separate MLMC audit is outside quote timing. Batches use at most 4,096 paths.

The stream tree has the same layout as P10-11 under `SeedSequence(116)`. The PCG64 children `(0,)`, `(1,)`, `(2,)`, `(3,)` and `(4,)` are for scored quotes, warm-up, order, bootstrap and audit. Each score uses 10,000 resamples of 32 complete quotes. The screen adds the reference 95% sampling half-width to the 95th percentile of bootstrap RMSE. Eligible configurations have a screen at or below the target. The median intervals below are 95% quote-level bootstrap intervals.

The benchmark validates the contract, grids, full-run provenance and half-width budget in the [P10-14A reference CSV](#strike-120-price-reference). The main 256-interval reference is 0.432620592428564 with half-width 0.000602863. Sensitivity uses 0.432625508276539 at 1,024 intervals with half-width 0.000602937.

| Configuration | Point RMSE | Screen | Median ms [95% bootstrap interval] | Median transitions |
| --- | ---: | ---: | ---: | ---: |
| Plain MC 8,192 paths | 0.021905 | 0.025994 | 28.947 [28.877, 29.120] | 2,097,152 |
| Plain MC 32,768 paths | 0.008393 | 0.010434 | 116.247 [115.777, 116.917] | 8,388,608 |
| Plain MC 131,072 paths | 0.005983 | 0.007754 | 464.619 [461.986, 467.352] | 33,554,432 |
| Plain MC 262,144 paths | 0.004510 | 0.006143 | 933.276 [930.795, 938.600] | 67,108,864 |
| Geometric control 16 paths | 0.054860 | 0.073084 | 1.540 [1.487, 1.617] | 69,632 |
| Geometric control 32 paths | 0.030219 | 0.036073 | 1.638 [1.577, 1.701] | 73,728 |
| Geometric control 128 paths | 0.017465 | 0.023433 | 1.925 [1.862, 2.086] | 98,304 |
| Geometric control 512 paths | 0.006994 | 0.008632 | 3.788 [3.716, 3.905] | 196,608 |
| Scrambled Sobol 256 points | 0.144276 | 0.172920 | 6.316 [6.215, 6.476] | 65,536 |
| Scrambled Sobol 1,024 points | 0.033288 | 0.039161 | 10.879 [10.833, 10.978] | 262,144 |
| Scrambled Sobol 4,096 points | 0.023611 | 0.028717 | 28.032 [27.748, 28.180] | 1,048,576 |
| Scrambled Sobol 16,384 points | 0.010938 | 0.013794 | 96.353 [95.875, 97.246] | 4,194,304 |
| MLMC SE 0.080 | 0.071516 | 0.085208 | 17.364 [17.232, 17.582] | 1,167,384 |
| MLMC SE 0.040 | 0.050757 | 0.062826 | 17.757 [17.607, 17.995] | 1,191,972 |
| MLMC SE 0.020 | 0.021107 | 0.025487 | 19.736 [19.491, 20.010] | 1,307,376 |
| MLMC SE 0.010 | 0.011210 | 0.014516 | 26.978 [26.442, 27.492] | 1,784,832 |

Geometric control with 16, 32 and 128 evaluation paths had the fastest eligible median at 0.10, 0.05 and 0.025, respectively. At 0.10 the eligible 16- and 32-path median intervals overlap. At 0.05, control with 16 paths and MLMC at SE 0.040 have unresolved eligibility. At 0.025, this applies to control with 32 paths, MLMC at SE 0.020, Sobol with 4,096 points and plain MC with 8,192 paths. For example, the 8,192-path point RMSE is 0.021905 but the screen is 0.025994. The 1,024-grid reference changes point RMSE by at most 0.00000230 and the screen by at most 0.00000271. It preserves the eligible sets, fastest-eligible selections and timing and accuracy flags.

Both strikes selected the same control budgets on this absolute scale. Plain MC has lower absolute RMSE at strike 120 at every tested path count, consistent with lower payoff variance when exercise is less frequent. The MLMC SE 0.010 budget used a median 1.78 million transitions at strike 120 versus 8.28 million at strike 100, reflecting the independent allocation pilots. The same 0.025 absolute target corresponds to about 5.78% of the strike-120 reference and 0.48% of the strike-100 reference. The selections therefore concern fixed-grid absolute price error.

In the separate MLMC audit, the target SE 0.020 run estimated 0.428714561 with SE 0.019020012. Its direct 131,072-path estimate was 0.434630436 with SE 0.006110388. MLMC minus direct was −0.2961 combined SE, within the three-SE audit threshold.

### Reproduction

From the repo root, use the existing virtual environment. The smoke run uses root 11601, three quotes on the first configuration per method and batches of 512. Its output goes to `scratch/runs/p10-14b-smoke/`.

```sh
scratch/.venv/bin/python -B otm_reference_experiment.py
scratch/.venv/bin/python -B price_error_cost.py --strike 120 --smoke
time scratch/.venv/bin/python -B price_error_cost.py --strike 120
scratch/.venv/bin/python -B -m unittest discover -s tests -v
```

The full run took 60.85 s elapsed with 57.824 s summed quote time on macOS 27.2.1 arm64, Python 3.11.8, NumPy 2.3.1 and SciPy 1.17.0. The full-run quote, summary, tolerance and audit CSVs are `scratch/runs/p10-14b-*.csv`. All 57 tests passed. A separate check reproduced the scores and flags on both grids, replayed the 12 smoke quotes and replayed one full quote per configuration at both strikes. The original ATM CSVs were preserved byte for byte. The original notebook used the local ATM replay CSVs. The refreshed notebook uses both sets of [release-run measurements](#clean-checkout-release-verification). [Executed notebook](../notebooks/price_error_cost.ipynb)

## Clean-checkout release verification

The release run started in a detached checkout of `c253575fbc307b276c3247dd5073db0c79ba0d2b` with the release notebook dependency pins applied before installing and running the [README reproduction block](../README.md#reproduce-the-release). The estimators and experiment settings are unchanged from that source commit. The environment was macOS 27.2.1 arm64 with Python 3.11.8, NumPy 2.3.1, SciPy 1.17.0, Matplotlib 3.10.8, ipykernel 7.4.0, nbclient 0.8.0 and nbformat 5.10.4. The worktree's `scratch/runs/dependencies.txt` records the full installed set.

The scored model is risk-neutral GBM with spot 100, maturity one year, rate 5%, dividend yield 2% and annualized volatility 20%, at strikes 100 and 120. Price and pathwise spot delta use a 256-interval trapezoidal average including both endpoints. The [scoring rule](#accuracy-and-selection) uses absolute RMSE. One-shot median wall time covers an independent quote from method setup through estimation, including the geometric fit, Sobol scramble or MLMC allocation where applicable. Warm-ups, reference construction, audits and CSV writes run outside quote timing.

| Quantity | Strike | 256-grid reference | 95% half-width | 1,024-grid reference | 95% half-width |
| --- | ---: | ---: | ---: | ---: | ---: |
| Price | 100 | 5.179607625056 | 0.001100306 | 5.179616729709 | 0.001100379 |
| Price | 120 | 0.432620592429 | 0.000602863 | 0.432625508277 | 0.000602937 |
| Delta | 100 | 0.550323122556 | 0.000149767 | 0.550297791630 | 0.000149477 |
| Delta | 120 | 0.081830202851 | 0.000163433 | 0.081857826285 | 0.000163777 |

Both main price references at each strike meet the 0.00125 half-width budget. Both main delta references at each strike meet the 0.00025 budget. The independent 1,024-grid delta checks use wider sampling intervals and miss that budget. The 1,024→2,048 paired intervals span zero for all four cases. In the ATM price run, the main 512→1,024 correction resolves a small positive difference at the pointwise 95% level. All paired intervals in the strike-120 price and both delta reference runs span zero. These grid comparisons leave continuous-averaging bias unresolved.

### Reproduced selections

Geometric control had the lowest eligible median for every case below. Each row uses 32 independent quotes and includes a fresh 256-path coefficient fit. The time intervals are 95% bootstrap intervals for the medians.

| Quantity | Strike | Absolute RMSE target | Evaluation paths | Point RMSE | Screen | Median ms [95% bootstrap interval] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Price | 100 | 0.1 | 16 paths | 0.048270 | 0.057758 | 1.602 [1.518, 1.736] |
| Price | 100 | 0.05 | 32 paths | 0.030169 | 0.037691 | 1.670 [1.594, 1.745] |
| Price | 100 | 0.025 | 128 paths | 0.019095 | 0.024058 | 2.063 [1.961, 2.232] |
| Price | 120 | 0.1 | 16 paths | 0.054860 | 0.073084 | 1.570 [1.503, 1.641] |
| Price | 120 | 0.05 | 32 paths | 0.030219 | 0.036073 | 1.690 [1.605, 1.783] |
| Price | 120 | 0.025 | 128 paths | 0.017465 | 0.023433 | 1.909 [1.845, 2.011] |
| Delta | 100 | 0.01 | 128 paths | 0.006748 | 0.008840 | 2.235 [2.144, 2.301] |
| Delta | 100 | 0.005 | 512 paths | 0.003248 | 0.003928 | 4.075 [3.947, 4.116] |
| Delta | 100 | 0.0025 | 2,048 paths | 0.001911 | 0.002438 | 11.251 [11.054, 11.477] |
| Delta | 120 | 0.01 | 128 paths | 0.006155 | 0.007159 | 2.250 [2.162, 2.344] |
| Delta | 120 | 0.005 | 512 paths | 0.003325 | 0.004001 | 3.986 [3.931, 4.062] |
| Delta | 120 | 0.0025 | 4,096 paths | 0.001481 | 0.001942 | 21.094 [20.870, 21.681] |

All 12 winning configurations agree with the earlier published benchmarks. Replacing the 256-grid references with 1,024-grid references leaves every winning configuration, eligible set and flag unchanged. The maximum point RMSE change across configurations is 0.00000432 for strike-100 price, 0.00000230 for strike-120 price, 0.00001000 for strike-100 delta and 0.00000752 for strike-120 delta.

The 16- and 32-path price-control medians overlap at target 0.10 at both strikes, as in the published runs. The overlap was absent in the most recent saved local strike-120 price replay. The sole reversal of raw median order relative to the saved comparison CSVs is between the strike-120 delta MLMC SE 0.004 and geometric control with 4,096 evaluation paths. The earlier saved medians were 20.655 and 20.759 ms, respectively. The release medians were 21.432 and 21.094 ms. This leaves the selections unchanged and matches the order of the original published pair (20.769 and 20.735 ms, respectively). The full notebooks retain the current timing and unresolved-eligibility flags. At the tightest strike-120 delta target, the 2,048-path control remains unresolved with RMSE 0.002071 and screen 0.002542.

### Evidence and provenance

The audit used the 2,048 complete quote rows and their recorded seeds to recompute all 64 point RMSEs, bootstrap screens, median intervals and transition medians. It checked all 12 decisions and their unresolved and timing flags under both reference grids. The seeded fields of 3,747 rows in 19 input, summary and audit CSVs were compared with the prior local evidence using absolute and relative tolerances of 1e-12 for floating-point results and exact labels, stream keys and counts. This tolerance is well below the displayed price and delta precision and the uncertainty governing eligibility. The largest numeric difference was 8.88e-16, in a fixed-grid pilot payoff estimate. All scored quote values and transition counts reproduced exactly. The tolerance CSVs were audited independently, with wall times and overlap flags evaluated for each run.

The release table above and the refreshed notebooks share the following inputs from the detached checkout. Earlier tables in this document retain their milestone measurements and commands.

| Release notebook | CSVs under the worktree's `scratch/runs/` |
| --- | --- |
| [Plain MC baseline](../notebooks/plain_mc_baseline.ipynb) | `p10-04-fixed-grid.csv`, `p10-05-paired-grid.csv` |
| [Price references](../notebooks/price_reference.ipynb) | `p10-07-reference.csv`, `p10-07-diagnostics.csv`, `p10-14a-reference.csv`, `p10-14a-diagnostics.csv` |
| [Matched prices](../notebooks/price_error_cost.ipynb) | `p10-11-*` and `p10-14b-*` summary and tolerance CSVs |
| [Spot delta](../notebooks/spot_delta.ipynb) | `p10-12-spot-delta.csv`, `p10-13a-*.csv`, `p10-13b-*` summary and tolerance CSVs |

The release evidence lives under `scratch/p10-14c-checkout/scratch/runs/` in the verification workspace. It includes `source-commit.txt`, `dependencies.txt`, the reproduction and audit logs, and `p10-14c-manifest.sha256`. The README sequence regenerates the numerical evidence and measures new wall times.
