# Plain Monte Carlo baseline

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

The seeded demo and pilot tables use the [documented commands](../README.md#reproduce-the-baseline). The [notebook](../notebooks/plain_mc_baseline.ipynb) reads the generated CSVs for plotting. The captured tables and figures were reproduced from the [plain Monte Carlo baseline commit](https://github.com/KVInator/asian-option-simulation-benchmarks/commit/0dd9486c108c0c9c605f82bd1da7741268ed088a). Wall times in the first table come from the recorded Mac run.
