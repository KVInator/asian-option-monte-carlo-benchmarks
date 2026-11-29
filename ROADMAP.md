# Research roadmap

## Question and release scope

Which estimator reaches a specified price or spot delta accuracy with the least computational work for a continuously averaged arithmetic Asian call under risk-neutral geometric Brownian motion?

The first release compares plain Monte Carlo (MC), MC with a geometric Asian control variate, single-level randomized quasi-Monte Carlo (RQMC), and multilevel Monte Carlo (MLMC). It starts with one at-the-money case and repeats selected experiments for one out-of-the-money case. The release consists of runnable estimators, verification checks, reproducible error-versus-cost experiments, and a report on observed trade-offs.

## Financial and numerical conventions

| Item | Starting convention |
| --- | --- |
| Contract | European-style arithmetic Asian call with continuous averaging from inception to expiry, fixed strike, and unit notional. Payoff is paid at expiry. |
| Base inputs | Spot 100, strike 100, maturity one year, risk-free rate 5%, dividend yield 2%, and annualized volatility 20%. Rates are continuously compounded. |
| Stress case | Strike 120 with the other base inputs held fixed. |
| Model | Risk-neutral GBM with constant parameters. Exact lognormal transitions at grid nodes. |
| Averaging | Composite trapezoidal approximation using both endpoints on equally spaced grids. The grid introduces averaging bias relative to the continuous contract. |
| Price and delta | Price per unit notional in price units. Spot delta is the derivative with respect to initial spot, with other inputs held fixed. |
| Timings | Measure compute wall time and work units. Document hardware, software, timed boundaries, repeated estimates, and the cost of any tuning used to reach a target. |

All inputs are synthetic. These defaults define a reproducible experiment and can be changed as a recorded research decision before a comparison is evaluated.

## Milestones

Each milestone introduces one calculation or experiment. In each handoff, give the intuition and a worked example, implement that increment, run one documented command, and interpret an actual output before selecting the next increment. The command and results are recorded as each step is implemented.

### Foundation and plain Monte Carlo

| ID | Question and runnable increment | Completion evidence |
| --- | --- | --- |
| **P10-00** | Establish a Git repository and record the research plan, collaboration rules, and live checkpoint. Set up a private remote for the study. | A clean initial commit, the intended default branch, the remote state, and a named next step. |
| **P10-01** | What is a single Asian payoff? Read a short sequence of equally spaced supplied spot values, compute its trapezoidal average, and discount its call payoff. Print the average and payoff. | `[100, 110, 140]` produces average 115 and payoff `15 * exp(-0.05)` at strike 100, rate 0.05, and maturity 1. A constant path and a zero-payoff path provide independent checks. |
| **P10-02** | Where do spot paths come from? Simulate exact GBM grid nodes. Find the link between supplied normal increments, log returns, and the shape of a path batch. | One small seeded simulation and a check against the exact transition on supplied increments. Check that zero volatility gives the expected deterministic path. |
| **P10-03** | How does a payoff become a price? Combine independent paths, discounted payoffs, sample mean, standard error, and an approximate 95% sampling interval. | One seeded Asian estimate with uncertainty, a deterministic Asian value, and a European terminal-payoff test against Black–Scholes. Verify online or batched statistics against a direct calculation. |
| **P10-04** | What does buying more paths achieve? Run repeated plain MC estimates at one fixed grid and vary the path count. | A per-replication table and a summary of empirical dispersion and reported standard errors. Relate the pattern to the expected square-root scaling and note any sampling variability. |
| **P10-05** | What changes when the averaging grid is refined? Use common paths to compute adjacent-grid discounted payoff differences. | A signed difference and paired interval for each grid pair, with grid and path counts. Explain which refinements the pilot resolves. |

### Strong baseline and numerical reference

| ID | Question and runnable increment | Completion evidence |
| --- | --- | --- |
| **P10-06** | Can a related option payoff reduce noise? Apply an analytically valued geometric Asian payoff with weights matching the arithmetic grid. Estimate its control coefficient on independent pilot paths and freeze it for evaluation. | A check of the geometric analytic expectation against simulation on the same weights. Report the observed variance and work for plain and controlled estimates on matched inputs. |
| **P10-07** | How precise is the price we will compare against? Set the accuracy and reference budgets, then build a high-resolution value with streams independent of comparison runs. Quantify sampling error and investigate residual grid bias. | A reference price with a reported sampling interval, grid-refinement evidence, a separate cross-check, and a statement of which tolerances the reference can resolve. |

### Alternative estimators and price comparison

| ID | Question and runnable increment | Completion evidence |
| --- | --- | --- |
| **P10-08** | Does a scrambled Sobol design reduce sampling noise at a fixed grid? Use powers-of-two point counts and independent scrambles. | Repeated scramble means, uncertainty from between-scramble variation, and a matched fixed-grid comparison against MC. The whole scramble is the unit of replication. |
| **P10-09** | Why is the difference of two coupled payoffs easier to estimate? Estimate variance and work across a few coarse–fine levels using the nested-path construction. | Per-level means, variances, and costs. Compare the observed correction variance with an uncoupled diagnostic on a small matched case. |
| **P10-10** | How do the level corrections combine? Implement the MLMC telescoping estimator. Start with independently estimated levels and allocate samples from measured level variance and cost. | Reconcile the level sum with a direct fine-grid MC price within sampling uncertainty. Record level sample counts, work, and the grid-bias diagnostic. |
| **P10-11** | Which configuration gives the fastest eligible quote for the ATM price? Compare repeated estimates on the common 256-interval grid. | A price error-versus-cost chart and a table of the fastest observed eligible configuration per tolerance. Include uncertainty, close timings, and unresolved cases. |

### Delta and release

| ID | Question and runnable increment | Completion evidence |
| --- | --- | --- |
| **P10-12** | How does averaging affect spot delta? Implement the pathwise derivative under GBM and cross-check against a central common-random-number bump over a small bump-size sweep. | A reproducible delta estimate and a bump-sweep table showing the effect of bump size and sampling noise. |
| **P10-13A** | How precisely can the ATM and OTM deltas be resolved? Estimate controlled delta references using the 256-interval scoring grid and a separate fine-grid check. | Per-strike sampling intervals and budget outcomes, paired refinements, and an independent 1,024-interval check. |
| **P10-13B** | Do the price conclusions carry over to delta? Compare all four methods on the matched ATM and OTM cases using the fixed-grid references. | A delta error-versus-cost chart, tolerance outcomes, and an explanation of observed differences using the 0.010, 0.005, and 0.0025 delta RMSE targets. |
| **P10-14A** | How precisely can the strike-120 price be resolved? Build 256-interval scoring and 1,024-interval sensitivity references using geometric control. | Sampling half-width checks at both grids, independent same-grid comparisons, and paired grid refinements. |
| **P10-14B** | Which configurations give the fastest eligible strike-120 price quotes? Compare the four methods on the common 256-interval grid using the P10-14A references. | Matched price error-versus-cost results, tolerance selections and sensitivity to the 1,024-interval reference. |
| **P10-14C** | What can a reviewer reproduce and conclude? Run the documented release configuration from a clean checkout. | Passing checks, retained reproducible evidence, and a concise methodology and findings report. Claims name the tested cases, error and cost metrics, and uncertainty. |

## Experiment design

- **Fixed-grid pilot.** Hold the grid at 64 intervals. Use 16 independent repeats at each of 1,024, 4,096, and 16,384 paths. Record estimates, standard errors, and compute time. The sampling interval targets the grid-defined price.
- **Paired-grid pilot.** Simulate 65,536 paths at 256 intervals and reuse their exact spot values on grids of 8, 16, 32, 64, and 128 intervals. Report intervals based on pathwise differences. Adjacent-grid changes diagnose mesh sensitivity. Remaining bias to the continuous value needs separate assessment.
- **Accuracy targets.** Provisional price RMSE targets are 0.10, 0.05, and 0.025 price units. Confirm the targets, the delta tolerances, the allowable reference uncertainty, replicate counts, and compute budget at the relevant milestone before final comparisons. Use a pilot to choose sustainable budgets and record changes.
- **Matched error–cost runs.** Use the same contract, inputs, accuracy definitions, and reference for each comparison. Tune on pilot streams. Evaluate with independent streams. Record seed derivation, level or grid sizes, point counts, repetitions, cost units, and environment. Include any calibration or allocation work a method needs to hit the target and state how it was timed.
- **Decision rule.** Evaluate the grid choice and sampling budget together when judging continuous-contract accuracy. Report reference uncertainty alongside repeated-run error and flag rankings that depend on the reference or sit within measurement uncertainty. Explain results for tested tolerances and cases.

## Research artifacts and scale

Maintain a concise README and a methodology and results note with equations, run settings, measured tables, and interpretation. The baseline notebook plots the two plain Monte Carlo pilots. Extend the research outputs at the reference, price-comparison, and delta-comparison checkpoints. Notebook calculations use the project implementations or their generated CSVs.

At the reference checkpoint, profile the current payoff evaluation and use bounded batches for fine-grid paths. Use a shared vectorized payoff implementation if profiling warrants the change. Check it against the existing scalar fixtures and the recorded seeded baseline. Use the observed sampling and grid errors to choose path counts, grids, and a compute budget before running the final comparisons.

**Release sequence.** Establish the strike-120 reference in P10-14A, run the matched price comparison in P10-14B, then reproduce and review the release in P10-14C.

A market-input case can follow the GBM comparison as a separately reported extension. Record the valuation date, input sources, and contract conventions before running it. A change in dynamics requires its own reference and validation.

## Pace and extensions

Treat the first three runnable steps as short separate sessions. Allow a session each for the two pilots and revisit the work budget once their run times are known. Reference construction, MLMC allocation, and the two final comparisons may each need a second session. Separate machine runtime from hands-on work.

After the release, possible studies include a Brownian-bridge path construction for scrambled Sobol, a multilevel RQMC estimator, or a second dynamics or payoff family. Each extension gets its own question and verification plan.
