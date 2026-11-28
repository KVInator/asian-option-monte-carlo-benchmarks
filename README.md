# Asian Option Simulation Benchmarks

How much computation does it take to estimate a continuously averaged arithmetic Asian call’s price or spot delta to a stated tolerance? This project studies that question under geometric Brownian motion with plain Monte Carlo, geometric control-variate Monte Carlo, randomized quasi-Monte Carlo, and multilevel Monte Carlo.

The study starts with one at-the-money call. It measures sampling uncertainty and time-grid bias before comparing estimators at matched accuracy. A second strike tests whether conclusions from the base case extend to an out-of-the-money option.

- [Current checkpoint](STATUS.md) records the active step and verified evidence.
- [Research roadmap](ROADMAP.md) defines the scope, sequence, and completion checks.
- [Repository instructions](AGENTS.md) govern how to resume, implement, and verify each step.

The initial checkpoint establishes the research plan. The first numerical exercise evaluates the discounted payoff of a supplied deterministic path.
