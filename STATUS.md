# Current checkpoint

## P10-14C · Clean-checkout release verification complete

The [README reproduction block](README.md#reproduce-the-release) passed from detached source `c253575` with the release notebook requirements applied. The fresh venv used Python 3.11.8 on macOS 27.2.1 arm64. It installed NumPy 2.3.1, SciPy 1.17.0, Matplotlib 3.10.8, ipykernel 7.4.0, nbclient 0.8.0 and nbformat 5.10.4. Dependency installation, testing, data generation and notebook execution took 5 min 59.20 s. The block supports `RELEASE_PYTHON` because the system Python 3.9.6 could not install the pinned NumPy.

All 57 tests passed. All four notebooks executed in fresh kernels. Their eight figures, eight tables and 12 local links were checked. The audit matched 2,048 seeded quote values and transition counts and recomputed all 64 configuration scores and all 12 decisions with both references. Geometric control kept every published selection. The strike-120 delta MLMC SE 0.004 and 4,096-path control medians swapped order relative to the prior local replay without changing a winner. The 16- and 32-path price medians overlap at 0.10 for both strikes in this run.

The run log, dependency freeze, audited CSVs and checksum manifest are in `scratch/p10-14c-checkout/scratch/runs/`. The [release evidence and limitations](docs/methodology.md#clean-checkout-release-verification) identify the source CSVs for the published notebook outputs. Finer-grid references preserved every eligibility set and decision. Bias relative to continuous averaging remains unresolved.
