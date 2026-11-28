# Repository instructions

## Start from verified state

- Apply Build Pristine Code throughout planning, implementation, verification, and review. Load the installed skill when available. Apply these repository instructions in every environment.
- Read `STATUS.md`, the corresponding step in `ROADMAP.md`, and the files and outputs that step relies on. Inspect Git branch, HEAD, worktree changes, and relevant history before editing. A GitHub review should record the branch or SHA it reads.
- Use `ROADMAP.md` for intended work and `STATUS.md` for reported progress. Check material claims against source, executed commands, test output, or run artifacts. If a report is stale, incomplete, or from a different revision, say what is verified and update the checkpoint only after inspecting the evidence. Read fresh files when resuming in a new session.
- Preserve existing changes. Resolve conflicting scope or numerical assumptions before implementing the affected calculation. Use the current user instruction and record material decisions at the relevant checkpoint.

## Work on one runnable step

- Each handoff covers one roadmap step or one scoped fix. If a step becomes too large to explain and run in one sitting, propose a split and complete the smallest useful increment first.
- Before implementation, state one question, the governing calculation and conventions, and a small worked example or expected behaviour. During the review, connect the observed output to that calculation.
- Deliver one documented command for the example or experiment, a small output that can be read without opening the source, and a check with a rationale. Use exact commands and distinguish execution in the current environment from future local runs.
- Complete the requested step and its verification before expanding scope. Capture the handoff in `STATUS.md` and name one next step. The roadmap defines the sequence. Each implementation request defines the active scope.

## Write and verify the implementation

- Use Python for the initial study. Reuse one authoritative implementation for each calculation. Use cohesive domain objects where they clarify ownership and vectorised functions for numerical kernels. Keep entry points thin and add directories when their contents first become useful.
- Document inputs, units, grid conventions, sample counts, RNGs, and consequential tolerances. Use deterministic identities or independent benchmarks where available. Keep experiment configuration and stochastic streams explicit.
- Record the exact run command, input configuration, seed, library versions, and evidence path for substantive numerical results. Distinguish exploratory measurements from held-out findings, and sampling uncertainty from grid error. Report failed and inconclusive checks accurately.
- Use `scratch/` for generated runs and caches. Track small, curated evidence only when needed for a reproducible research checkpoint. Use concise technical prose in repository artifacts.
- Follow the established Git workflow. Before committing, review the exact staged diff, run the relevant checks, and stage only task-owned changes. Verify push status separately from local commit status.
- Every P10 commit must use `KVInator <87358683+KVInator@users.noreply.github.com>` as both author and committer and omit any Codex co-author trailer. Check `git var GIT_AUTHOR_IDENT` and `git var GIT_COMMITTER_IDENT` before committing. If either identity differs, leave the work uncommitted for the Mac checkout. Verify the resulting commit metadata and trailers before pushing.

## Record the handoff

Keep `STATUS.md` short. Record the step ID, what passed, the reproduction command, one interpretable result, any open issue, and the exact next step. Point to evidence by path and cite the commit that produced it when available. Report the resulting SHA separately if the evidence and status are committed together. Keep the roadmap current when scope changes. Use Git history for past checkpoints.
