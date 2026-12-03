# Commit the warm start and resume the granite Example 2 run

Carry this through in the existing granite thread on `pf-rsf`. Make a focused local commit, verify the installed Release executable, then launch and confirm the production continuation. Proceed directly between these steps when the checks pass.

## 1. Commit the qualified solver change

- Start from the qualified implementation and the current worktree. Preserve unrelated changes, including concurrent Example 1 work. Record the commit SHA and the installed binary used for the continuation.
- Add a default-off solver parameter for reusing the preceding accepted step’s free phase coefficients. Enable it explicitly in the granite continuation input. Keep the cache local to the solver or simulator instance. Only the first physical coupled correction uses it. The initial phase and displacement, hard constraints, phase bounds, multiplier checks, and residual tolerances stay as in the qualified solver.
- Publish the new hint only after the entire timestep is accepted. A rejected trial discards its candidate hint. A retry uses the last accepted hint. Clear the cache on restart and whenever the DoF layout or ownership changes. Preserve the qualified cold fallback on recoverable warm-solver failure, starting from the same parent and proposed duration. No checkpoint-format change is needed.
- Keep test-only environment switches, forced timestep rejection, the hard-coded witness row, and per-rank trace files out of the installed solver. Keep routine diagnostics sufficient to tell whether a step used the hint and how many passes it took. If retaining the qualification scripts in the repository, include their updated reader and `attempt_history.py` dependency.

## 2. Verify the installed Release configuration

Build and install Release using the project’s normal procedure. Run the existing Release unit tests and growing-fault regression. For the replay and continuation, invoke the installed binary by its resolved path, with the matching granite observer and production friction method. Record the executable and plugin identities, effective parameters, and test results.

Use a private copy of the **step-2567** production parent for a three-step replay with the option enabled. The earlier qualification used generation 03 under `build-granite-pulse-front/stage2-from-2511/output/restart`. Compare steps 2568–2570 with archived stock output at the same accepted clocks, using the existing same-equation budgets. Check all 48 strip rates at midpoints, then slip, age, native phase, formed flags and both damage contours at endpoints. Check residuals, irreversibility and retries.

The expected first-correction pass counts are **127, 3, 1**. The first step starts cold, the second releases two additional coefficients, and the third reuses the complete set. Investigate a material discrepancy before launch. Verify that omitting the new option selects the stock path. The three-step replay is the installed-build check. The wrong-hint and rejection probes already qualified the mechanism; repeat them if the promotion changes the associated logic.

## 3. Resume the production history

- Inspect the production restart pointer and generation metadata. Identify the newest complete, loadable production checkpoint by its accepted parent, time and pending step. The last reported output was **step 2583 at 100.117333933 ms**. An output frame alone does not establish that a checkpoint exists at that step. If the newest valid parent is earlier, replay the overlap and compare it against retained production frames before appending new history.
- Preserve the selected production checkpoint and existing outputs. Use the project’s normal continuation layout or a new continuation directory with a copy of that checkpoint. Start exactly one production launcher. Use the effective production parameters, including the existing physical endpoint, 738-cell fixed mesh, 48 strips, two MPI ranks, one thread per rank, and the 0.9 proposal safety factor, 0.2 maximum slip fraction, and 0.1 maximum absolute logarithmic state change. Enable the new option. Use the production termination settings in place of the private replay’s end-step setting.
- Verify the first resumed step starts cold and the next eligible step uses the accepted hint. Follow the job through the first newly accepted output beyond the archived history and confirm continued progress. Keep it running to the existing endpoint. Record the command, job or process ID, output path, restart parent, latest newly accepted step/time, and initial pass counts and wall times. If completion occurs during verification, report the final checkpoint instead.
- Continue observing the 0.01 and 0.1 m/s slip fronts, signed rate on strip 35, both seed-connected damage contours, and formation of strip 36. These are separate scientific measurements. A slip pulse reaching the end of the seed and damage advancing into intact material can occur at different times.
