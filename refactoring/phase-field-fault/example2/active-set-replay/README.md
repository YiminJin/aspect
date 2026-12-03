# Reusing the first correction’s free phase coefficients in granite

The first physical correction repeatedly discovers nearly the same free phase coefficients. Reusing the last accepted set reduced whole-step wall time by 21.2–21.4× on steps 1945–1946 and 21.7–22.4× on steps 2569–2570, across two timing orders. The second window tests the reported 125-pass regime and a change in which coefficients may move.

**Recommendation.** Promote the default-off hint to a longer private pulse replay. The whole-step gain exceeded the variation between timing pairs, and every physical and solver check passed. The longer replay should include a shrinking free set and a rejected timestep or change of mesh. These six distinct steps exercised new releases, but contained no false-positive hints, retries, mesh changes or fallback calls.

## Timings

Both modes start cold at 1944 and 2568. Each row gives the timestep duration, first physical correction counters, and elapsed seconds. The last two columns each show primary / repeat. Counts match between repeats. The distributed solve count includes residual polishing.

| Step | Mode | Δt (µs) | Passes | Releases / blocks | FGMRES calls | Krylov iterations | First correction (s) | Whole step (s) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1944 | cold (startup) | 0.148037 | 99 | 98 / 0 | 100 | 61,231 | 85.62 / 84.61 | 87.50 / 86.42 |
| 1944 | warm (startup) | 0.148037 | 99 | 98 / 0 | 100 | 61,231 | 85.06 / 84.81 | 86.93 / 86.64 |
| 1945 | cold | 0.262982 | 99 | 98 / 0 | 100 | 61,355 | 84.34 / 82.97 | 86.02 / 84.69 |
| 1945 | warm | 0.262982 | 1 | 0 / 0 | 2 | 1,110 | 2.09 / 2.11 | 3.83 / 3.82 |
| 1946 | cold | 0.256619 | 99 | 98 / 0 | 100 | 61,275 | 84.98 / 83.24 | 87.09 / 85.24 |
| 1946 | warm | 0.256619 | 1 | 0 / 0 | 2 | 1,137 | 2.24 / 2.14 | 4.34 / 4.13 |
| 2568 | cold (startup) | 0.258343 | 127 | 126 / 0 | 128 | 78,284 | 107.25 / 113.10 | 109.10 / 115.08 |
| 2568 | warm (startup) | 0.258343 | 127 | 126 / 0 | 128 | 78,284 | 108.08 / 111.90 | 110.05 / 113.86 |
| 2569 | cold | 0.260747 | 129 | 128 / 0 | 130 | 79,960 | 108.87 / 115.87 | 110.54 / 117.64 |
| 2569 | warm | 0.260747 | 3 | 2 / 0 | 4 | 2,546 | 4.27 / 4.37 | 6.03 / 6.20 |
| 2570 | cold | 0.263196 | 129 | 128 / 0 | 130 | 79,906 | 108.59 / 115.15 | 110.56 / 117.23 |
| 2570 | warm | 0.263196 | 1 | 0 / 0 | 2 | 1,101 | 2.11 / 2.17 | 4.16 / 4.31 |

| Comparable steps | Cold, primary / repeat (s) | Warm, primary / repeat (s) | Seconds saved, primary / repeat | Whole-step speedup, primary / repeat |
|---|---:|---:|---:|---:|
| 1945–1946 | 173.11 / 169.93 | 8.16 / 7.96 | 164.95 / 161.97 | 21.2× / 21.4× |
| 2569–2570 | 221.11 / 234.87 | 10.20 / 10.50 | 210.91 / 224.36 | 21.7× / 22.4× |

Across the cold runs FGMRES consumed 96.0–96.2% of the first physical correction (79.66–111.40 s). Building and factoring the per-pass phase metric cost 2.70–3.80 s per first correction. One-time bulk/operator and Stokes setup took 0.074–0.123 s. The remainder, including stage assembly, lifting, free-row and sign checks, was 0.470–0.621 s by difference of rank maxima. Across both modes the continuity check took 0.0043–0.0076 s and required zero linear solves. Later physical corrections together took 1.17–1.34 s per step. The eight sequential launches used 27.54 minutes elapsed on two ranks.

## Coefficient identities and physical checks

| Transition | Previously free | Shared | Previously free, now fixed | Newly free |
|---|---:|---:|---:|---:|
| 1944 → 1945 | 98 | 98 | 0 | 0 |
| 1945 → 1946 | 98 | 98 | 0 | 0 |
| 2568 → 2569 | 126 | 126 | 0 | 2 |
| 2569 → 2570 | 128 | 128 | 0 | 0 |

Every nonterminal pass made exactly one global release or block. The terminal pass certified the constrained correction. No coefficient was released twice or reblocked within a first correction. The first-correction free identities matched cold at each accepted step in every repeat. At step 2569 the ordinary multiplier test released rows 10624 and 10822 in that order.

| Maximum absolute warm–cold difference | Observed |
|---|---:|
| Endpoint clock | 0 s |
| Physical midpoint clock | 0 s |
| Signed strip rate, all 48 strips | 4.22e-15 m/s |
| Accumulated strip slip | 3.39e-21 m |
| State age | 1.73e-18 s |
| Strip angle | 0 rad |
| Native phase coefficient, all 6,642 | 1.04e-14 |
| Left 0.01 m/s front | 0 m |
| Right 0.01 m/s front | 2.22e-16 m |
| Seed-connected φ = 0.01 front x | 0 m |
| Seed-connected φ = 0.05 front x | 0 m |
| First intact strip, physical phase row | 1.78e-15 J/m |

All twelve accepted steps across the four warm-mode launches matched their cold controls within the same-equation budgets. All 36 formed strips (0–35) and 12 unformed strips agreed at every endpoint. The two phase contours stayed at x = 1.112175270599 and 1.096323033266 m, y = 0.375 m. The Bernstein bound on absolute phase strictly ahead of the original 1.125 m seed tip was 0. Maximum endpoint coefficient bound violation was 3.47e-18, and healing was 0.

Over all 48 returned linear corrections, the largest stage bound violation was 0 and the largest wrong-sign multiplier was 0. The maximum final free-row relative residual was 4.14e-13, and the worst true relative residual checked across passes was 4.14e-13. Returned nonlinear mechanics and projected-phase residuals reached at most 1.18e-18 and 4.31e-13, respectively. The largest measured slip fraction was 0.178340 and the largest absolute logarithmic state change was 0.093255. All 24 proposed steps were accepted on the first attempt, with zero retries, zero cold fallbacks and 0 s of failed-attempt time.

## What was measured

The primary replay starts from the accepted step-1943 state at 100.038049645899 ms. Its restart metadata names pending step 1944, with its already proposed endpoint at 100.038197683152 ms. At this point the archived first physical correction takes 99 passes. To test the reported count near 125 and a change of active set, a second three-step replay starts after step 2567 at 100.112931655692 ms. The restart names pending step 2568 at 100.113189998518 ms. The production log records 127, 129 and 129 passes on steps 2568–2570. The parent copies came from these generations, in order.

```text
build-granite-pulse-front/stage1/stopped-1943/restart/02
build-granite-pulse-front/stage2-from-2511/output/restart/03
```

The second private restart pointer selects generation 03. Production remained stopped at step 2583 with its own pointer selecting generation 02.

Both use optimized ASPECT 3.1.0 at recorder revision `5cff4b41938c872ccde6847f114936d995f81c43`, deal.II 9.6.2, Trilinos 14.2.0 and Open MPI 5.0.6. The granite grid has 738 cells on three levels, 36,829 ASPECT DoFs, 6,642 native Bernstein phase coefficients and 48 strips. The MPI-distributed solver uses FGMRES on the condensed coupled system with a block Stokes preconditioner and a working-set phase ILU. Friction uses safeguarded Newton. Proposal safety is 0.9, maximum slip fraction is 0.2 and maximum absolute log-state change is 0.1. The true linear residual tolerance is 8e−13, the release threshold is 1e−12, and the returned nonlinear mechanics and projected-phase gates are 1e−12 and 1e−7.

The private build takes the Release compile and link flags from the existing build, including GCC 12.4.0, native SIMD and the original recorder include. It replaces changed object files in a separate link. The switch is off by default, and both modes run the same instrumented binary. Comparing the resolved parameters with the production export found two end-step termination entries and one registration difference. The recorded production binary advertised the default-disabled mature prescribed-contact filter. That selector is absent in the clean revision and is outside the growing-strip call path. The compact observer, output frequencies, numerical tolerances and granite parameters match. At the six matched clocks the primary cold runs reproduced all 42 historical recorder CSV files byte for byte, including both native phase shards and the physical tip diagnostics.

| Executable or plugin | SHA-256 |
|---|---|
| Production recorder | `c5039506296112cc10b46b78916977f035ce02af28392a22e163225a166c8724` |
| Private replay executable | `87745f9ec7f63b6b72b926d3ef0a5fe280ce7059d90f0dea11b7a0b0a2ec0d27` |
| Shared read-only granite observer | `eadb9bcc9116c32d189227eb8fb4b8e37b95d7b5e03cf8a5a74e01db5e00c159` |

```text
build-granite-pulse/recorder/aspect-release
build-granite-active-set/aspect-release
build-granite-continuity/matrix/observer/libgranite_history.release.so
build-granite-pulse-front/stage2-from-2511/output/parameters.prm
```

### Correction and acceptance

The simulator calls `advance_midpoint`, which enters `solve_midpoint`. The latter restores continuity on the incoming feasible stage, assembles the physical stage and calls `solve_linearized_obstacle`. In the distributed backend, `MidpointKrylov::Impl::solve` holds a rank-owned map of constraints. The prototype changes one initialization decision. On the first physical correction only, a previously free phase coefficient may start outside that map. Hard constraints, hanging rows and equal bounds still take precedence. Both modes start from the same stage and zero feasible correction. Each pass enforces the current bounds, or checks the true free-row residual and the mass-scaled multiplier signs. A global winner can block or release one coefficient per unsuccessful working-set pass. Residual polishing can take more than one distributed solve per pass.

The final first-correction free IDs are staged on their owning ranks. Only the simulator’s post-accept signal makes them available to the next step. Each attempted step starts with an empty trial buffer. A DoF setup clears both buffers before renumbering. A restarted process starts cold. The solver stores the terminal working-set membership including coefficients with small increments, without imposing a diagnostic amplitude cutoff. A recoverable warm nonlinear-solver failure invokes the stock solve with the same accepted material, fields and proposed duration before returning to the timestep driver. The experiment adds no stored checkpoint state. The first, later and continuity corrections retain the same residual, optimality and publication gates.

```text
refactoring/phase-field-fault/example2/active-set-replay/prototype.patch
source/simulator/solver/midpoint_fault.cc
source/simulator/solver/midpoint_krylov.cc
source/simulator/core.cc
```

### Timing and field comparison

Each launch used two single-threaded ranks pinned to Linux CPUs 0 and 1, on distinct physical cores. The two windows each use the order cold, warm, warm repeat, cold repeat. The launches ran consecutively. Counters accumulate in memory. Each correction writes one small trace per rank after it converges. The phase ID is its global coupled-system row, valid within a window with fixed DoF numbering. Setup, metric construction, and time inside FGMRES are maximum elapsed times across the ranks. FGMRES includes matrix actions and preconditioner applications. The separately timed metric work builds the masked phase matrix and factors its ILU. Setup includes the bulk tangent, strip coupling and Stokes inverse setup. Rank maxima need not add exactly.

First- and later-correction timers include physical stage assembly, metric selection and the linearized obstacle solve. The continuity timer includes its residual assembly. The whole-step timer runs from one ASPECT timestep header to the next, or through the final checkpoint and MPI exit for the last step. It also includes final nonlinear verification, publication, postprocessing and process teardown where applicable. The comparable totals exclude the cold startup of each launch.

The comparison pairs all 48 signed rates at interval midpoints and slip, age, formed flags, angles and Bernstein coefficients at accepted endpoints. Matching uses strip identity and cell origin, size and local basis index. The compact observer omits a cell only when all nine coefficients are exactly zero. The checker zero-fills missing cells on the union of physical patches. It checks healing against each run’s own preceding frame. The 0.01 and 0.05 phase fronts are the seed-connected contours from the native patch evaluator at 16 sampling intervals per finest cell edge. The 0.01 m/s left and right slip-rate fronts use linear interpolation between strip centers. All physical clocks have a 1e−15 s absolute budget. The phase floor is 1e−9, rates, slip, age and front distances use 1e−11 in SI units, angles use 1e−7 rad and the physical tip residual uses 1e−8 J/m, with 1e−7 relative for physical fields. Identities and flags must match exactly.

## Reproduce

From the worktree root, use a fresh private directory for a new build and new timed runs. The original measurements used the default directory below. Set `GRANITE_REPLAY_DIR` to a fresh worktree-relative directory to retain these raw runs while repeating them.

```sh
d=refactoring/phase-field-fault/example2/active-set-replay
python3 "$d/build.py" base
python3 "$d/build.py" solver
python3 "$d/replay.py" cold warm warm-repeat cold-repeat
python3 "$d/replay.py" --parent 2567 cold warm warm-repeat cold-repeat
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B "$d/analyze.py"
```

The four run directories in each window contain the effective parameter file, input and final checkpoint, solver log, rank-owned ID traces, and timestamped events. The CSVs give individual steps, all linear corrections and all matched output checks. The JSON preserves the first physical correction’s terminal IDs and ordered changes for each run.

```text
build-granite-active-set
refactoring/phase-field-fault/example2/active-set-replay/timings.csv
refactoring/phase-field-fault/example2/active-set-replay/solves.csv
refactoring/phase-field-fault/example2/active-set-replay/fields.csv
refactoring/phase-field-fault/example2/active-set-replay/coefficient-ids.json
refactoring/phase-field-fault/example2/active-set-replay/active-set-replay.png
```

**Figure.** Whole-step elapsed wall time on two ranks for both replay orders (left), and the signed midpoint slip rates from the final accepted interval at all 48 strip centers (right). The first point in each timing series starts cold. The horizontal dotted line is 0.01 m/s.
