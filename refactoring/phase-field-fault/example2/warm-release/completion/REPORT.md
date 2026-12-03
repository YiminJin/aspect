# Granite Example 2 four-rank completion report

**The continuation finished normally.** At 02:43:45 Pacific on 3 December 2026 the launcher exited with status 0. ASPECT shortened the final step to 0.264570 µs, accepted step 3318 at the configured 100.300000 ms endpoint, reported “Termination requested by criterion: end time”, and wrote the termination checkpoint.

## Output and solver checks

All 735 steps from 2584 through 3318 appear once in order and have an acceptance message, a 48-strip field table, and four readable phase shards. The final statistics row and the strip frame both give 0.1003 s. The restart pointer selects generation 01. Its mesh, cell data, serialized state and metadata are present. The metadata records pending step 3319 at 0.10030033412348653 s, consistent with the next proposal of 0.334123 µs after the final accepted clock. Verification used saved files and logs.

The shutdown warning reports 647 nonlinear solver failures accumulated over the simulation history. ASPECT serializes that counter in its checkpoints. The earlier private replay from step 2567 already printed 647. The four-rank continuation took one attempt per accepted step with zero repeated steps and zero warm-to-cold fallbacks. The maximum reported true relative linear residual was 7.52e−13 against 8e−13. The largest final mechanics and projected-phase residuals were 1.40e−18 and 8.12e−13, respectively.

The live observation CSV had 734 rows. At step 3120, ASPECT also wrote graphical output and padded the acceptance message to align the two output labels. The launcher's single-space text match missed that diagnostic line. All five raw files for the step are present. The accompanying 735-row table includes the recovered observation, reconstructed with the original observer analysis.

## Runtime

Four ranks with one thread each took 1 h 52 min 9 s wall time. The restart step took 70.88 s. Across the following 734 warm steps the median whole-step time was 4.33 s and the mean was 9.07 s. The earlier seven-step comparison measured 2.50 s on a different physical interval. The largest cost here was step 3185 at 102.73 s. The midpoint solver used 99 active-set passes in its first correction and 25 in its second. It converged and published the step. ASPECT attributed 99% of elapsed time to the coupled midpoint fault solve.

## Slip and damage

The right-hand 0.01 m/s edge reached a maximum interpolated x of 1.015432 m and ended at 1.008316 m. On the left the same threshold reached the first measured centre at x = 0.015625 m. Its crossing beyond that centre is spatially unresolved. From step 3134 onward every formed centre to the right of the nucleation centre (x = 0.609375 m) stayed below 0.1 m/s. At the final midpoint only left-hand strips 0 and 5 exceeded that threshold. These are instantaneous signed-rate measurements.

At the final midpoint strip 35 slipped at +7.63339 µm/s. Strip 36 stayed unformed at every accepted endpoint. The seed-connected phase contours at levels 0.01 and 0.05 stayed at x = 1.112175 m and 1.096323 m, both at y = 0.375 m. The phase bound ahead of the original 1.125 m seed tip stayed zero throughout this continuation.

**Figure.** The upper panel shows the signed midpoint slip rate on each formed strip, coloured across its actual accepted interval. The dashed line marks the seed tip and white above it marks unformed strips. The lower panel shows whole-step wall time from each timestep header to the next, or to exit for the last step. The dashed horizontal line gives the warm median.

```text
refactoring/phase-field-fault/example2/warm-release/completion/completion.png
refactoring/phase-field-fault/example2/warm-release/completion/observations-complete.csv
build-granite-pulse-front/stage3-warm-from-2583/launcher.stdout
build-granite-pulse-front/stage3-warm-from-2583/output/restart/01
```

Reproduce the output checks, complete observation table and figure from the worktree root.

```sh
OPENBLAS_NUM_THREADS=1 python3 -B refactoring/phase-field-fault/example2/warm-release/completion/check.py
```
