# Granite Example 2 installed warm solver and rank comparison

## Release and simulation

Solver commit `b155f2fa81118e5f545e6e8165976410a0b0efc7` was built from a clean checkout. The installed executable SHA-256 is `7a1eeb919ddfd3b3fa3cfbd6696778812037858591cdd61ffc0741a560aaa5e7`. The 8-column compact history plugin rebuilt against that installation has SHA-256 `f24701a3eced741aa09da964b7c252f44ae06475eb1a308b2e95f6da1a4eae57`. The installed Release executable passed all 3,403 assertions in 79 unit tests. The growing-fault regression passed in 14.19 s. Independent Example 1 work stayed outside the solver commit.

The production input enables the optimization with

```text
subsection Solver parameters
  set Reuse growing fault free phase coefficients = true
end
```

The ordinary timestep driver calls the growing midpoint solve, which passes the preceding accepted local set of free phase rows to the distributed Krylov obstacle solver on the first physical correction. Each rank saves only its own free row identifiers. The solver checks the bounds, residuals and signs on the current stage, and can release or block any eligible row. The simulator promotes a candidate at the timestep manager's acceptance and clears the hint when it sets up DoFs. The material owns the accepted physical history. The working set lives in memory and starts empty at restart. The private rejection plugin supplies one timestep-manager reaction in the rollback replay.

```text
include/aspect/simulator/solver/midpoint_fault.h
source/simulator/solver/midpoint_fault.cc
source/simulator/solver/midpoint_krylov.cc
source/simulator/core.cc
```

## Reproduction

Run from the worktree root. The recorded build used GCC 12.4, deal.II 9.6 and Open MPI 5.0.6. The first configure with the host's default compiler failed at link time. The following configuration produced the tested installation.

```sh
w=$PWD/build-granite-warm-release
d=$PWD/refactoring/phase-field-fault/example2/warm-release
git clone --local --no-hardlinks . "$w/source"
git -C "$w/source" checkout --detach b155f2fa81118e5f545e6e8165976410a0b0efc7
cmake -S "$w/source" -B "$w/release-gcc12" -DCMAKE_BUILD_TYPE=Release \
  -DDEAL_II_DIR=/opt/dealii/9.6-local -DCMAKE_CXX_COMPILER=/opt/gcc/12.4.0/bin/g++ \
  -DCMAKE_C_COMPILER=/opt/gcc/12.4.0/bin/gcc -DCMAKE_CXX_STANDARD_LIBRARIES=/opt/openmpi/5.0.6/lib/libmpi.so \
  -DCMAKE_INSTALL_PREFIX="$w/install" -DASPECT_INSTALL_EXAMPLES=OFF
cmake --build "$w/release-gcc12" -j4
cmake --install "$w/release-gcc12"
export PATH=/opt/openmpi/5.0.6/bin:$PATH LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib
export OMP_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cmake -S "$d/../example2-granite-lagged/plugins/compact_history" -B "$w/observer" \
  -DAspect_DIR="$w/install/lib/cmake/Aspect" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=/opt/gcc/12.4.0/bin/g++
cmake --build "$w/observer" -j2
cmake -S "$d/rejection-test" -B "$w/reject" -DAspect_DIR="$w/install/lib/cmake/Aspect" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=/opt/gcc/12.4.0/bin/g++
cmake --build "$w/reject" -j2
(cd "$w/release-gcc12/unit_tests" && "$w/install/bin/aspect-release" --test)
ctest --test-dir "$w/release-gcc12" --output-on-failure -R '^growing_fault$'
for label in warm four default rollback; do
  python3 -B "$d/continue.py" prepare "$label" && python3 -B "$d/continue.py" run "$label" && python3 -B "$d/verify.py" "$label"
done
```

Prepare expects a fresh destination. To inspect the recorded runs, use only the verify command in the loop. Each directory contains the input, checkpoint hashes, effective parameter tree, launcher output, monotonic event times and acceptance observations. The seven warm steps in each timed replay follow the same cold step, use the same publications and include the final checkpoint and exit. The launcher uses CPU-only MPI communication. One preliminary private cold start under automatic accelerator selection was stopped after profiling showed CPU buffer checks entering the CUDA driver in MPI reductions. Its log remains under `build-granite-warm-release/warm-cuda-diagnostic`. The timed configurations use the same CPU backend and one thread per MPI rank, pinned to physical cores (Linux CPUs 0, 1 and additionally 3, 6).

The stock comparisons use all 48 formed flags, strip mid-interval rates, endpoint slip, age, angle and the endpoint Bernstein coefficients on matching cell geometry. A missing all-zero compact phase patch contributes nine zero coefficients. Both connected contours and the phase bound beyond the seed are compared at the endpoints. The clock allowance is 1e−15 s, the absolute floors are 1e−11 SI for rate, slip, age and contour position, 1e−9 for phase and 1e−7 rad for angle, with 1e−7 relative field allowance. Mechanics, projected phase and maximum true relative linear residual must meet the production tolerances of 1e−12, 1e−7 and 8e−13, respectively. The endpoint bound and healing allowance is 128 machine epsilons. The rollback comparison uses the saved independent cold control on the shortened schedule.

## Matched timing and fields

Both replays started from generation 03, accepted parent 2567 at 100.112931655692 ms. First-correction pass counts through step 2575 were 127, 3, 1, 1, 1, 1, 1, 1 on both layouts. Step 2569 released the two additional coefficients found in the earlier owner traces. All eight midpoint and endpoint clocks agreed exactly with stock. Both contours, ahead-of-seed phase and all formation flags also agreed exactly. There were zero retries or cold fallbacks.

| Measurement | 2 MPI ranks | 4 MPI ranks |
|---|---:|---:|
| Step 2568, cold (s) | 97.07 | 68.86 |
| Median, steps 2569–2575 (s) | 3.878 | 2.502 |
| Mean, steps 2569–2575 (s) | 4.075 | 2.638 |
| Whole steps 2568–2575 including cold start, checkpoint and exit (s) | 125.60 | 87.33 |
| Launch through exit (s) | 129.14 | 89.06 |
| Maximum absolute strip-rate difference (m/s) | 1.27e−14 | 1.45e−14 |
| Maximum absolute slip difference (m) | 1.36e−20 | 6.78e−21 |
| Maximum absolute state-age difference (s) | 2.78e−17 | 5.56e−17 |
| Maximum absolute native phase difference | 1.91e−14 | 2.69e−14 |
| Maximum true relative linear residual | 1.61e−13 | 5.74e−13 |
| Maximum healing | 0 | 0 |

Doubling the ranks gave 1.55× median warm-step speedup, or 35.5% less time per warm step. The four-rank mean also cleared 3 s. The comparison uses seven paired warm steps from one sequential run per configuration. All time measurements use a monotonic clock in the launcher, timestep header to next header or final exit. The last step includes the scheduled checkpoint. The full per-attempt durations and field differences are in

```text
build-granite-warm-release/warm/verification.json
build-granite-warm-release/four/verification.json
```

Omitting the new parameter produced 127 and 129 first-correction passes, with zero field and clock differences from stock. The private manager rejected step 2569 after its first correction. The rejected attempt and its half-duration retry each took three passes. The following step took one. The accepted retry and its successor matched the cold control, with maximum absolute rate and phase differences of 1.89e−15 m/s and 8.22e−15. This exercises acceptance-time promotion in the installed executable. The earlier deliberate wrong-row probe exercised the same blocking search and recovered the stock solution. Its owner-level traces and the attempt-aware qualification reader are retained here.

```text
refactoring/phase-field-fault/example2/active-set-followup/README.md
refactoring/phase-field-fault/example2/active-set-replay/analyze.py
refactoring/phase-field-fault/example2/active-set-replay/attempt_history.py
build-granite-warm-release/rollback/verification.json
build-granite-warm-release/default/verification.json
```

## Production continuation

The old production restart pointer selected generation 02. It contained the mesh, cell data, serialized simulator and metadata for pending step 2584 at 100.117595997078 ms. The accepted parent strip frame was step 2583 at 100.117333933224 ms. All five generation files were copied and SHA-256 checked; the four-rank simulator successfully loaded the copy. The full effective parameter tree matched the archive with the new parameter enabled and the rebuilt observer selected. It uses 738 cells, 48 strips, safeguarded Newton friction, 0.9 proposal safety, 0.2 maximum slip fraction, 0.1 maximum absolute logarithmic state change, checkpoints every eight steps and on termination, and the original 100.30 ms endpoint.

The production service is `granite-warm-from-2583.service`, invocation `cf5ec9e1fd7c49708d8e52740689a440`. The service supervisor PID at launch was 13800 and the MPI launcher PID was 13801. The commands used from the worktree root were

```sh
d=$PWD/refactoring/phase-field-fault/example2/warm-release
python3 -B "$d/continue.py" prepare production --ranks 4
systemd-run --user --unit=granite-warm-from-2583 --working-directory="$PWD" \
  --setenv=LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib --setenv=OMP_NUM_THREADS=1 \
  --setenv=OPENBLAS_NUM_THREADS=1 --setenv=MKL_NUM_THREADS=1 --setenv=DEAL_II_NUM_THREADS=1 \
  --setenv=PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 -B "$d/continue.py" run production
```

The continuation appends one row per accepted output with midpoint threshold crossings and signed strip-35 rate, endpoint strip-36 formation, both sampled seed-connected phase contours and the coefficient bound ahead of the seed. Front crossings use linear interpolation of signed rates between adjacent formed strip centres. If the outermost above-threshold strip has no formed neighbour beyond it, the reported edge is its last resolved centre. Empty threshold coordinates mean the threshold is absent among formed strips.

```text
build-granite-pulse-front/stage3-warm-from-2583/output
build-granite-pulse-front/stage3-warm-from-2583/output/parameters.prm
build-granite-pulse-front/stage3-warm-from-2583/identities.json
build-granite-pulse-front/stage3-warm-from-2583/observations.csv
build-granite-pulse-front/stage3-warm-from-2583/events.csv
```

Step 2584 restarted cold and took 128 first-correction passes in a 70.88 s whole step. Step 2585 used its accepted predecessor's hint, took two first-correction passes and finished in 2.68 s. Step 2586 also took two first-correction passes and finished in 4.10 s. The first new regular checkpoint contains accepted step 2591 at 100.119218084 ms, with step 2592 pending. Ordinary production steps can take longer as active sets change.

**Figure.** The left panel compares whole-step wall time over the same seven accepted warm steps. The right panel shows signed midpoint slip rates on formed strips at 100.119112125 ms, with both slip-rate thresholds and the original seed tip. At that midpoint the outer 0.01 m/s crossings were at 0.175345 m (left) and 1.007891 m (right), and the 0.1 m/s crossings were at 0.236666 and 0.979141 m. Strip 35 was slipping at +4.53659e−6 m/s. At the endpoint, strip 36 was unformed. The seed-connected phase levels 0.01 and 0.05 were at x = 1.112175 and 1.096323 m respectively, both at y = 0.375 m. Phase ahead of the 1.125 m seed tip was zero in the compact Bernstein data.

```text
refactoring/phase-field-fault/example2/warm-release/release-comparison.png
```

```sh
OPENBLAS_NUM_THREADS=1 python3 -B refactoring/phase-field-fault/example2/warm-release/plot.py 2591
```

At the handoff check the service had accepted step 2609 at 100.122336021 ms with zero retries or cold fallbacks. The first 25 completed production warm steps had a 3.52 s median. This is a later physical interval than the paired rank comparison. The latest verified checkpoint then contained accepted step 2607 with 2608 pending.
