# Granite warm active-set replay through step 2583

The 16 accepted steps took **178.32 s including the cold start**. Step 2568 took 114.10 s, and the following 15 steps took 64.22 s. This measures the first timestep header through the last checkpoint and MPI exit. Including launch and restart loading gives **182.37 s**. The unmodified archive supplied stock fields at all 16 physical midpoints and endpoints. Its strip-publication timestamps span 1,860.52 s over the same intervals, about 10.4 times the measured warm whole-step total. That historical comparison uses file timestamps from a separate launch. It includes checkpoint work after step 2567 and ends at the strip publication for step 2583.

The first previously free coefficient to hit a bound was **coupled row 10625 at step 2582**, in the second physical correction. The preceding accepted step’s first correction had left that row free. All 16 first corrections retained every predicted row. The free set grew from 126 to 128 on step 2569 by releasing 10624 and 10822. It then stayed at 128, including row 10625 in the first corrections at both 2582 and 2583.

The owner trace identifies the natural hit on rank 1, pass 1 of the second correction. The candidate coefficient was 0.712542991400747, below its irreversibility lower bound of 0.712542996116137. The feasible line search reached the bound at fraction 0.281839423. The value uniquely matches local Bernstein coefficient 5 on the cell starting at (0.90625, 0.34375) m. The stock coefficient is exactly identical at steps 2581 and 2582 and increases again at 2583.

## Deliberately wrong prediction

The stock tip table identifies phase row 5247 of cell 57_2:22, or coupled row **12357** after the 7,110 velocity and pressure rows. At step 2569 its parent and stock stage coefficients were both zero, and its stock physical residual at the lower bound was +3.53726433 J/m. This is a movable row with stage bounds [0, 0.5]. I added it to the 126 predicted free rows solely for the first correction of this step. Its unconstrained candidate was -0.000211097918385. The ordinary search blocked it on pass 1 at zero step fraction. Its final value was exactly zero and the mass-scaled linear multiplier was +0.54332382234. The solver then released the same two newly free rows as stock. In four passes it recovered the same 128 terminal free IDs. The unchanged first-correction tests gave zero bound and wrong-sign violations, a final free-row relative residual of 1.49e−14, and a maximum checked relative residual of 1.56e−13 against 8e−13.

The injected run continued through 2583 so its owner trace could also identify the side of the natural hit at 2582. It matched stock at all 16 recorded physical clocks and reproduced the original long run’s terminal first-correction free IDs throughout.

## Rejected trial and independent cold control

| Step / attempt | Outcome | Duration (µs) | Hint source | Rows supplied → terminal | First passes | Whole attempt (s) |
|---|---|---:|---|---:|---:|---:|
| 2568 / 1 | accepted | 0.258342826 | Cold startup | 0 → 126 | 127 | 116.68 |
| 2569 / 1 | rejected | 0.260746808 | 2568 / 1 | 126 → 128 | 3 | 6.22 |
| 2569 / 2 | accepted | 0.130373404 | 2568 / 1 | 126 → 128 | 3 | 6.01 |
| 2570 / 1 | accepted | 0.249013202 | 2569 / 2 | 128 → 128 | 1 | 4.25 |

The rejected trial’s 128-row trial hint included **10624 and 10822**. The retry actually initialized all 126 rows committed by step 2568, with both rejected additions absent. It rediscovered those two rows and committed its own 128-row hint only after acceptance. The following step used that second attempt’s committed set. The rejection occurred on the normal timestep-manager rollback path after convergence, with no post-accept signal or accepted strip frame for the rejected candidate.

The cold control accepted 2568, 2569 and 2570 without a rejected trial and used the identical full-precision accepted durations. At the retry and the following step the cold and warm runs agreed on all terminal free IDs, formation flags and signed-rate fronts within the stated field budgets.

## Field and solver checks

| Comparison | Rate (m/s) | Slip (m) | Age (s) | Native phase | Midpoint / endpoint clock (s) |
|---|---:|---:|---:|---:|---:|
| Long replay, 2568–2583 | 1.27e-14 | 2.03e-20 | 4.16e-17 | 4.26e-14 | 0 / 0 |
| Injected row, 2569 | 7.49e-16 | 0 | 5.42e-20 | 2.22e-16 | 0 / 0 |
| Accepted retry, 2569 | 8.6e-16 | 0 | 0 | 0 | 0 / 0 |
| Following step, 2570 | 1.89e-15 | 0 | 1.73e-18 | 8.22e-15 | 0 / 0 |

All 48 strip identities and formation flags matched. The two seed-connected phase front positions and the phase ahead of the seed agreed at the compared endpoints. Phase healing was 0. The maximum published coefficient excursion outside [0, 1] was 3.47e-18, within the original 128-machine-epsilon endpoint allowance. Over all four runs, including the rejected candidate, the maximum stage bound violation and wrong-sign multiplier were 0 and 0. The largest final free-row relative residual was 2.15e-13 and the largest checked true relative residual was 2.33e-13, both below 8e−13. No nonlinear fallback occurred in these trials.

## Method

All runs resumed a private copy of generation 03 after step 2567, at accepted time 0.10011293165569192 s. The restart already contains the proposal for step 2568. All runs used two ranks on Linux CPUs 0 and 1, one thread per rank, 738 cells and 48 strips. Proposal safety was 0.9, the maximum slip fraction was 0.2 and the maximum absolute log-state change was 0.1. The code and output frequency match the preceding qualification. The production case remains stopped after 2583.

The 16-step timing used the original warm replay executable (SHA-256 `87745f9ec7f63b6b72b926d3ef0a5fe280ce7059d90f0dea11b7a0b0a2ec0d27`) built from the granite recorder revision `5cff4b41938c872ccde6847f114936d995f81c43`. A separately linked probe executable traces each attempt on each MPI owner. It records the accepted hint actually supplied on entry, the rows actually initialized free, the resulting trial free set, the timestep manager’s test rejection, and the committed set inside the simulator’s post-accept signal. The bound probe adds one eligible row to the first working-set guess at step 2569. The ordinary global blocking search determines the crossing, the bound and the winning row. The reject probe returns the normal `repeat_step` manager reaction once, after a converged candidate has produced its first-correction hint. Its retry uses half the proposed duration. The cold control starts from the same checkpoint and takes the accepted durations directly, once per step. It reads both durations from the warm retry log at full precision.

The original three-step qualification’s 24 timing rows reproduce exactly with the revised reader. The analysis keys all solver events by step and attempt. It advances the parent only on acceptance. The rejected trial consumes wall time and has its own diagnostics, but contributes no accepted field frame. Stored strip rates are compared at the physical midpoint and slip, age, angle and native Bernstein coefficients at the endpoint. Cell origin, extent and local coefficient identify the phase data. Compact output omits exactly zero patches. The checks include all 6,642 coefficients, both seed-connected phase contours, phase ahead of the seed, both 0.01 m/s slip-rate fronts and the 18 physical residual rows in the first intact strip. The nonlinear and linear solver gates, active-bound sign checks and irreversibility checks are the original ones. The clock budget is 1e−15 s. The absolute floors are 1e−11 SI for rates, slip, state age and front distance, 1e−9 for phase, 1e−7 rad for angle and 1e−8 J/m for the physical tip residual, plus 1e−7 relative for physical fields. Flags and identities are checked exactly.

## Reproduce

From the worktree root, set `GRANITE_FOLLOWUP_DIR` to a fresh worktree-relative directory to preserve the measured raw runs. The probe build uses the preceding private replay build and relinks the two modified compilation units with its Release flags. Each launcher copies the checkpoint and inputs into its own directory. Run the cold control after the warm retry so it can read the accepted durations.

```sh
d=refactoring/phase-field-fault/example2/active-set-followup
python3 "$d/run.py" warm-long
python3 -B "$d/build_probes.py"
python3 "$d/run.py" warm-retry warm-block cold-control
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B "$d/qualify.py"
```

The saved parent and the existing private build are here.

```text
build-granite-pulse-front/stage2-from-2511/output/restart/03
build-granite-active-set
```

The per-attempt table includes rejected work and linear and nonlinear checks. The field table gives maximum absolute differences at each compared clock. The identity file preserves the actual rank-unioned inputs, terminal sets, block events and publications for the probes. For the original long run the previous accepted free set and the enabled switch identify the predicted rows. The separately instrumented probe logs the actual initialization. All raw solver logs, per-rank traces, input parameters and endpoints are in the private build directory.

```text
build-granite-active-set-followup
refactoring/phase-field-fault/example2/active-set-followup/attempts.csv
refactoring/phase-field-fault/example2/active-set-followup/fields.csv
refactoring/phase-field-fault/example2/active-set-followup/hints.json
refactoring/phase-field-fault/example2/active-set-followup/summary.json
refactoring/phase-field-fault/example2/active-set-followup/probes.patch
refactoring/phase-field-fault/example2/active-set-followup/qualification.png
```

**Figure.** Left, cumulative wall time for the 16 granite steps including cold startup. The archived stock curve uses elapsed time between strip-file writes (¹). Right, the signed warm-minus-cold midpoint slip-rate difference on all 48 strips for the accepted retry and the following accepted step, both at the cold control’s physical clocks.
