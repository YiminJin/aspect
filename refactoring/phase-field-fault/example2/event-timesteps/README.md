# Granite pulse timestep replay

**A proposal factor of 0.9 and a maximum slip fraction of 0.2 was the fastest tested combination in both windows.** At the production log-age budget of 0.1 it improved throughput by 2.08× on the 11.6781 µs interior replay and 1.49× on the 0.9003 µs late replay. It passed all five interpolated arrival tests with zero retries.

## Measured settings

All ten sequential private launches exited successfully in 57.30 wall minutes (1.91 allocated core-hours). The production run stayed stopped. The matched baseline reproduced every archived strip file and both phase shards byte for byte in each window. Throughput ranges are the two interior repetitions, run in baseline / safety / safety / baseline order. Other rows have one timing per setting and interval. Startup and failed-attempt times are means where repeated. The bracket column gives the largest absolute error allowed by the two arrival brackets.

| Window | Factor / slip / log age | Accepted / rejected | Startup / failed trials (s) | Throughput (µs/min) | Arrival error (µs), max estimate / bracket | Peak error / max slip increment error (%) | Max endpoint slip error (nm) / log-age error |
|---|---|---:|---:|---:|---:|---:|---:|
| Interior | 1 / 0.1 / 0.1 | 97 / 25 | 1.66 / 4.84 | 2.257–2.694 | 0.0000 / 0.155 | +0.0000 / +0.0000 | 0.000 / 0 |
| Interior | 0.9 / 0.1 / 0.1 | 93 / 0 | 1.72 / 0.00 | 2.809–2.928 | 0.0010 / 0.210 | -0.0038 / -0.0006 | 0.083 / 3.32e-05 |
| Interior | 0.9 / 0.2 / 0.1 | 51 / 0 | 3.53 / 0.00 | 5.159 | 0.0083 / 0.280 | -0.0164 / -0.0104 | 1.097 / 0.000403 |
| Interior | 1 / 0.2 / 0.1 | 54 / 37 | 3.73 / 74.17 | 3.247 | 0.0076 / 0.299 | -0.0179 / -0.0091 | 0.962 / 0.000348 |
| Late | 1 / 0.1 / 0.1 | 6 / 0 | 1.72 / 0.00 | 0.100 | 0.0000 / 0.149 | +0.0000 / +0.0000 | 0.000 / 0 |
| Late | 0.9 / 0.1 / 0.1 | 7 / 0 | 1.71 / 0.00 | 0.087 | 0.0002 / 0.157 | +0.0000 / +0.0006 | 0.004 / 1.7e-06 |
| Late | 0.9 / 0.2 / 0.1 | 4 / 0 | 1.74 / 0.00 | 0.149 | 0.0008 / 0.317 | +0.0000 / -0.0035 | 0.021 / 1.63e-05 |
| Late | 1 / 0.2 / 0.1 | 4 / 1 | 1.74 / 92.05 | 0.112 | 0.0008 / 0.332 | +0.0000 / -0.0036 | 0.021 / 1.66e-05 |

The 0.9 / 0.2 case took 51 accepted steps without a retry across the interior window. Median duration rose from 0.13293 µs in production to 0.23629 µs. The right-going 0.01 m/s front on strip 26 arrived 0.00463 µs later and the 0.1 m/s front on strip 23 arrived 0.00022 µs later. The two left-going errors were +0.00833 µs on strip 11 and +0.00387 µs on strip 14. On the late window, the strip 9 arrival shifted by −0.00076 µs. The largest possible error from the pairs of sampling brackets was 0.317 µs across all five arrivals, within the 1 µs tolerance.

The interior peak stayed on strip 22, at 0.763145 m/s and 99.895851 ms versus the archived 0.763271 m/s at 99.895825 ms. Strip 22 also had the largest slip increment, 8.24395 µm versus 8.24480 µm. At the common midpoint of 99.902573962 ms the signed strip-35 rate was +1.542098 µm/s versus +1.542124 µm/s. The largest stripwise endpoint slip discrepancy was 1.097 nm on strip 16 and the largest absolute difference in log age was 0.000403 on strip 15.

The late peak of 0.671897 m/s on strip 10 occurred in the inherited first interval at 100.038124 ms. The strip 9 arrival and cumulative slip also test the subsequent changed timesteps. Strip 10 accumulated 0.596729 µm versus 0.596750 µm in the archive. At the common midpoint of 100.038833628 ms the signed strip-35 rate was +3.005165 µm/s versus +3.005171 µm/s. The maximum endpoint slip and log-age differences were 0.021 nm and 0.0000163, both on strip 10. All 48 formation flags agreed at both endpoints (36 formed). Both seed-connected contours agreed at x = 1.112175271 m for phase 0.01 and x = 1.096323033 m for phase 0.05. The Bernstein bound on absolute phase ahead of x = 1.125 m was zero.

At slip fraction 0.1, the 0.9 proposal factor removed the 25 interior root cutbacks, and the two timed repetitions were faster than both production repetitions. In the six-step late control there were zero production cutbacks to avoid, and the smaller factor required a seventh global solve. Raising the slip fraction to 0.2 at factor 0.9 improved throughput by 1.80× and 1.71× against those matched 0.1-slip controls. Absolute log age limited 26 of 51 interior proposals and all four late proposals at the larger slip fraction. The retained 0.1 age limit still constrains the event.

The factor-1 comparison at slip fraction 0.2 distinguishes two costs. In the interior, 9 friction-bracket failures and 28 completed trials rejected on age added 74.17 s. Late, one completed trial exceeded the age budget on strip 28 (0.10394) and cost 92.05 s. Factor 0.9 avoided both classes of retry at the larger slip fraction. Its interior throughput was 1.92–2.29× the two individual production timings. The late speedup is a single matched measurement, with four accepted steps versus six. First tip advance needs its own accuracy comparison.

## Production cost

The last complete Stage 2 strip frame is step 2515 at 100.101511168 ms. I reconstructed every attempt from the three launcher logs covering the last 250 accepted intervals. Each retry was matched to the previous accepted field and its actual next-step proposal. The duplicate attempt at step 2424 ends during the first global iteration when the earlier launch stopped. Its later restart completed step 2424.

| Accepted steps | Accepted / rejected | Completed attempts per acceptance | Accepted Δt, min / P10 / median / P90 / max (µs) | Mean Δt (µs) | Accepted FGMRES solve time |
|---|---|---:|---|---:|---:|
| 2266–2515 | 250 / 56 | 1.224 | 0.04906 / 0.05648 / 0.10913 / 0.17353 / 0.19975 | 0.11380 | 25,517 s |
| 2114–2363, original cutoff | 250 / 49 | 1.196 | 0.05231 / 0.05990 / 0.11970 / 0.17353 / 0.19975 | 0.12084 | 21,650 s |

The overall count for the latest window is 307 starts (1.228 per acceptance) including the interrupted attempt. The effective uniform policy sets maximum slip to 0.1 Dc, maximum absolute logarithmic age change to 0.1, and the proposal safety factor to 1. Dc is 1 µm. All 250 accepted next-step material estimates were limited by slip, on strips 29 (167), 9 (49) and 8 (34). The largest completed increments were 0.099985 Dc and 0.092878 in absolute log age. The global ceiling is 1,250 µs.

All 56 rejected attempts failed the upper bound of the local stage-aged friction root, on strip 29 (39) or strip 8 (17). In every case the attempted duration equaled the previous raw local limit. The first Stage 2 trial inherited that duration from its checkpoint. All 56 retries accepted half the attempted duration on their next try. There were zero completed steps rejected by the slip or age acceptance test, zero independent global nonlinear failures and zero linear-solver failures. The generic nonlinear-convergence warning follows the specific friction exception. The earlier 250-step window had the same rejection mechanism on strips 29 (25) and 9 (24).

For a trial duration Δt, the growing strip solve caps its speed bracket at the smaller of the free-speed magnitude and the allowed slip divided by Δt. The time-stepping plugin supplies that same strip slip budget and separately checks the completed slip and age. On an accelerating strip, a proposal computed at the preceding rate can leave the next root beyond the cap. All 56 failures returned before any completed FGMRES solve. Their logged stress-transport portions sum to 0.973 s. The archived log has no wall timestamps for the entire failed attempts. The private replays below measure that elapsed time directly.

The 73-step Stage 1 launch from step 2423 gives ASPECT's separate wall timers. Of 8,220 s total, about 8,210 s went to coupled midpoint mechanics, 2.2 s to ten checkpoint writes and 0.144 s to 73 postprocessing calls. The late cost is dominated by repeatedly solving the global linear systems on the phase active set. A proposal change can affect time mainly through the number and cost of accepted advances.

## Checkpoints and measurement

The original right-hand arrivals are still present in the raw histories. Strip 31 crossed 0.01 m/s at 100.057260202 ms (step 2121) and strip 29 crossed 0.1 m/s at 100.065283253 ms (step 2205). The first accepted endpoint at or after the old 100.068 ms target is step 2228 at 100.068062539 ms. No intermediate checkpoint was retained between steps 1943 and 2423 on this trajectory. The archived run from the step-1943 restart to step 2228 took 6.71 wall hours for one baseline. The new tests use shorter reaches with first arrivals measured from the saved fields.

| Replay | Accepted parent → archived endpoint | Physical interval (ms) | Measured first crossings |
|---|---|---|---|
| Interior | 607 → 704 | 99.890961520–99.902639585 | Right 23 at 0.1 m/s and 26 at 0.01 m/s. Left 14 at 0.1 m/s and 11 at 0.01 m/s. |
| Late | 1943 → 1949 | 100.038049646–100.038949973 | Left 9 at 0.1 m/s. The later right-hand crossings follow this short window. |

The interior replay uses the original ordinary Release binary and generation 03. The late replay uses the Stage 1 binary with its strip-36 recorder and generation 02. Each case starts from its own private checkpoint directory. The parent endpoint clocks and all 48 strip rows are checked against the archive. The checkpoint already contains a pending first duration of 0.151235 µs (interior) or 0.148037 µs (late). Every setting starts by attempting that stored duration. Its own proposal factor first influences the following proposal.

The effective parameter comparison covers every declared value. It permits the physical end time and the two controls under test. The friction iteration remains safeguarded Newton, the mesh has 738 cells, and each case uses the original tolerances, observer and eight-step checkpoint cadence. Both MPI ranks run with one thread, pinned to Linux CPUs 0 and 1 on separate physical cores. All launches run sequentially. The timing comparison uses newly timed baselines. Throughput is physical µs advanced per wall minute from entry to the first attempt to process exit, including retries, output and the terminal checkpoint. The startup column covers launch through entry to that attempt.

Arrival times interpolate signed positive rates between accepted interval midpoints. The arrival error bounds use the outer differences of the candidate and archived brackets. Peak rate and largest stripwise slip increment use the whole physical interval. The endpoint slip and age comparisons include all 48 IDs. The signed strip-35 rates are compared at the latest common midpoint clock by interpolation. The contour check reconstructs both seed-connected forward contours from the two native Bernstein phase shards and bounds absolute phase ahead of the original tip.

## Reproduction and files

Run these commands from the worktree root with the saved production inputs and binaries. Each replay creates a new case directory and refuses to replace an existing one. The offline commands regenerate the measurements and figure from completed jobs.

```sh
D=refactoring/phase-field-fault/example2/event-timesteps
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/granite-event-plots
python3 "$D/attempts.py"
python3 "$D/replay.py" interior baseline 1 0.1
python3 "$D/replay.py" interior safety 0.9 0.1
python3 "$D/replay.py" interior safety-repeat 0.9 0.1
python3 "$D/replay.py" interior baseline-repeat 1 0.1
python3 "$D/replay.py" late baseline 1 0.1
python3 "$D/replay.py" late safety 0.9 0.1
python3 "$D/replay.py" interior slip 0.9 0.2
python3 "$D/replay.py" late slip 0.9 0.2
python3 "$D/replay.py" interior slip1 1 0.2
python3 "$D/replay.py" late slip1 1 0.2
python3 "$D/compare.py"
```

Figure caption. Signed slip rate at right-going strips 26 and 23 is plotted against physical time relative to each archived first arrival. The dotted horizontal lines are 10 and 100 mm/s. The bar chart shows physical µs advanced per wall minute divided by the mean production-setting throughput on the same interval. Dots show individual timed launches. The legend gives proposal factor and slip fraction. The log-age budget was 0.1 throughout.

```text
refactoring/phase-field-fault/example2/event-timesteps/granite-event-timesteps.png
refactoring/phase-field-fault/example2/event-timesteps/measurements.csv
refactoring/phase-field-fault/example2/event-timesteps/arrivals.csv
refactoring/phase-field-fault/example2/event-timesteps/production-attempts.csv
build-granite-event-timesteps/
```

Each private case retains its effective parameters, solver log, monotonic attempt timestamps, exit status, strip histories and phase shards. The ordinary binary SHA-256 starts with ad534121667ed072, the late recorder with c5039506296112cc and the shared strip observer with eadb9bcc9116c32d. The compressed checkpoint state hashes start with 0f6203dc771e2f96 (607) and b994572095b6fb32 (1943).

## Recommended survey change

Apply the following under `Time stepping / Fault RSF` for this part of the interior pulse.

```text
set Proposal safety factor = 0.9
set Maximum slip fraction = 0.2
set Maximum logarithmic state change = 0.1
```

Measured throughput speedup over production was 2.08× on 99.890961520–99.902639585 ms and 1.49× on 100.038049646–100.038949973 ms.
