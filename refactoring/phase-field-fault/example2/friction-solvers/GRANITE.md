# Two local friction algorithms on the 48-strip granite specimen

The matched experiment ships the unchanged 760c4bbd3 survey input from the author's 25 ms run (SHA-256 `f0e2464465da394e04ed45542ef4411cbc8ddff223fc428b9cdc04d685f71de2`). All cases retain the initial prestress, steady wall drive, 738-cell mesh, 48 strips, distributed Krylov solve, global Newton tolerance of 1e−12, slip/age budgets, and startup AMR with its normal retry behavior. The compact rank-zero strip CSV also records the accepted age and angle. The two rank-local phase files and the visualization schedule are unchanged.

A timestep function caps the first four steps at 7.5 µs, then releases to the chosen ceiling. The existing 91% maximum step growth and fault timestep controller remain active. The function also requests 24.75 ms as a common endpoint for DG stress comparison, since the reference has no visualization at 25 ms. The rate comparisons interpolate dense reference rates in *midpoint* time; accumulated slip, age and phase use accepted endpoints. Age in the archive is independently reconstructed by exact full-step aging from each archived signed rate. The compact reference does not record constitutive age directly.

## Spatial solver provenance

The retained 25 ms run used a comparison executable with the distributed Krylov true-residual acceptance at 1e−11, while its inner Krylov solver targeted 1.6e−13. The tracked core checks the true residual against 8e−13. A fresh test with the installed stock executable reproduced all four startup frames within 5.81e−20 m/s over 48 rates and 4.40e−25 m over 48 slips. It also accepted the next 14.325 µs step. At the following 27.36075 µs attempt, restoring continuity returned a lifted free-row residual of 1.06701e−12. The solver repeated timestep 6 nine times, exhausting retries from the 44.325 µs parent. No local friction evaluation occurred on those failed attempts. This is a pre-existing spatial linear-solver acceptance issue. For matched comparisons, relink the current code with the retained 1e−11 spatial source. The inner target and all nonlinear tolerances stay identical to the archive.

## Replay from the worktree root

The comparison binary is the current compiled friction solver with the same spatial residual test as the archived run. The additionally instrumented compact observer uses the accepted law history already available to the ordinary postprocessor. Run each command from the worktree root, from fresh run destinations. The runner reads the packaged frozen .prm. Only the analysis of the dense reference needs the archived output directory under Documents; pass another copy with `qualification.py --archive PATH`. Override the two-rank launcher with `--launcher "ibrun -n 2"` on Stampede3 and use a same-build observer. Each continuation reads a copy of the checkpoint in its own fresh directory.

```sh
R=refactoring/phase-field-fault/example2/friction-solvers
W=build-growing-friction/granite
python3 "$R/archive_krylov.py" build-6b/release build-growing-friction/archive-krylov
python3 "$R/granite.py" build-observer
python3 "$R/granite.py" run --name newton-1250 --method newton --cap-ms 1.25
python3 "$R/granite.py" run --name lagged-1250 --method lagged --cap-ms 1.25
python3 "$R/granite.py" run --name newton-625 --method newton --cap-ms .625
python3 "$R/granite.py" run --name lagged-625 --method lagged --cap-ms .625
OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/granite-friction-mpl python3 "$R/qualification.py" "$W"
```

To reproduce the original, failing spatial control, pass `--binary build-growing-friction/aspect-release` to a fresh Newton 1.25 ms case. The measured run is retained in `build-growing-friction/granite/newton-1250-stock`.

## What is measured

The 7.5 µs reference contains 3,334 accepted physical intervals. The last one is 2.5 µs. Its fastest strip is 19 at x = 0.609375 m. Strip 35 at x = 1.109375 m is immediately behind the original 1.125 m tip. At the last reference midpoint, 24.99875 ms, their signed rates were 2.56472830 and 1.02311930 µm/s. The comparison runs end with a 0.25 ms interval (last midpoint 24.875 ms). The reported errors compare these intervals to the reference at their *own* midpoint. Near the beginning, where the excess over 1 µm/s is less than 0.0001 µm/s, the absolute pilot tolerance is 0.000001 µm/s. Elsewhere it is 1% of that excess.

After the four 7.5 µs startup intervals, the common timestep growth sequence in µs was 14.325, 27.36075, 52.259032, 99.814752, 190.646176 and 364.134197. With the 0.625 ms ceiling, the run then accepted 38 full intervals, one 221.460092 µs interval and the final 250 µs interval. With the 1.25 ms ceiling it took one 695.496316 µs interval, 18 full intervals, one 775.963776 µs interval and the final 250 µs interval. `accepted_steps.csv` gives their order and full precision.

One nonlinear correction counts a positive `Midpoint iteration` number. A Krylov total sums the iteration counts printed for completed distributed spatial solves. Local evaluations include residual and Jacobian assembly, direction scoring and accepted publication. A lagged refresh holds the newly computed age fixed for one local solve. These counters are already replicated; only rank zero reports them. Wall time covers the MPI launch, output and checkpoints. The laptop also ran other two-rank checks on disjoint cores during some timings. The total work counts allow comparisons independently of that variation.

| Ceiling (ms) | Local method | Accepted steps | Local evaluations / refreshes | Global corrections / FGMRES iterations | Wall (s) | Wall (s per simulated ms) | Largest strip-35 absolute error (µm/s) | Largest error relative to the reference excess* |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0.625 | safeguarded Newton | 50 | 26,518 / 0 | 54 / 115,973 | 436.37 | 17.45 | 0.000002235 | 0.1543% |
| 0.625 | lagged state | 50 | 84,928 / 21,675 | 54 / 115,085 | 221.46 | 8.86 | 0.000002235 | 0.1543% |
| 1.25 | safeguarded Newton | 31 | 16,315 / 0 | 35 / 71,854 | 360.26 | 14.41 | 0.000008393 | 0.3061% |
| 1.25 | lagged state | 31 | 56,281 / 14,850 | 35 / 71,786 | 248.50 | 9.94 | 0.000008393 | 0.3061% |

\* The stated absolute floor applies at startup. All four runs had zero retries and zero local fallbacks. Newton and lagged state agreed on every accepted interval at each ceiling. Across both ceilings and all 48 strips, the largest differences between methods were 6.86e−19 m/s in signed speed, 8.89e−21 m in slip and 8.55e−15 s in age. The angles, measured front positions and area-mean shear stress were identical between methods at the written precision.

Common *endpoint* comparisons with the dense reference cover initialization, all four startup steps, 24.75 ms and 25 ms. The largest endpoint slip errors across the strips were 1.43e−12 and 4.06e−12 m, and age errors were 1.44e−6 and 4.14e−6 s, in order of increasing ceiling. Mean DG shear stress at 24.75 ms differed by +0.061 and +0.175 Pa from the reference value 53,378,929.59 Pa. Both contours remained at their reference positions with zero phase ahead of the original seed on every accepted step. All four covered the 25 ms near-tip signal to the stated 1% target.

**Figure.** `granite-qualification.png` shows the near-tip response above the initial speed and the midpoint-matched error below it. `accepted_steps.csv` gives the step clocks and plotted rates; `final_strips.csv` gives all 48 signed speeds, slips and ages at the last output. `qualification.json` records maxima and costs.

## Continuation from the common 50 ms parent

The Newton 1.25 ms solution advanced from 25 to 50 ms in 21 accepted intervals (0.4775–1.25 ms), 22 global corrections and 86.47 s on two MPI ranks, with no retries. At the final midpoint 49.4447625 ms, strip 19 reached 6.89355 µm/s and strip 35 reached 1.03417 µm/s. Their largest accumulated slip and the near-tip slip were 0.15133 and 0.05106 slip distances. The two connected fronts remained at x = 1.11217527 and 1.09632303 m, with zero phase ahead of the seed. The checkpoint contains all accepted physical history at step 52 and the pending next interval, ending at 51.25 ms. The SHA-256 of the shipped archive is `c43a37da37496ff393307075821cdfb5e6d91452a2e6006e1ecc6e24c7bbc020`.

```sh
R=refactoring/phase-field-fault/example2/friction-solvers
W=build-growing-friction/granite
# In a fresh workspace, restore only the preserved generation.
mkdir -p "$W/restored"
tar -xzf "$R/parent-50ms.tar.gz" -C "$W/restored"
python3 "$R/granite.py" run --name accelerating-newton --method newton --cap-ms 1.25 --end-ms 100 --end-step 207 --restart "$W/restored/parent-50"
python3 "$R/granite.py" run --name accelerating-lagged --method lagged --cap-ms 1.25 --end-ms 100 --end-step 207 --restart "$W/restored/parent-50"
OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/granite-friction-mpl python3 "$R/window.py" "$W" restored/parent-50 accelerating-newton accelerating-lagged --last-step 207 --write "$R/acceleration.json" --steps "$R/acceleration_steps.csv" --plot "$R/granite-acceleration.png"
```

For the 4 × 4-step timing comparison, use the same parent and physical cores for every call. The sequence below alternates which algorithm runs first in each pair. Pass the launcher's options as one argument. For the research laptop the selected cores were P-cores L0 and L1.

```sh
launcher='/opt/openmpi/5.0.6/bin/mpiexec -n 2 --map-by PE-LIST=0,1:ORDERED --bind-to core --display bind'
for run in newton-a lagged-a lagged-b newton-b; do
  python3 "$R/granite.py" run --name "timing-$run" --method "${run%-*}" --cap-ms 1.25 --end-ms 55 --restart "$W/restored/parent-50" --launcher "$launcher" || exit 1
done
OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/granite-friction-mpl python3 "$R/window.py" "$W" restored/parent-50 timing-newton-a timing-lagged-a timing-lagged-b timing-newton-b --write "$R/crossover.json"
```

The repeated 50–55 ms timings in invocation order were 20.471, 18.910, 18.928 and 18.785 s. Newton averaged 19.628 s (18.785–20.471 s); lagged state averaged 18.919 s (18.910–18.928 s). The faster algorithm changed with run order. Each replay had five global corrections, four accepted 1.25 ms steps, zero retries and zero local fallbacks. Newton used 2,327 evaluations and 8,677 Krylov iterations; lagged state used 10,653 evaluations, 2,771 refreshes and 8,764 Krylov iterations. The maximum rate difference between methods was 1.40e−18 m/s.

**Example 2 choice.** Select safeguarded Newton. At comparable physical accuracy it consistently requires fewer local evaluations, including fivefold fewer in the accelerating specimen. The smooth-run wall times favored lagged state under different concurrent workloads. The focused timing advantage of 0.71 s on average changed sign in reversed order and lies within the Newton repeat spread of 1.69 s. The longer common interval favored Newton by 1.4%. These measurements give no consistent end-to-end wall advantage to offset the cost of the lagged refreshes.

Both algorithms took the same 155 intervals from 50 ms through accepted step 207, at 99.8193623411385 ms (the two endpoint clocks differ by 1.1e−16 s). The largest rate rose on every accepted midpoint. Strip 19 reached 53.58325514 **mm/s** and 7.68021 slip distances. Strip 35 reached 1.22989165 **µm/s** and 0.103634 slip distances. The observed maximum was still rising when this measurement ended. All 36 original formed strips retained their status, the two fronts remained at the original positions and phase ahead of the seed remained zero.

| 50–99.819362 ms | Newton | Lagged state |
|---|---:|---:|
| Local evaluations / refreshes / fallbacks | 97,057 / 0 / 0 | 497,457 / 131,628 / 0 |
| Global corrections / Krylov iterations | 165 / 479,094 | 165 / 479,453 |
| Admissible-root retries | 122 | 122 |
| Launch to common accepted output (s) | 877.56 | 890.32 |
| Wall seconds per simulated ms | 17.61 | 17.87 |

Step 85 first tried the 1.25 ms interval ending at 91.25 ms. Strip 6 had negative residual at the allowed upper speed, with trial free rate 0.278228 m/s and mobility 5.0057e−9 m/(Pa s). A 0.625 ms retry passed from the same parent. Strip 19 subsequently set the timestep limit through its accepted slip, with the shortest accepted interval 0.958562 µs. The largest paired differences over 155 intervals were 2.75e−13 m/s in signed speed, 8.09e−18 m in endpoint slip and 5.57e−14 s in accepted age. The duration used in the slip-increment cross-check is the accepted ASPECT timestep, since subtracting two 0.1 s clocks can lose about 7e−18 s, several parts in 1e12 of a microsecond interval. The absolute slip check stays at 2e−19 m.

**Figure.** `granite-acceleration.png` plots the fastest strip on a logarithmic speed axis above the near-tip rate on a linear axis. At the common endpoint, 99.819362 ms, the interior was still accelerating and arrest had not been observed. Each symbol is placed at its actual midpoint; `acceleration_steps.csv` contains the source values.

The long launches requested 100 ms and were stopped locally after each wrote generation 03 (accepted step 207). That generation is restartable and contains the pending step 208 ending at 99.8211931942 ms. Prefix wall times come from creation of the fresh input through publication of the step-207 strip table. The 0.181 ms left to 100 ms would require about 35 additional minutes even at a sustained 0.1 m/s and the measured 5.7 s per accepted interval at a 0.05 slip fraction. This estimate depends on how long rapid slip lasts. An arrest, a whole-event maximum and a spatially or temporally converged propagation event remain unmeasured.

```sh
# Continue from the latest preserved Newton checkpoint on two ranks.
mkdir -p "$W/latest"
tar -xzf "$R/latest-newton.tar.gz" -C "$W/latest"
python3 "$R/granite.py" run --name to100 --method newton --cap-ms 1.25 --end-ms 100 --restart "$W/latest/accelerating-newton" --launcher "ibrun -n 2"
# Reproduce the shorter late replay from the accepted 97.7881687575 ms parent.
mkdir -p "$W/pre-rise"
tar -xzf "$R/pre-rise.tar.gz" -C "$W/pre-rise"
python3 "$R/granite.py" run --name shorter-rise --method newton --cap-ms .08 --proposal-safety .25 --end-ms 99.49738834384962 --restart "$W/pre-rise/accelerating-newton"
OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/granite-friction-mpl python3 "$R/late_refinement.py" "$W" restored/parent-50 accelerating-newton pre-rise/accelerating-newton shorter-rise --nominal-last-step 207 --write "$R/late-refinement.json" --plot "$R/granite-late-refinement.png"
```

The SHA-256 digests are `6a6c741ff357c69abf93cff5af7b31cfc643a062a7c40401dc47d15d9d632530` for `parent-75ms.tar.gz` (step 72), `33dd050e813675b311577946610958d97f292fcf7e704e121fece77f91950086` for `pre-rise.tar.gz` (step 111), and `680fcfdfccc3606fba128ca4fa7542f9f3b5242cab67e4fb54fe1dc09be2dc4b` for `latest-newton.tar.gz` (step 207). The packer includes the last observed strip table, the selected generation and its pointer. The original 25 ms archive and checkpoints remain in their original directory.

## Shorter-step control for the rise

From the same 97.7881687575 ms parent, both replays rejected the pending 214.712 µs proposal and accepted the first 107.356 µs interval. Through the common 99.49738834385 ms endpoint, the standard run took 35 intervals (17.140–107.356 µs, median 41.911 µs). The refined run took 71 (median 20.077 µs), with 7.705–50.697 µs after that common first interval. Its proposal safety factor was 0.25 and its ceiling 80 µs. Both runs retained the 0.1 slip fraction. The shorter replay accepted all subsequent proposals, taking 286.62 s including its first retry.

The rate comparison linearly interpolates between the nominal midpoints on either side of each shorter midpoint, including the first nominal midpoint after the common endpoint when needed. At 99.4935358464 ms the standard and shorter replays gave 3.11683121 and 3.11960056 mm/s on strip 19, and 1.17501034 and 1.17505662 µm/s on strip 35. Their maximum differences over that interval were 0.09833% and 0.003984% of the corresponding nominal rate. Across 48 strips at the shared endpoint, accumulated slip differed by at most 1.19834e−9 m and age by 1.69379e−5 s. Both fronts stayed fixed with zero phase ahead. This shorter-step comparison covers the rise through 99.49739 ms. The quantitative accuracy of the subsequent 53.58 mm/s observation at 99.81936 ms remains open.

**Figure.** `granite-late-refinement.png` places each directly observed fastest-strip speed at its physical midpoint. The lower panel gives the relative differences from the midpoint-interpolated standard trajectory at strips 19 and 35. `late-refinement.json` records interval counts, extrema and endpoint history differences.
