# Verification record · Stage 16B

## Scope and reproduction

Reviewed YiminJin/aspect on `experiment/nodal-cohesive-friction` at `39a3eb1245765833e180e825cbfdd566be02e972`. The tracked tree was clean. All 160 pre-existing untracked entries are outside the change. The SHA-256 of the initial short status with individual untracked files was `e909acd7d7f088d6812e5942dbc536a4e071d1817f80f1d000df897a9fffab65`. The assignment and optional pilot SHA-256 values were `2c23da0a1cbe8dfa23058b4f7b01c874eee0a0e7c706798f226f38ab98edc163` and `5081862cb088cbdec098e7347a9b62fb97e0e5717d27520ca676eaa6977644b5`.

Run from the checkout root. Omit the build argument to configure a fresh Release executable. The last command redraws the two plots from the archived tables. The workflow writes a fresh ignored directory and prints its location. The supplied pilot is optional for replay.

~~~bash
t=refactoring/phase-field-fault/results/first-finite-slip-damage
bash "$t/verify.sh" build-15f-626901131/replay/build
OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg python3 "$t/figure.py"
~~~

This run used the same ASPECT 3.1.0 executable as 16A, built at `7996d3d62` with identical production headers and sources, SHA-256 `01f83af6f74006876d922edc66616e9867cbfbd7b8245fb54be0014fc3357d90`. GCC 12.4, deal.II 9.6.2, Open MPI 5.0.6, libquadmath, one MPI rank per ASPECT job and one numerical thread per process, up to four concurrent jobs. The script rebuilds the 15F fixture plugin. Here the matching previous build of that plugin was reused. No production code, defaults, material equations, step decisions or acceptance tolerances changed.

The unit suite passed 3,592 assertions in 89 cases. Each ASPECT job was validated first. New Q4 donors came from 32 matched increments. The two pilots used a different economical approach. At 3.75D the pilots gave 1.64504 and 5.96339 nm. The coarse N = 64 runs gave 1.64553 and 5.96356 nm. The changes of .00049 and .00017 nm are smaller than the independently measured approach sensitivity. In the coarse 16A regression, 46 frozen, locked and signed comparison frames preserved all physical fields, stresses, raw rows, counters and midpoint rates exactly relative to the previous run. The new endpoint diagnostic differed by at most 3.67 × 10⁻¹⁴ of peak speed. A fresh evaluation of both archived 16A meshes reproduced all 15 audit CSV files byte for byte. The latter comparison used existing raw data and a separate destination.

~~~bash
a=refactoring/phase-field-fault/results/first-coupled-damage-increment
r=build-16b-39a3eb124
python3 "$a/verify.py" build-16a-bfde30c46/audit "$r/full-16a"
for report in "$r"/full-16a/*.csv; do cmp "$report" "$a/data/$(basename "$report")"; done
~~~

## Calculation ownership

The ordinary frozen ASPECT solve supplies the section, native material, assembly and boundary data. The verification postprocessor runs on the first post-nonlinear-solver signal before acceptance. Its private strip uses the actual Q2/Q1 and DG data, signed station return and prescribed-row linear solver. Only the test library changes damage. Every step restores a native parent, recomputes both stages and writes a binary comparison pair. Only a successful interval below the terminal threshold can supply the next coupled parent. Checkpoints keep the physical fields, native stress and shear, both variation histories, phase and station state in their original precision. A preceding midpoint for prediction is separate. The raw checkpoint format assumes identical executable, donor and layout. It is a private same-machine recovery aid.

The SI reference assembles its own tensor-product operators with a separate reaction unknown at each cut. It uses the same physical wall, gauge, normal quadrature, actual incoming and midpoint obstacles, and independent endpoint solve. Factor reuse only changes corrections in the Python calculation. On the 8 × 32 weakening N = 32 control, rebuilding each time used 313 factorizations and 313 corrections. Reuse needed 108 factorizations and 471 corrections. Across 106 records the differences were at most 1.04 × 10⁻¹⁴ in phase, 1.50 × 10⁻¹⁹ m in travel and 6.33 × 10⁻⁵ Pa in reaction. The observed 60.2 and 25.8 seconds depend on concurrent load.

Read the private operator, continuation and independent equations in this order.

~~~text
refactoring/phase-field-fault/results/first-coupled-damage-increment/strip.h
refactoring/phase-field-fault/results/first-finite-slip-damage/finite_slip.cc
refactoring/phase-field-fault/results/first-coupled-damage-increment/damage_reference.py
refactoring/phase-field-fault/results/first-finite-slip-damage/mixed_path.py
refactoring/phase-field-fault/results/first-finite-slip-damage/driver_checks.py
refactoring/phase-field-fault/results/first-finite-slip-damage/measure.py
~~~

## Inversions and load

* The former 16-evaluation zero-start diagnostic failed at 40 MPa and age 1 s for both laws. With the safeguarded fixed-age inverse, the respective positive speeds are 2.184 × 10⁻¹² and 2.416 × 10⁻¹⁵ m/s. Test zero, ±1.064 nPa, ±0.91783 MPa and both signs at 20, 40, 52.5 and 60 MPa for two ages and both laws. Forward substitution and independent speed bisection preserve sign with worst relative speed difference 5.56 × 10⁻¹⁵.
* The initial Python aged inversion stopped on the 8 × 32 weakening N = 64 event refinement. At midpoint 3.76904296875D, zero-based station 33, h = 3.337860107421875 µs, parent age .99502881872 s and force 55.92465785 MPa, the residual stalled at 1.4901161 × 10⁻⁸ Pa against 10⁻⁸ Pa. The scalar replay also failed. Extended precision with a speed bracket and the same absolute accuracy returned 0.2306300882 mm/s. Independent bisection agreed within 1.2 × 10⁻¹⁴ relative. The positive slope 2.7335 × 10⁹ Pa s/m agreed with the inverse finite difference within 5.75 × 10⁻⁸ relative. This was a numerical inversion failure.
* D/16, 3.5D and 4D require multipliers 1, 56 and 64 on the 16A endpoint vector. At 8D the multiplier is 64/.9. The maximum assembled force-vector difference relative to the independent peak was 2.56 × 10⁻¹⁵ across both meshes, including each actual midpoint. Each h uses half the corresponding interval. No continuation reached the first ramp kink.

## What ran and what passed

All four independent paths completed N = 32, 64 and 128, with the approach separately bisected at N = 64. Both controls were continued through the last scheduled point below the travel event. All four C++ paths completed N = 32 through the first crossing trial. The main comparisons cover the full transfer, approach, coupled path and both controls to 3.75D, 404 stage comparisons. Four additional shortened intervals per path test the lower and upper sides of **both** refined N = 32 brackets. Each interval starts in a separate ASPECT replay from the unchanged C++ parent. Only trial times came from the SI calculation. Both implementations put each threshold on the same side of all 16 trials. The comparison includes both stage equilibria and work. The unmodified frozen ASPECT output records for stations, fields, native points and steps agreed byte for byte with the corresponding input-check runs. The strengthening input checks also matched the 15F control records.

The comparisons below report maxima, using the 404 stages unless otherwise indicated. The mechanical rows use the 16A scaling by G. The compatibility check uses both the substep difference and the added slip measured from transfer.

| Quantity | Observed | Limit |
|---|---:|---:|
| Free momentum from measured stress | 7.08 × 10⁻¹⁸ | 10⁻¹³ |
| Continuity | 8.58 × 10⁻²¹ | 10⁻¹³ |
| Cut compatibility (m) | 2.48 × 10⁻²¹ | 10⁻¹⁵ |
| Reconstructed moving row, 8 × 32 (J/m) | 4.0411 × 10⁻¹² | 4.1667 × 10⁻¹² |
| Reconstructed moving row, 16 × 64 (J/m) | 1.844 × 10⁻¹² | 2.0833 × 10⁻¹² |
| Wrong lower sign on evolving branches | 0 | same limits as moving rows |
| Mass-scaled projection | 5.67 × 10⁻¹³ | 5 × 10⁻¹⁰ |
| Native variation recurrence (strain) | 1.09 × 10⁻¹⁹ | 10⁻¹⁶ |
| Measured storage versus state calculation (J/m) | 1.30 × 10⁻¹⁰ | 10⁻⁹ |
| Product-rule identity, 202 intervals (J/m) | 3.53 × 10⁻¹⁰ | 10⁻⁹ |
| Product-rule identity, 16 event trials (J/m) | 1.09 × 10⁻¹⁰ | 10⁻⁹ |

The minimum lower reactions were .000252 and .000208 J/m on the two meshes. Holding phase by equality exposes raw rows down to −.64332 and −.16537 J/m. These are genuine drives to evolve. They are excluded from the free damage test only on the prescribed branch. All initially intact admissible coefficients stayed at zero, 1,200 and 4,800 respectively. The two outer phase traces were fixed throughout.

At every midpoint and endpoint we checked the local signed shear increment through compatibility and the absolute native history through both substeps. The station counters advance by signed and absolute increments of the midpoint rate. Each clock starts from the original endpoint, including for the second equilibrium. Rest clocks advance on the slip-locked control. The largest full-step fractions of Dc from midpoint and diagnostic endpoint speeds were .00780 and .01135 in the C++ comparisons, below the .25 warning. The SI trial maximum z was .003900 or less, so a−.010z stayed positive. The fixed-phase weakening estimate stayed below .685. It gives no certificate for stability with free damage.

### Finite differences and numerical discrepancies

1. **Moving-phase tangent.** Perturb mechanics and the moving coefficients separately at each stage of the step ending at 3.75D. Eliminate the reaction border in the analytic action, including the change of compliance and aged midpoint resistance. For phase perturbations on the fine weak midpoint, reducing ε from .01 to .001 to .0001 gave raw momentum errors 2.44 × 10⁻⁹, 2.80 × 10⁻⁸ and 2.31 × 10⁻⁷. The last exceeded 2 × 10⁻⁷. The fine strengthening endpoint also stopped at 2.82 × 10⁻⁷. Each subtraction was losing digits in a small shear response. Loads, pressure and intact elasticity are invariant in this direction. Form the difference of the two perturbed native shears before integration. The corresponding weak midpoint errors became 4.20 × 10⁻¹², 5.88 × 10⁻¹¹ and 7.45 × 10⁻¹⁰. Keep the complete assembled-row check at .001 as well. At .0001 the worst stable errors across the two directions, stages, grids and laws were 7.46 × 10⁻¹⁰ in momentum, 2.71 × 10⁻¹⁰ in phase and 1.99 × 10⁻⁹ in reaction. The 2 × 10⁻⁷ limit was unchanged. Both raw and compensated series are archived. No derivative, nonlinear equation or accepted field was changed. The coarse probes repeated both complete pairs and native endpoints byte for byte.
2. **SIPG cancellation.** At 3.640625D, 8 × 32 strengthening, moving row 1332, the C++ row was −3.9403 × 10⁻¹² J/m. Applying the assembled binary64 SI stencil to the same coefficients and using the measured stress gave −4.2487 × 10⁻¹², outside the 4.1667 × 10⁻¹² limit. Compute face jumps **before** multiplying by 90 and integrate volume and both sets of faces in extended precision. This gives −4.0410 × 10⁻¹². Exact fractional integration of the polynomial stiffness increment gives −4.0378 × 10⁻¹² with the same initial term and measured drive. The latter two differ by 3.16 × 10⁻¹⁵ J/m due to quadrature representation. The direct method is used for all exported states. Twenty evolving stages have an assembled-stencil value outside the row tolerance at their worst such test. All pass the direct check. The largest difference of measured-stress and C++ rows is 4.87 × 10⁻¹³ J/m.
3. **Inter-solve differences.** The old absolute cross-run comparisons are **not all met** at finite load. Of 404 stages, 197 exceed at least one. The individual counts overlap. The checks on the equations at a single physical state are separate. The unrounded offset records identify the station or row, load time and sources of each discrepancy.

| Cross-run quantity | 16A comparison level | Exceeding stages | Largest difference |
|---|---:|---:|---:|
| Pressure (Pa) | 10⁻⁴ | 160 | 5.28 × 10⁻⁴ |
| Reaction (Pa) | 10⁻⁴ | 2 | 1.191 × 10⁻⁴ |
| Phase row (J/m) | 10⁻¹⁰ Δx/3 | 45 | 4.89 × 10⁻¹¹ |
| Age (s) | 10⁻¹⁴ | 63 | 1.60 × 10⁻¹² |
| Storage component (J/m) | 10⁻⁹ | 158 | 4.55 × 10⁻⁹ |

* The largest pressure shift occurs on the fine frozen weakening branch at 3.75D, node (1,0) beside the pin. Separate solves with the pinned SI saddle matrix apportion it between the native shear change, momentum residual and continuity residual. The continuity term alone is −.0005290 Pa for a maximum continuity difference of 6.43 × 10⁻²¹. The largest relative pressure difference anywhere is 7.03 × 10⁻¹² of the stage peak. Across the matched states the contribution from changing the two native shears stays below 8.67 × 10⁻⁶ Pa. The pressure datum and either solver's pressure are untouched.
* The largest reaction difference occurs on the fine weakening travel trial at midpoint 3.765625D, station 63. The independent mixed displacement gap of −1.034 × 10⁻¹⁶ m divided by the local compliance of 8.07 × 10⁻¹³ m/Pa contributes −.0001280 Pa. At the fine strengthening frozen midpoint 3.640625D, station 65, the corresponding gap is −8.78 × 10⁻¹⁷ m. Retaining both gaps and the three physical cut terms leaves at most 2.41 × 10⁻⁸ Pa unexplained.
* The worst raw row difference is a frozen diagnostic, 8 × 32 strengthening, midpoint 3.640625D, row 1122. The change in the SIPG surface derivative and in measured driving force accounts for the difference to within 4.87 × 10⁻¹³ J/m. The largest storage difference is bulk energy on the fine frozen weakening branch at 3.71875D. The same-field storage check above isolates the arithmetic error. Independent extended-precision integration of both midpoint-rate histories accounts for the age offsets to within 1.27 × 10⁻¹⁵ s.
* Maximum displacement, coefficient, native stress and travel differences were 5.61 × 10⁻¹⁷ m, 6.87 × 10⁻¹⁴, 4.22 × 10⁻⁵ Pa and 1.62 × 10⁻¹⁸ m. Relative differences in speed and travel stayed below 1.90 × 10⁻¹⁰. These absolute and relative comparisons, along with the full-factor control, separate algebraic sensitivity from both measured feedbacks.

### Work and temporal accuracy

For the signed station term use fₘ ΔU at each station before applying ds. Every contribution was nonnegative, including when local shear redistributed. The traction identity over all matched stations and four output times closed to 8.70 × 10⁻¹⁸ m or better. The work records retain the endpoint load work, changes of bulk, spring and full DG surface energy, signed friction work, force-centering term, mixed τₙτₑ ΔH term and their balance. The right side of the product rule is useful for estimating the small finite-step defect because it avoids subtracting the two large bulk terms.

For example, 16 × 64 weakening, N = 128, 3.5D–3.75D in J/m gives W = 932.088690, Δbulk = 926.528468, Δspring = −2.960709, ΔΓ = 8.489512 and friction = .0314194. The force term is 3.51 × 10⁻¹⁰ and the mixed term 8.489512340 against ΔΓ = 8.489512442. Use the unrounded quantities for the subtraction. The resulting −1.017 × 10⁻⁷ J/m is a finite-step defect. The largest individual balance error on this path is 8.09 × 10⁻¹¹ J/m.

| Grid and a | Defect N = 32 | N = 64 | N = 128 |
|---|---:|---:|---:|
| 8 × 32, .0137 | −1.630 × 10⁻⁶ | −4.075 × 10⁻⁷ | −1.019 × 10⁻⁷ |
| 8 × 32, .009 | −1.633 × 10⁻⁶ | −4.083 × 10⁻⁷ | −1.021 × 10⁻⁷ |
| 16 × 64, .0137 | −1.623 × 10⁻⁶ | −4.058 × 10⁻⁷ | −1.015 × 10⁻⁷ |
| 16 × 64, .009 | −1.627 × 10⁻⁶ | −4.068 × 10⁻⁷ | −1.017 × 10⁻⁷ |

The defect decreases about fourfold per halving on the matched post-fork interval. The independent approach test on the fine grid reduces the accumulated pre-fork defect from about −.003744 to −.000936 J/m for either law. The coarser early steps dominate whole-path work error. The post-fork control differences cancel their shared past.

## Checkpoints, retries and cost

The weakening and strengthening N = 32 travel upper trials are 3.78125D and 3.875D on both meshes. They have comparison frames but no published coupled checkpoint. At 3.6875D the private driver made a separate full trial to 3.75D and injected a saturated intact interior cell after both equilibria. All four guards rejected it before evaluating the singular law. In each case two D/32 steps from the untouched checkpoint reproduced the two clean interval records and both native checkpoints exactly. No physical step was rejected by the model on these paths.

A SIGTERM interrupted the fine strengthening calculation after 3.375D. The last full native endpoint and preceding midpoint restored the calculation. The two finite-difference stops described above occurred after the last complete pair at 3.71875D. After fixing subtraction in the diagnostic, both jobs restarted there. No failed stage served as a parent. The recovered logs contain the complete pairs only. The preserved interruption records give completed and abandoned stage counts. Partial elapsed time between the last measurement and SIGTERM is unknown. Recovery from an interrupted coupled path uses the same scratch root, grid, law, donor and schedule, with a fresh destination group. The fresh replay script needs no interruption. The following are the commands for the saved groups in this investigation, with independent destinations for replay.

~~~bash
t=refactoring/phase-field-fault/results/first-finite-slip-damage
r=build-16b-39a3eb124
python3 "$t/run.py" "$r" resumed 16 strength 32 --restart interrupted
python3 "$t/run.py" "$r" probes 8 weak tangent --restart main
python3 "$t/run.py" "$r" trials 16 weak events --restart main
~~~

The original recovered records were joined by accepted step name and clock. Reconstructing the two interrupted task lists, prefix logs and checkpoint copies through the runner reproduced them exactly. For each coarse run the compensated tangent was also checked by replaying the last step to 3.75D, costing 11.8 and 15.4 s. The original and compensated stage pairs were identical. Full ASPECT controls and both fine continuations used separate destinations. The two fine finite-difference stops consumed an additional 3 and 2 solves, with 17.3 and 16.9 s of recorded nonlinear solve time. Diagnostic perturbations, bootstrap, build and unrecorded interrupted work are outside the stage totals.

| Grid and a | SI corrections / factorizations | SI wall (s) | C++ stages / solves | C++ stage time (s) | Bracket replay (s) | Last C++ launch peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| 8 × 32, .0137 | 2641 / 197 | 112.6 | 110 / 148 | 276.6 | 26.2 | 333 |
| 8 × 32, .009 | 2205 / 183 | 91.1 | 104 / 141 | 264.8 | 26.3 | 351 |
| 16 × 64, .0137 | 2617 / 286 | 989.7 | 110 / 151 | 1350.5 | 112.4 | 741 |
| 16 × 64, .009 | 2141 / 240 | 799.0 | 104 / 144 | 1297.9 | 112.6 | 742 |

The SI totals include all refinements, controls and event localization. Each mixed correction uses the same factor again for residual refinement. C++ stage time sums measured nonlinear wall time over the N = 32 path, two controls and six private rejection/retry stages. Maximum Newton corrections per stage were four coarse and seven fine. Each separate bracket job made eight stages and ten prescribed solves. RSS measures the final invocation, including the ordinary ASPECT solve. The two experiments do different amounts of work under varying contention. Their times do not establish a solver speed ratio.

## Reading the evidence

The tables use SI and q = t/D. Station and phase indices are zero based. The paths below identify the reproduction entry point, artifacts and scratch root.

~~~text
refactoring/phase-field-fault/results/first-finite-slip-damage/verify.sh
refactoring/phase-field-fault/results/first-finite-slip-damage/data
build-16b-39a3eb124
~~~

* The inverse, aged, aged trial and force tables isolate signed inversion and loading. The factors and roundoff tables give the full-factor and exact-stiffness controls.
* The prefix, events, branches, paired, cuts and normal tables retain the common states, bracketing endpoints, control differences and profiles. In the event table, left and right denote scheduled endpoints. Lo and hi are shortened trials from the same left. In the paired table the three traction terms are in metres. In the offset table the analogous decomposition between implementations is in Pa.
* The sensitivity table uses N = 128 as the finest value. Signed differences are 64 minus 32, 128 minus 64, refined approach minus original at 64 and 16 columns minus 8 at 128. Event sensitivities use bracket centers. The budget table gives the SI product-rule sums for the prehistory and for the matched post-fork interval.
* Stages and work record every main C++ comparison. Errors gives the maxima. Offsets records excursions above 16A cross-run levels. Brackets records the four additional endpoint comparisons per case. Tangent and subtraction keep the direction, perturbation and raw versus native differences. Reference, cost and recovery record actual effort and the interrupted prefixes. A fresh uninterrupted run generates no interruption record.
