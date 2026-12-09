# Job 1 — damage evolution from the oblique seed

The original CZM seed adjusts even under zero applied shear. At 5 ms the original loaded seed has a maximum spatial phase difference of 0.107067 between one step and two half steps. Holding the walls fixed reproduces that difference to within 3e−14. Starting instead from the discrete stationary seed removes the phase adjustment on all three schedules. Forking the original trajectory after it has adjusted also produces much smaller differences. These results concern the initial obstacle and this loading range on the 8 × 4 mesh. A separate control identifies a defect in transporting cohesive strain into points with vanishing positive damage.

## Field comparisons

The baseline is `dd580c2981615a3672d7dd54110489a4f9b4d324`. Mesh spacing and phase-field length are both 0.25 m. The original run uses the 30° oblique seed, 1,000 Pa cohesion, fixed mesh and constant prescribed wall velocity of the reviewed benchmark. Both laws use their previous material calibration. Direction selection, mechanical tolerance (1e−9) and projected phase tolerance (1e−7) are the production settings.

The predeclared resolution targets were 0.01 in pointwise phase, 0.005 in area-normalized RMS phase and 0.25 m for an advance of the connected front. The first two resolve 5% and 2.5% of the input seed peak. The front target corresponds to one cell and one phase-field length. We used the seed-connected 0.10 contour and a slip threshold of 0.001 m/s, the RSF reference speed. Column pairs below give maximum absolute **physical field** difference and area RMS. The file of all comparisons also gives the maximum coefficient difference. The two maxima can differ for a non-nodal element.

| Initial seed | Steps compared (ms) | 5 ms | 10 ms | 15 ms |
|---|---|---:|---:|---:|
| CZM | 5 / 2.5 | .107067 / .012405 | .066111 / .006401 | .039631 / .003558 |
| CZM | 2.5 / 1.25 | .066111 / .006401 | .013151 / .000801 | .00003188 / .00000145 |
| AT1 | 5 / 2.5 | .116832 / .014973 | .081608 / .012505 | .059894 / .011292 |
| AT1 | 2.5 / 1.25 | .081608 / .012505 | .039371 / .007280 | .055263 / .003756 |

The finer CZM pair shrinks at all three clocks. It still misses both spatial targets at 5 ms and the maximum target at 10 ms. AT1 retains a peak discrepancy at 15 ms. Agreement of a single peak-growth statistic would miss these differences. All three direct schedules reached 15 ms with 3, 6 and 12 accepted intervals and zero rejected attempts. The finer CZM pair was repeated with direct/two ranks and Krylov/one and two ranks. Matched-layout variations stayed below 1e−7 in every compared phase coefficient. Each rank used one thread. The direct one-rank runs used 16, 30 and 41 backend solves, including continuity projection, in 2.19, 2.89 and 4.09 s respectively. The two-rank Krylov finer pair used 29 and 37 solves in 1.49 and 2.31 s. These timings are individual local Release measurements.

![Matched-time endpoint damage fields](matched-fields.png)

Each map shows finer minus coarser CZM endpoint damage at a common clock. The black line is the finer field's 0.10 contour and the cross is the specified seed tip. The difference retains each cell's independent Bernstein traces. To compute the RMS we integrate the squared polynomial difference over all cells and divide by 2 m² before taking the square root. For the maximum we subdivide Bernstein patches until the convex-hull upper bound is within 1e−7 of the sampled lower bound. Neither norm depends on the plotting grid.

## First divergent row

The first common positive clock of the 2.5 and 1.25 ms schedules is 2.5 ms. Cell `0_0:`, local coefficient 8, is the first row in cell/local order with an absolute difference above 0.01. It is the inside trace at the upper right corner (0.25, 0.25) m. The coefficient remains at 0.11961524227 after one correction interval and reaches 0.22668202303 after two. The 5 and 2.5 ms pair repeats the same event at 5 ms. Physical contributions below are J/m per unit out-of-plane length. The mechanical drive is reconstructed as independent surface quadrature minus the signed, reassembled combined row. Values of order 1e−14 J/m are within subtraction roundoff.

| Law / step ending at 5 ms | Parent | Midpoint | Endpoint | Surface | Mechanical drive | Signed combined | Status |
|---|---:|---:|---:|---:|---:|---:|---|
| CZM / 5 ms | .1196152423 | .1196152423 | .1196152423 | +.8636457033 | +2.4e−15 | +.8636457033 | lower |
| CZM / 2.5 ms | .1196152423 | .1731486327 | .2266820230 | +3.6e−15 | +4.3e−15 | −7.5e−16 | free |
| AT1 / 5 ms | .1196152423 | .1196152423 | .1196152423 | +.4732529908 | −8.1e−15 | +.4732529908 | lower |
| AT1 / 2.5 ms | .1196152423 | .1780312735 | .2364473047 | +2.7e−15 | +1.5e−16 | +2.6e−15 | free |

The initial CZM surface-only row density reaches −1,555.72 Pa in cell `5_0:`, basis 6, before constitutive time advances. Growing mechanics balances the surface and mechanical terms at the midpoint subject to the stage bounds. The published phase is twice this midpoint minus the parent. At row 8 of cell `0_0:`, the surface row at the first midpoint is +0.86365 J/m. Evaluating it on the first **endpoint** gives −4.56325 J/m because neighboring coefficients moved. Reusing that endpoint as the next lower obstacle allows this row to release. The full fracture energy at the initial field, first midpoint and first endpoint is respectively 8.040309939, 6.533442676 and 8.040309939 J/m. Energy agreement between endpoints therefore does not imply that the phase has equilibrated there.

With zero wall motion the original seed reproduces every loaded phase endpoint through 5 ms to 7.4e−13 or better at the corresponding step size. The loaded trial turns prospective section 8 by about −0.146 rad while the held trial keeps the initial angle. The formed planes beside the divergent row remain fixed. The initial discrepancy is accounted for by solving the obstacle at the midpoint, extrapolating to the endpoint and solving again. It does not require a change of plane, frictional aging or accumulated mechanical work.

In the ordinary call path the Simulator schedules the attempt, the strip material prepares the transported incoming stress and cohesive strain, and `FaultStageSystem::assemble_stage` evaluates the coupled rows and candidate endpoint on the selected planes. `FractureRows` supplies the surface term. The growing solver checks physical residuals on the returned plane map. The returned-row observer samples the trial while its parent is still available. The material publishes the converged native fields after the repeat decision. The smallest source pair for the transport finding is the receiving update and its point energy evaluation.

```text
source/material_model/phase_field_fault/strip_material_history.cc
source/material_model/rheology/cohesive_maxwell.cc
source/simulator/solver/phase_field_fault_assembly.cc
benchmarks/growing_fault/returned_phase_rows.cc
```

## Two independent controls

**One accepted parent.** The initial seed evolves normally until the fork. We used both an early split at 5 ms and a later split at 15 ms. The imposed wall velocity is the original spatial function times a ramp that increases from 1 at 5 ms by 0.01 per ms during the comparison. The early series ends at 15 ms, the late series at 25 ms. On each MPI layout we copied the same checkpoint directory byte for byte into each branch and checked all file hashes before resuming. ASPECT stores a pending step in its checkpoint. Generations 01 and 03 follow the 3.75 and 13.75 ms accepted states. The pending 1.25 ms step completes identically in all branches. At the 5 or 15 ms split **all** native stress/strain, section age/slip/rate, phase/velocity/pressure, pressure stations, reactions and energy CSVs match the uninterrupted parent byte for byte. They continue to match at every subsequent step on the unchanged fine schedule. The branches first differ in duration after that common publication.

| Common state | Pair (ms) | Five ms later, max / RMS | Ten ms later, max / RMS |
|---|---|---:|---:|
| 5 ms | 5 / 2.5 | .001308 / .00004624 | .00001749 / .000000642 |
| 5 ms | 2.5 / 1.25 | 4.58e−7 / 1.62e−8 | .00001296 / .000000459 |
| 15 ms | 5 / 2.5 | .00006649 / .00000246 | .00009748 / .00000597 |
| 15 ms | 2.5 / 1.25 | .00000989 / .000000350 | .00009039 / .00000350 |

All differences after a common-parent restart meet both targets. The late fine pair has the same values to the shown precision with two-rank Krylov. The small decrease of the maximum at 25 ms does not establish a convergence order.

**A compatible seed before starting time.** At zero initial wall velocity, zero physical stress, zero recoverable strain, zero slip and constant pressure, the free mechanical and continuity equations vanish. There is no body force or mechanical damage drive. Using the independent seven-point cell/face quadrature, we minimize the integral of phase over a continuous Q2 seed constrained above **every** original Bernstein coefficient. For each of the 288 discontinuous test rows we require the full surface reaction divided by test-function area to exceed 1 Pa. Matching edge coefficients permits initialization through the standard ASPECT spatial ASCII reader. Continuity is imposed only when preparing the input. Subsequent evolution uses the ordinary discontinuous space.

The resulting initial condition raises the damage inventory from 0.0858244844 to 0.0948416068 m² and adds up to 0.0720284 to a coefficient. It preserves the original seed as a lower bound. Interpolation of the ASCII samples reproduces the prepared coefficients to 1.12e−16. The prescribed initial irreversible obstacle is the prepared field itself. All 288 rows are on the lower bound, the smallest signed reaction density is +18.9023 Pa, and there are no free phase rows. Preparation uses no constitutive timestep. The initial native stress and strain fields vanish. The first ordinary held solve records zero mechanical residual and zero projected residual with zero corrections.

Holding the walls fixed through 5 ms leaves phase, stress, slip and cohesive storage stationary. The state law advances age from 10 to 10.005 s at zero rate. From 5 to 10 ms the wall velocity ramps linearly from zero to the original value and is then held through 15 ms. The prepared coefficients remain identical on all three schedules throughout. The original seed with **this same** hold/ramp retains the startup split. The two-rank Krylov prepared pair gives the same stationary damage. A separate immediate-loading control using the original constant wall velocity also retains the prepared phase on all schedules, but exposes the transport problem below. This initialization is a way to manufacture a stationary bounded seed for this mesh, load and law. It supplies a different physical initial condition from the analytic taper.

## Damage contour, slip and work

We sample each cell polynomial on a 64 × 64 grid, join face-neighbor pixels above 0.10, select the component containing (1, 0.5) m and measure its farthest projection along the seed tangent from the specified tip (1.433013, 0.75) m. Repeating with 32 × 32 samples per cell changes the reported extents by less than 0.025 m. The initial contour ends 0.14948 m behind the tip. On the original CZM seed the coarse step places it 0.14229 m behind at 5 ms. Both finer runs place it 0.13047 m behind. All three give 0.13047 m behind at 15 ms. The 0.01901 m extension relative to the initial contour is subcell. The connected front does not pass the initial tip or resolve a cell of advance. The prepared contour remains at its initial location.

Separately, the furthest section center with absolute midpoint slip rate at least 0.001 m/s is 0.00399 m behind the initial tip at 10 and 15 ms. It lies in a roughly 0.248 m strip, so its apparent proximity to the tip is below spatial resolution. No section passes the threshold in intervals ending by 5 ms. The first above-threshold intervals end at 10, 7.5 and 7.5 ms for the three schedules. At 15 ms the 1.25 ms schedule peaks at 0.01531 m/s. These rates belong to the midpoint of the stated interval. The velocity boundary load is constant in this original series, including at the threshold crossings. No damage-front speed can be inferred.

| Original CZM to 15 ms | 5 ms | 2.5 ms | 1.25 ms |
|---|---:|---:|---:|
| Fracture energy change (J/m) | 7.8654e−5 | 8.7533e−6 | 8.7901e−8 |
| Accumulated external work (J/m) | .08540948 | .08501745 | .08487065 |
| Accumulated friction work (J/m) | .02434718 | .02292094 | .02277947 |

The independent quadrature verifies the full SIPG endpoint energy and its difference against fracture-only midpoint work at every accepted step. The combined phase work is the endpoint increment dotted into the signed total phase row and is recorded separately. The prepared hold/ramp series has exactly zero fracture change and combined phase work. Slip and frictional dissipation still evolve.

## Finding for review — transport into nearly intact material

The prepared, immediately loaded seed supplies a small reproducer. At 3.75 ms of the 1.25 ms series, cell `10_0:`, native point 5, is at (0.0001593071, 0.7578960) m with positive phase 3.84354e−25. The previous accepted engineering cohesive shear there is −8.87e−26. The transported incoming value is +8.92671e−14. The material admits the full tangential increment at any positive phase in a formed section. At that phase even a small tensor increment carries substantial energy. The independent point contribution is +0.0006395625 J/m of transport, compared with +0.00138208 J/m of total step transport. By 8.75 ms the same point contributes +65.4586 J/m in a step with only 0.00823093 J/m of prescribed wall work.

The reconstruction uses the physical published native strain tensor and signed shear inventory. With fixed shear plane, let A be the scalar engineering component, B the Maxwell parent weight, and Δγ the local signed shear increment. Eliminating the stage between its slip-rate equation and endpoint reflection gives A_in = (A_end − B Δγ)/(2B − 1). The independent energy sum is Σ area G (A_tensor:A_tensor) / C, with C = m d(1+d)/(1−d)². It reproduces the published cohesive energy. The first large term is already present at transport into the cell before the local midpoint update. It is recorded as transport work by the ledger.

| 15 ms cohesive storage (J/m) | 5 ms | 1.25 ms |
|---|---:|---:|
| Positive interpolation-scale seed tail | 41,031.2631 | 10,940.5322 |
| Same seed with positive coefficients below 1e−14 set to zero in the input | .00258220 | .00227208 |

Scaling just those positive coefficients by 100 instead gives 109.40757 J/m on the fine schedule. This resolves the inverse-compliance scaling. Exactly zero invokes the intact receiving rule. The controls perturb the manufactured input, preserve mechanical loading and leave the production code intact. The defect affects physical cohesive history and storage even when the phase KKT check passes. It is independent of the original-seed timestep discrepancy.

**Proposed correction for review.** Require a finite-energy transfer into a receiving point as its excess compliance tends to zero. One candidate is to project and transport the resolved shear in an energy-normalized variable A/√C, then reconstruct strain using the receiving √C with explicit intact and fully damaged limits. The choice requires an energy and flux derivation for moving phase and the split between resolved DG transport and native residual strain. Verify a smoothly vanishing positive tail, an exactly intact receiver, constant-compliance parcel transport, frozen stored shear and retry/restart before adopting it. A numerical phase cutoff would move the discontinuity to a different input value.

## Replay and evidence

From the recorded worktree, use a fresh output directory. The driver runs the ordinary Release executable with the existing returned-row observer, generates both initial conditions and checkpoints, and performs the spatial, continuation and native-energy checks. The configured MPI wrapper binds ranks to physical cores 8 and 10. The executable SHA-256 is `762867a8d9d1ed668d067854a585b1a8adf92ddcc5f1c5f96306d0b653f12f40` and the growing checks plugin is `ccfcc972aadf99b59ff55ddf18bdbad476d8ad8966a640723451a8e7c0ddb258`.

```sh
source build-pressure-velocity/env-bulk.sh
r=refactoring/phase-field-fault/results/seed-equilibrium
taskset -c 8 "$r/replay.sh" build-maxwell-curve/release/aspect-release \
  build-crack-czm/growing/libgrowing_fault_checks.release.so /tmp/job1-new "$mpi"
```

The first 1.25 ms trial with decimal end time 0.015 s reached 0.014999999999999998 s after twelve ordinary steps. ASPECT scheduled a thirteenth interval of 1.73472347598e−18 s. The existing completeness check correctly rejected this trajectory. For the 1.25 ms comparisons the benchmark also selects the existing end-step criterion at step 12. The final data use exactly twelve physical intervals. Resume controls likewise prescribe the number of intervals and verify every accepted physical clock. Initialization, zero-load physical holds and the independent no-time seed preparation are recorded separately.

The CSVs contain actual accepted clocks, interval durations, connected-front locations and section rates, integrated work, signed row decompositions, and matched-time norms. The full outputs of the recorded run are under the worktree-local build directory.

```text
refactoring/phase-field-fault/results/seed-equilibrium/replay.sh
refactoring/phase-field-fault/results/seed-equilibrium/prepare.py
refactoring/phase-field-fault/results/seed-equilibrium/matched_fields.py
refactoring/phase-field-fault/results/seed-equilibrium/storage.py
refactoring/phase-field-fault/results/seed-equilibrium/pairs.csv
refactoring/phase-field-fault/results/seed-equilibrium/trajectories.csv
refactoring/phase-field-fault/results/seed-equilibrium/first-rows.csv
build-seed-job1
```
