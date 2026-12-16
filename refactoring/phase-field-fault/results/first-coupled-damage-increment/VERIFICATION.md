# Stage 16A verification record

## Scope and reproduction

The source baseline is YiminJin/aspect, `experiment/nodal-cohesive-friction` at `bfde30c46156c40541e21dcd9b5ba80be485f589`. No tracked differences at entry. Preserved all 158 pre-existing untracked entries. The SHA-256 of the initial short status with individual untracked files was `bf1770396a9225464df0b339b15e813a142c3eae59e870182a3215bbe4cb7736`. The assignment and companion hashes were `575e1e67564e90f55d782324c5ffaada231b6e8ccb9aee976db9024a560edd73` and `786d44cedf94733bee678a3ea9fe365d8750b3b33b6c22efa2a1822ab3645881`.

Reproduce the experiment in a new ignored directory. The first command uses the matching Stage 15F Release build on this checkout. Omit the final argument to configure and build from source. The second command draws the figure from the archived tables alone.

~~~bash
t=refactoring/phase-field-fault/results/first-coupled-damage-increment
bash "$t/verify.sh" build-15f-626901131/replay/build
OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg python3 "$t/figure.py"
~~~

The run used ASPECT 3.1.0, GCC 12.4.0, deal.II 9.6.2, Open MPI 5.0.6 and libquadmath. The executable identifies `7996d3d62`, SHA-256 `01f83af6f74006876d922edc66616e9867cbfbd7b8245fb54be0014fc3357d90`. The first command below found no change to the production sources. Release, unity build and the additional `-O1 -fno-unroll-loops -fno-unroll-all-loops` options match Stage 15F. One MPI rank, one numerical thread per job, at most four simultaneous workers. Timings include contention. Each comparison starts from fresh fixtures. No checkpoint carries a state across cases.

~~~bash
git diff 7996d3d62 bfde30c46 -- include source
python3 refactoring/phase-field-fault/stage16a_locked.py
python3 refactoring/phase-field-fault/stage16a_locked.py --parts 4
python3 refactoring/phase-field-fault/stage16a_locked.py --nx 16 --normal 8 --plot "$r/pilot/check.png"
~~~

The last three commands use the optional local companion, with `r` set to the new scratch root. Those results are independent predictions. The verifier runs without the companion. The ASPECT test executable passed 3,592 assertions in 89 cases. The runner syntax-checks each input before solving. The checkout formatter was applied to the new C++ unit only.

## What actually ran

* ASPECT first solves the unmodified frozen problem. The Stage 15F verification material supplies a straight strip, native reference, age, prestress and body force. The clocks and loads are in SI. The test postprocessor connects to `post_nonlinear_solver` at step one, after the frozen mechanics solve and before publication. It checks the parent is at step zero. ASPECT continues its ordinary acceptance after the private calculations. With the extra observer the accepted step, station, field and native-point records must match the separate frozen controls byte for byte.
* `CohesiveFaultSystem` supplies the real Stokes blocks, pressure pin, wall rows, native shear tests, load and prestress moments, DG surface operator and bordered UMFPACK solve. The driver pairs the original normal rule with the Bernstein basis from the actual FE. `StationarySection::phase_rows` with zero stress gives the wide incoming surface derivative, scaled by Δx/3 per strike coefficient. This uses strike invariance only at transfer. The full 2D Hessian acts on each subsequent increment. `StationaryMoments::add` recomputes the inventory using the **trial** fraction. `solve_signed_cut`, `CohesiveDegradation` and `Station::endpoint` supply the return, derivatives and update. The test driver owns the changing-phase assembly and two-stage acceptance. Frozen ASPECT still has coincident bounds.
* The independent Python solve reuses only the Stage 15F fixture and mixed discretization, including the existing 1D incoming surface derivative and frozen cross-check. It assembles both 2D face orientations from pairs of local tests. It keeps f/G as a mixed unknown, inverts aged friction at a supplied force, and differentiates H explicitly. The C++ calculation eliminates the force for each trial. Both use the supplied Q4 data directly. The generated coarse and fine strip fixtures have SHA-256 `f41e445ec10dcea2cddc7338f71b2199bd95633a5eca0634a6a31520adc660b3` and `2e63203590d5ce88697a3e93621944e485ebea4b6f8b59710b2ab974a67fbabc`.
* The driver and reference re-solve crossing proposals as equality-constrained systems. Neither takes an infeasible Newton update followed by clipping. The private station counters start at zero **additional** slip or travel. The inherited totals are immutable. Absolute local shear integrates variation over the two stages. Export to binary64 is one-way. The next solve consumes the wide private state.
* The verifier reassembles momentum and damage from the exported stress itself. It also evaluates bulk energy from squared stresses, spring energy from τA/2 and the absolute surface energy by direct volume and two-sided trace quadrature. The reference uses an expansion about transfer, Hτ²/(2G) and the assembled quadratic surface increment. A separate reduced energy check at half the final coefficient change keeps displacement fixed and re-equilibrates f to keep U fixed for each perturbation.

### Reading order

~~~text
refactoring/phase-field-fault/results/first-coupled-damage-increment/CONTRACT.md
include/aspect/simulator/solver/phase_field_fault_assembly.h
include/aspect/material_model/phase_field_fault/stationary_section.h
source/simulator/solver/stationary_cut_assembly.cc
refactoring/phase-field-fault/results/first-coupled-damage-increment/first_damage.cc
refactoring/phase-field-fault/results/first-coupled-damage-increment/damage_reference.py
refactoring/phase-field-fault/results/first-coupled-damage-increment/verify.py
~~~

In the test unit read `path` and `solve` for publication and bounds, then `Strip::assemble` for the changed mechanics. The primary independent comparisons are `Problem.rows`, `stage` and `work`. A different direct effect uses just the material input and a matching reference parameter. No new production type, shared solver hook or case-specific default is introduced.

## Numerical discrepancies

1. **Condensed correction.** At the first full locked load on 8 × 32, the initial frozen solve converged. Releasing phase rows then put a very small R/G on the right hand side. In the first trial with unit row scaling, Q2 row 910 was the first reported above the norm budget. The residual there was −4.30343 × 10⁻²³ against 3.6394 × 10⁻²³. The condensed relative norm after three polishes was 2.48136 × 10⁻¹². The production solver rejected that solve correctly. In the private driver we multiply phase tests and their entire tangent rows by √(G/Kf) ≈ 666.67 for factorization. Fixed tests and zero prescribed columns are omitted from the linear solve. All signs, reactions, finite differences, projection and physical convergence tests still use the original equations. The same correction reached 1.55937 × 10⁻¹⁴ with one polish. The final raw moving residual was below 10⁻¹⁴ J/m. Rescaling changes the norm seen by the linear solver, so independent physical residuals and field comparisons are essential.
2. **Reference ordering.** For efficiency the SuperLU solve sweeps normal rows, delaying the dense station border. At the frozen fine load before refinement, the maximum pressure discrepancy was 2.11127 × 10⁻⁴ Pa at Q1 grid point (13,0), x = 0.8125 m. The largest continuity defect occurred on that test, mixed row 7886 counting from zero. COLAMD gave 8.03715 × 10⁻⁶ Pa. The normal ordering retained with one solve of the full mixed defect, accumulated in extended precision using the same factors, gave 7.85369 × 10⁻⁶ Pa. The maximum continuity defect fell from 1.53 × 10⁻¹⁹ to 1.65 × 10⁻²³ m². All paths were recomputed with this correction and the original 10⁻⁴ Pa comparison. The earlier unrefined ordering is preserved at `2de634d39`.
3. **Unloaded transfer.** The mixed reference accepts the transferred zero-force state within tolerance. A 60-digit sum of ∫(Ht₀/G−A₀)/(1+H) dr divided by ∫F dr/G gives −1.06425512 × 10⁻⁹ and −1.06411760 × 10⁻⁹ Pa from the actual fixtures. Both signs and magnitudes are reproduced by the native C++ returns. The endpoint diagnostic now takes a Newton correction even for a nonzero force below its absolute stopping threshold. At exact continuum rest these speeds vanish. The minute numbers in the hold are a property of the transferred data. Direct energy differences between binary64 exports and the wide donor retain a small rounding offset.

~~~text
refactoring/phase-field-fault/results/first-coupled-damage-increment/data/unscaled.txt
refactoring/phase-field-fault/results/first-coupled-damage-increment/data/pressure-ordering.csv
~~~

## Tests and data conventions

All norms are maxima over the named rows unless a solver norm is indicated. The mixed reference uses a 2 × 10⁻¹⁸ stopping threshold after division of mechanical and station equations by G. The driver uses 2 × 10⁻¹⁷ on free mechanics, and both use the dimensional phase tolerance from the contract. The reference factors its own mixed matrix. The driver uses the original direct backend and its 8 × 10⁻¹³ condensed relative tolerance. Cost per case is for this serial verification fixture, including construction and repeated assembly. It does not predict production throughput.

| Comparison | Acceptance |
|---|---|
| Reassembled free momentum and continuity | below 10⁻¹³, wall displacements and pressure datum exactly prescribed |
| Moving row, negative part of a lower reaction, agreement of full rows | below 10⁻¹⁰ Δx/3 J/m, including intact tests for the comparison |
| Projected phase defect | below 5 × 10⁻¹⁰ with the actual Bernstein test mass |
| Stage compatibility and variation recurrence | below 10⁻¹⁵ m integrated, below 10⁻¹⁶ local variation |
| C++ vs mixed fields | below 10⁻¹⁴ m in u, 10⁻⁴ Pa in p, t and f, 10⁻¹¹ in coefficients, 10⁻¹³ in A and variation, 10⁻¹⁴ s in age |
| Positive change classification | same coefficients above 10⁻¹². Test every zero for an increase of any size |
| Signed rate, added slip and added travel | same sign and relative difference below 10⁻⁷ at every loaded station. Holds use the separate inventory calculation |
| Surface, bulk, spring and product-rule identity | below 10⁻⁹ J/m. Test finite-step defect separately with successive magnitude ratios between 3.9 and 4.1 |
| Condensed directional derivatives | below 2 × 10⁻⁷ in each output block, normalized by maximum absolute analytic action in that block |
| Fixed-U reduced energy derivative | relative error below 10⁻⁶ at a tested centered difference size |
| Retry | exact binary equality of all four private half-step and endpoint frames against clean replay |

The derivative runs use distinct mechanical and phase directions at the single-step equilibria, including both frictional stages. Phase perturbations scale with the distance above the current obstacle. The action uses the assembled borders to eliminate δf, and differencing uses fresh signed returns or prescribed-U equilibria. The complete unmasked physical rows include constrained reactions. Reducing the finite-difference size eventually increases cancellation error. The test covers the full derivative at the sampled states. These speeds are too small to discriminate removal of the age sensitivity alone.

* `paths`, `stages` and `work` are respectively one row per history, accepted private stage and full increment. Work, energy and potential differences use J/m. The hold has no same-load frozen comparison in the potential column. Load is dimensionless. `positive_m` and `negative_m` are extrema over cuts of integrals of the two signs of local ΔA. `omitted_m` is the largest signed cut error in magnitude if (Fᵢ−Fₙ)yₙ is omitted at the computed fields. `reflection_*` compares the solved endpoint to twice the midpoint minus the parent, applicable only to frictional runs. `mid_limit` and `end_limit` are diagnostic Δt |V|/Dc. The configured threshold is .25. They never change the path.
* `errors` reports maxima across all private stages against the mixed solution. `measured_row_J_m` tests the exported stress against the reported C++ phase row. Relative columns are blank for the locked and unloaded cases. `refinement` compares endpoints and coincident midpoints at **equal loads** with the eight-part static sequence. `slip_vs_8` measures a difference divided by the peak added slip on the eight-part path with the same law. It is not a continuum error bound.
* `frozen` compares the ordinary path and the private locked frozen repeat against the mixed equations. `release` counts coefficients above 10⁻¹² which were outside the negative frozen screen. Its intact error is the largest lost row in J/m upon deleting the intact-point driving term. `map` has cell means. `cut` and `profile` retain native normal and strike records. Distances are in metres. Local shear is dimensionless.
* `iterations` retains corrections, linear solves including re-bindings, raw convergence measures and time per stage before derivative tests. `bound` is the maximum dimensionless weakening estimate over trials of the stage. `cost` adds ordinary frozen solves, counts residual polishes using existing factors, and measures wall seconds for each ASPECT invocation. The Linux child-process high water mark in KiB can include earlier groups in the same Python launcher. `reference` records the independent solve costs. `derivatives` and `potential` retain all perturbation sizes. The failure extracts and ordering comparison document exploratory runs outside the main replay.

~~~text
refactoring/phase-field-fault/results/first-coupled-damage-increment/data/paths.csv
refactoring/phase-field-fault/results/first-coupled-damage-increment/data/stages.csv
refactoring/phase-field-fault/results/first-coupled-damage-increment/data/work.csv
refactoring/phase-field-fault/results/first-coupled-damage-increment/data/errors.csv
refactoring/phase-field-fault/results/first-coupled-damage-increment/data/refinement.csv
refactoring/phase-field-fault/results/first-coupled-damage-increment/data/iterations.csv
refactoring/phase-field-fault/results/first-coupled-damage-increment/data/cost.csv
refactoring/phase-field-fault/results/first-coupled-damage-increment/data/derivatives.csv
refactoring/phase-field-fault/results/first-coupled-damage-increment/data/potential.csv
~~~

## Recorded attempts

The table archive used the replay commands above in stages. The weakening hold is `hold` and the strengthening repeat is `hold_strength`. The latter used the same reference script with `--modes hold_strength`. In the ordinary build the accepted frozen records agree exactly on both loaded grids and the coarse strengthening hold. Signed weakening was replayed with the saturated-cell rejection at both resolutions. Consistency checks repeated after formatting and tightening the zero-force diagnostic gave byte-identical loaded frames in the one-step frozen, locked and strengthening cases and the two-step weakening replays. Both holds were repeated after tightening the diagnostic.

The independent scaling control changes only `const double scale=std::sqrt(s.G/s.Kf)` to `const double scale=1.` in a scratch copy of the final driver, retaining homogeneous elimination. On 8 × 32 the same correction still failed, first at Q2 row 914. Its final condensed relative residual was 3.15143 × 10⁻¹² after three polishes. Restoring the test scaling gave 1.55937 × 10⁻¹⁴. Neither experiment changes the linear solver or its tolerances.

Two ASPECT processes exited with signal 15 during verification. The logs show no failed equation at termination. The cause is unknown. The isolated final-build repeat on the fine grid was rerun in a fresh directory and all three single-step files matched. The original fine strengthening invocation completed the frozen, all locked and 1, 2 and 4 strengthening histories. The eight-part attempt was discarded in full. Restarting **only that history** from transfer with `strength 8` in the driver job list reproduced the first complete step byte for byte (2,021,664 bytes). Its reported output uses all 16 frames of the new run. The completed paths share no input state. No partial stage is used as a restart.

The fine strengthening cost line combines the logs of the completed paths, through `Completed private path 16-strength-4` and then the full fresh invocation. The two ordinary frozen calls are both counted. The first process lacks a normal exit record. Wall time for that invocation uses its log creation to last write (2,032 s), including the interrupted work. RSS for that group is the observed high water mark of the recovery invocation alone. Discarded work adds 26 logged factorizations to the counts for completed paths. Reproduction without interruption requires a single invocation for that group. Exploratory runs, the independent repeats and template compilation are outside the main path cost table.

~~~text
refactoring/phase-field-fault/results/first-coupled-damage-increment/data/interruption.txt
~~~

## Delivery checks

| Over the completed private paths | 8 × 32 | 16 × 64 |
|---|---:|---:|
| Corrections per coupled loaded stage | 4 | 7 |
| Largest delivered condensed relative residual, including the accompanying frozen solves (limit 8 × 10⁻¹³) | 6.612 × 10⁻¹³ | 7.876 × 10⁻¹³ |
| Free momentum reconstructed from t (m) | 2.583 × 10⁻¹⁹ | 1.407 × 10⁻¹⁹ |
| Continuity (m²) | 6.134 × 10⁻²³ | 4.142 × 10⁻²³ |
| Maximum integrated mismatch from exported A (m) | 1.568 × 10⁻²¹ | 1.138 × 10⁻²¹ |
| Minimum loaded lower reaction (J/m) | 2.522 × 10⁻⁴ | 2.082 × 10⁻⁴ |
| Minimum hold lower reaction (J/m) | −1.318 × 10⁻¹² | −3.384 × 10⁻¹³ |
| Allowed negative part (J/m) | 4.167 × 10⁻¹² | 2.083 × 10⁻¹² |
| Best fixed-U energy derivative relative error | 1.69 × 10⁻¹⁰ | 1.25 × 10⁻⁹ |
| Largest weakening bound on trials | 0.596072 | 0.596086 |
| Private factorizations including frozen check, veto and retry | 325 | 568 |
| Sum of stage solve times before derivative audits (s) | 528 | 4,168 |

The largest midpoint and diagnostic endpoint slip fractions were 1.021 × 10⁻²⁸ and 2.280 × 10⁻²⁸. Neither triggers the .25 warning. In the private computations the only deliberate rejection was the injected failure per grid. Ordinary ASPECT did not reject a timestep. No Krylov iterations were used. The dimensionless weakening estimate controls the fixed-phase response only. The cost and the tiny slip here do not qualify a general production algorithm.
