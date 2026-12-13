# Following one fault Newton correction

The clean tracked baseline was `b76836edd6b3e2c616a888f1eb100ef3be179ec5` on `experiment/nodal-cohesive-friction`. Local plans, results and checkpoints stayed in place. Commit `6b105bcb2` pairs errors with tolerances. The second commit exposes the order of the cohesive solve. [Reproduction commands](REPRODUCE.md) cover this revision and each candidate.

## Reading order

**Before.** From `Simulator<2>::solve_coupled_fault_newton` follow `advance_step → solve_stage`. Distinguish `x` from `stage`, then trace four scalars from the cohesive ledger or the mature bulk and section calculations into `FaultNewton::Residual`. The cohesive recovery loop and the predictor bookkeeping interrupt the sequence.

**After.** Follow [dispatch](../../../../source/simulator/solver_schemes.cc#L859) → [advance_step](../../../../source/simulator/solver/growing_fault_step.cc#L469) → [solve_cohesive_mechanics](../../../../source/simulator/solver/growing_fault_step.cc#L251). Read the [callback contract](../../../../include/aspect/simulator/solver/fault_newton.h) beside [iterate and line_search](../../../../source/simulator/solver/fault_newton.cc). For the equations, start at [CohesiveFaultSystem](../../../../include/aspect/simulator/solver/phase_field_fault_assembly.h) and [assemble](../../../../source/simulator/solver/phase_field_fault_assembly.cc#L450). For one linear correction, see [solve_prescribed_rows](../../../../source/simulator/solver/fault_stage_linear_solver.cc#L267).

The shared driver takes two read-only error and tolerance pairs. The signed vectors stay in the formulations. Each finite error must be at or below its own target. Trial merit is their maximum scaled error, using machine epsilon for a zero denominator only in ranking. Either nonfinite error gives infinite merit.

| Measure | Computation | Absolute target |
|---|---|---|
| Cohesive mechanics | `finish_residual` computes the Euclidean norm of free scaled velocity and pressure rows. Direct uses imported rows, distributed sums squares over owners. | ASPECT nonlinear tolerance ($10^{-11}$ in the signed runs) |
| Cohesive phase | The same operation takes the maximum of $\lvert b_i-\mathrm{clamp}(b_i-r_i/m_i,l_i,u_i)\rvert$ over Bernstein rows, with assembled gradient $r_i$ and basis mass $m_i$. | $10^{-7}$ |
| Mature bulk | [bulk_residual](../../../../source/simulator/solver/mature_fault_newton.cc#L129) takes the constrained Stokes norm $\lVert b(V)-Ax\rVert_2$. | $\max(\mathrm{minDouble},\,tR,\,64\epsilon L)$ with nonlinear tolerance $t$, $R=\max(\mathrm{initial\ bulk\ norm},\mathrm{slip\ load\ norm})$ and incoming load norm $L$ |
| Mature section | [SectionLinearization::norm](../../../../source/simulator/solver/fault_section_balance.cc#L469) takes the largest absolute force error divided by its local scale over free vertices. Prescribed and active floor rows retain their reactions. | $\max(64\epsilon,\min(10^{-12},t))$ |

Here $\epsilon$ is machine epsilon and `minDouble` is the smallest positive normal double. The cohesive `Balance` carries the two computed errors on each evaluation. Only recovery at converged fields supplies the complete record of work and energies (J/m), with the installed correction count added before handoff. The mature `SectionBalance` owns signed forces and their rate tangent. Its normalization and Picard startup are unchanged.

### Search and acceptance

A correction starts with the retained fields. The cohesive caller requests a linearization while budget remains, then forms a direction on prescribed rows. Every fraction starts from the same fields and immutable midpoint parent. A converged trial qualifies immediately. Otherwise an inadmissible evaluation or insufficient decrease leads to a halving while one remains. A qualifying trial is saved before any eligible alternative. Installing the best fields completes one correction. Even at the limit, the driver evaluates those fields again. The cohesive search uses strict sufficient decrease with up to 12 halvings. The mature search accepts equality with up to 24 halvings and just one direction. The mature caller retains the matching Stokes load and section tangent.

The full interval is $2h=\Delta t$. Recovery at the converged midpoint checks both errors and the signed work identity. The independently projected shear increment divided by $2h$ must reproduce $MV$ to $10^{-13}\,\mathrm{m^2/s}+10^{-11}\|MV\|_\infty$. The provider needs the raw endpoint before outgoing transport. The material holds trial history and diagnostics until the Simulator permits publication. Only the [accepted timestep](../../../../source/simulator/core.cc#L2513) promotes a numerical phase guess and triggers [material acceptance](../../../../source/material_model/phase_field_fault.cc#L208). The checkpoint layout and export headers are unchanged.

## Evidence

| Verification | Baseline | Convergence commit | Physical order commit |
|---|---:|---:|---:|
| Unit cases / assertions passed | 82 / 3,394 | 83 / 3,422 | 83 / 3,422 |
| Shared Newton cases / assertions passed | 2 / 81 | 3 / 109 | 3 / 109 |
| Scoped CTests passed | 12 / 13 | 12 / 13 | 12 / 13 |
| Matching replay CSVs | 314 reference | 310 exact + 4 timing only | 310 exact + 4 timing only |
| Matching decision logs | 38 reference | 38 | 38 |

The only CTest failure was `pressure_constraint`. At step zero the absolute differences from the repository reference were 2.5e−6 Pa for minimum pressure and 2.0e−6 Pa for average pressure. Both candidate tables match the baseline byte for byte and the failure diagnostics agree after removing only the run directory. The checkout formatter (AStyle 2.04) required no further edits on changed lines. Whitespace checks passed.

For each candidate the original verifier compared fields, native records, signed slip, ages, work, convergence, line search decisions, solve counts and retries against the same baseline. All four mature statistics files were identical. The 19 cohesive work reports contain five attempts with one direction and fourteen with two successive corrections. Every direction here was a primary direction with one prescribed solve. No positive or provisional directions were attempted and there were no cohesive backtracks.

The final candidate also passed both mature Newton drivers, the hanging-node actions and the two pressure checks. All 334 supplementary CSVs were byte-identical to the retained baseline. The pressure control resolved 102 Pa at midpoint and 106 Pa at the endpoint.

The [callback tests](../../../../unit_tests/fixed_fault.cc#L189) exercise the real shared driver. With one correction allowed, relative to a unit target and zero secondary error, the retained error 4 goes to 6 at full length and 0.8 at half length. There is one halving, one installation and a final residual-only check. A separate test starts at 8 and saves 2 at a quarter step. The alternative exhausts all three fractions, leaving 2 as the next base. The following correction reaches zero. Four halvings and two installations are counted across three directions. These are deterministic driver tests. None of the physical cohesive attempts needed a halving.

### Physical replay

One thread per rank. Entries separated by a slash give the one- and two-rank results. The maximum true residual is taken over the reported linear solves including continuity projection when reported. All eight fixed-phase cases reached the 10 ms endpoint. The free-row linear budget is $8\times10^{-13}$. The projected phase error and phase work are zero. Coincident bounds fix every phase increment. The replay exports the projected error and work. It does not resolve individual bound reactions.

| Mesh, solver | Installed corrections | FGMRES iterations per correction | Maximum true relative residual | Final free mechanics | Frictional work (J/m) |
|---|---:|---|---|---|---:|
| 64 × 32, distributed, either sense | 1 | 61 / 59 | 1.00641e−13 / 1.31490e−13 | 9.87554e−18 / 9.86538e−18 | 0.361818916 |
| 16 × 8, direct | 2 | UMFPACK | 5.47155e−16 / 5.51019e−16 | 3.15235e−17 / 3.15338e−17 | 0.342516378 |
| 16 × 8, distributed | 2 | 46 then 47 on each layout | 1.28924e−13 / 1.07162e−13 | 3.16072e−17 / 3.13684e−17 | 0.342516378 |

The [phase bounds check](bounds.py) interpolates each exported Q2 polynomial on 16 × 16 subcells at initialization and after the step. A coarse coefficient reaches −0.0103564. The subcell hulls enclose the **field** between −3.26e−19 and 0.014717 on the coarse mesh and between −2.17e−19 and 0.04 on the fine mesh, within the existing $128\epsilon$ allowance. The independent check uses polynomial sampling and inversion of a three-point interpolation matrix.

The independent moment sum on the four coarse cases uses the exported area weights, native signed shear, analytic straight-line basis and consistent mass. The largest discrepancy is 8.68e−18 m²/s or less, at a moment scale of 0.01168 m²/s. The comparator also checks signed slip, resistance moments and work. A cubic law substituted through the resistance interface gives a maximum moment defect of 1.14e−13 Pa m.

The mature transient with 5 s steps uses 38 corrections over 12 accepted steps. Its maximum differences from Picard are 1.98e−6 Pa in traction, 1.26e−14 m/s in slip rate and 1.71e−9 s in age. The existing limits are 1e−4 Pa, 2e−13 m/s and 1e−7 s. Recorded iteration totals for nonlinear / Stokes / velocity / Schur are 38 / 421 / 839 / 420 for Newton and 26 / 254 / 254 / 253 for Picard.

| Frozen mature section test on both layouts | Corrections | First linearized prescribed reaction (Pa m) | Result |
|---|---:|---:|---|
| Full | 6 | +0.0141553445272 | Converged |
| Damped | 5 | −0.00560773287396 | Converged |
| Blocked | 0 | Original reaction −0.466931272805 | Zero admissible fraction, failed as required |

The Picard section probe compares against dense rows to 3e−12 Pa m and requires the final free error at or below 64 machine epsilons. Its damping follows the speed constraint and is separate from the shared Newton line search.

### Rejection, restart and scope

- The one-correction exhaustion reached a final mechanics error of 9.6891e−9 against 1e−11. Initialization was unchanged and the failed positive-duration step wrote no accepted records.
- A completed signed attempt was vetoed. Repeating it produced the same CSVs as the clean run. Resuming the baseline 10 ms generation produced the same 20 ms nodes, ages, balance, FE fields, native points and returned shear as uninterrupted integration. Mature curved and fitted restarts also passed.
- The 5 s mature attempt from 55 s failed with a three-correction limit. The retry accepted two 2.5 s steps. Its age and slip history matched the clean schedule byte for byte, including independently integrated increments. Retry and clean iteration totals were 43 / 474 / 945 / 473 and 40 / 441 / 879 / 440.
- Frozen production makes prediction and the positive phase direction ineligible. Source review covered first-direction classification, retaining the best trial's free rows and restarting cold without either guess. The callback tests exercise selection between directions. They do not validate evolving damage, its phase predictor or its coupled convergence.
- The external `PrescribedCohesiveCurve::stage_curve_endpoint` callback still uses “stage” as a verb for holding a pending sample. Renaming that virtual method requires a plugin API decision and changes to overrides. `PhaseFieldFault::stage_cohesive_endpoint` likewise queues material data. The numerical stage names of the linear backends remain. The refactor changes branch-local solver types, with no changes to release Simulator dispatch, material archives or output schemas.
