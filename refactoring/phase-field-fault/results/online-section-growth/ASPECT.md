# First ASPECT increment · straight finite seed

**Proposed target.** Run the split flat to 8 µs from an ordinary parameter file. Keep the frozen example and both existing linear backends as regression controls. Start with the fixed Cartesian grid, a supplied horizontal line and a finite **damaged** disk. The first port can know the straight continuation. Preserve active material labels permanently. No transport, moving mesh or trajectory choice is needed.

**Call path today.** `Simulator<2>::solve_coupled_fault_newton` calls `GrowingFault::advance_step`. Its cohesive solve uses `CohesiveFaultSystem`, `FaultNewton::iterate` and fixed-row corrections. The stationary branch caches cut shapes, gathers moments and solves signed returns. Endpoint recovery currently extrapolates from a frozen-phase solve. The material stages one trial. After time-step selection, `Simulator::run` emits `post_accept_timestep` only on acceptance. `PhaseFieldFault` then calls `CohesiveCurveHistory::accept_endpoint`.

**What moves.** The private `FirstDamage` postprocessor uses `post_nonlinear_solver` to wrap an untouched parent. Stage 16 `Strip::assemble` supplies the evolving local fraction, full shear change, phase force, consistent coupling and prescribed-slip return. `solve` demonstrates two equilibria. Its repeated strip profile, positive-compliance assertion on every cut, single-rank indexing, jobs file and private clock cannot serve a finite disk.

1. Extend the ordinary stationary provider with disk/relaxation data, straight rule, physical age and shear ramp. Use the 19D flat parameters. Replace the example's prestress and body forcing with zero initial stress and the compatible affine wall lift. Preserve the existing frozen default. Choosing evolving phase currently fails parsing. Qualify that combination narrowly after the following work.
2. Keep DG preparation and both SIP face terms with phase operators. Keep all bulk cells, wall tests and fixed pressure gauge. Give the stationary layout owned quadrature groups keyed by physical panel and point, the material state only formed records. For this small straight case simply evaluate all intact margins. Localize both tips collectively with the original row normalization and tie rule. Never divide by zero compliance. Carry low-side permissions to the outgoing midpoint.
3. Put the Stage 16 residual and tangent in stationary assembly. Reuse `solve_signed_cut`, distributed moment sums, constraint handling and the prescribed-row solvers. Evaluate midpoint and endpoint through the same nonlinear driver with successive lower obstacles. Replace extrapolation for this path with a second constrained equilibrium at the midpoint slip increment doubled. Check the full residual and work before staging.
4. Use the time-stepping repeat mechanism for a shorter event interval. Keep the original target, accepted clocks, native A, phase and bounds intact on veto. At acceptance publish both stages, old and new station histories and pending permissions together. Version the stationary save/restore record with physical IDs, birth times, next target, law/rule signature and native values. Rebuild geometry by cell identity on repartition. Check a pending restart, veto after activation, 1/2 ranks and both backends.

**Oracle.** Match the online flat steps 88–89 and 108 to the native split-flat reference. Require rows 3689, 3768, 4007 and 4086, two new 16-label columns at 5.736849293 µs, positive outgoing capacity, and peak added station slip near 0.946 µm by 8 µs. Deliberately age on exposure or drop one tied column. Reject both. Keep the 16D hold separately.

**Later curved port.** Assemble the background Q2/Q1, DG faces, loads and disk in physical coordinates independent of the guide. Intersect material normal rays with actual background cells, split at faces and guide joins, evaluate FE shapes by inverse cell maps, and ensure unique distributed ownership and positive tube Jacobian before forming a section. Test clipped lengths, shared traces, work transpose, old-label invariance and entry under independent bulk, strike and normal refinement. The current mapped bulk cannot supply that evidence.

### Source landmarks

```text
benchmarks/growing_fault/stationary_cuts/stationary.prm
benchmarks/growing_fault/stationary_cuts/loading.cc
refactoring/phase-field-fault/results/first-coupled-damage-increment/first_damage.cc
refactoring/phase-field-fault/results/first-coupled-damage-increment/strip.h
refactoring/phase-field-fault/results/first-finite-slip-damage/finite_slip.cc
source/simulator/solver_schemes.cc
source/simulator/solver/growing_fault_step.cc
source/simulator/solver/phase_field_fault_assembly.cc
source/simulator/solver/stationary_cut_assembly.cc
include/aspect/material_model/phase_field_fault/stationary_cut_history.h
source/material_model/phase_field_fault/cohesive_curve_history.cc
source/material_model/phase_field_fault.cc
source/simulator/core.cc
```
