# Retain the two errors of the installed iterate

At e15225580 the only production change is Newton bookkeeping on this branch. Read the [callbacks](../../../../../include/aspect/simulator/solver/fault_newton.h) and [loop](../../../../../source/simulator/solver/fault_newton.cc) first. [Normal entry and state owners](../../../IMPLEMENTATION.md) cover the full step. No release Simulator edit or new installed type. The neighboring ASPECT nonlinear loop uses SolverControl for reporting but lacks a two-measure search across several qualifying directions.

The two callers already supplied the same mathematical object. At a particular field and the same incoming parent each error must be finite and pass its own absolute limit. Merit is the larger ratio. The old cohesive callback assembled those equations again after installing an already tested trial, even assembling its Jacobian when the trial had converged below the cap. Mature carried a second copy of its bulk error and recomputed the retained section norm. Now the shared loop evaluates once initially, retains the selected pair by value across scratch overwrites, reports it and checks it after installation. The values are assignable together. A further cohesive correction still builds its own Jacobian and rows. A noninitial success saves one full cohesive assembly, including the Jacobian unless at the iteration cap. No change to the number of prescribed solves. No timing speedup assumed.

Simulator dispatch continues to use advance_step → solve_cohesive_mechanics or prepare_mature_stokes_stage → solve_mature_fault_newton. Cohesive mechanics retains its scaled bulk norm, projected gradient limit 1e−7, strict search, possible second direction and free-row guesses. Endpoint recovery reassembles and checks both tests plus signed moments before staging the material endpoint. Mature retains constrained Stokes and free section force, one direction, inclusive decrease, velocity lift, pressure and matching section tangent and load. Only acceptance publishes. Picard, midpoint age, Maxwell reflection, transport, restart and tolerances are unchanged.

## Evidence

Before implementation the new unit experiment used the old evaluate_current callback to count recomputations. The quarter-step won over a second direction. Both errors agreed but the callback ran three times instead of once (four of five checks passed). The installed regression distinguishes the entries (1.5, 2) from the later (1, 3). A second correction converges exactly at the cap. The focused Newton filter now passes all 86 assertions in four cases.

| Check | Result with ordinary transport |
|---|---|
| Normal Release suite | 3490 assertions in 86 tests. Focused cohesive/mature/signed on 1 and 2 ranks passed 18 tests each |
| Matched histories | 98/98 CSVs identical. Curved Picard and fitted/retried histories, rate constraints, signed curve continuous vs resumed 10–20 ms. The translated Picard speed floor repeats the baseline rejection |
| Linear backends | Static direct, one correction, true relative residual 2.20e−16. Signed positive distributed, 61 FGMRES iterations, true 1.01e−13 vs 8e−13, endpoint mechanics 9.88e−18. No backtracks or cuts. CSVs unchanged |
| Signed checks | Stationary, reflected sense, retry and dashpot pass. All paired output CSVs identical to baseline. Sharp DG still exits 1 on both layouts for the same four physical failures plus zz/xy in the paired check |
| Mature controls | Deep reactions .352245, .642290, .321468 Pa m at initialization. Relative free force 1.60e−13 vs 1e−12. Both prescribed and speed-floor tests passed. Hanging patch 213 rows on one rank, centered tangent error 1.73e−13, returned equilibrium 6.82e−15 |
| Pressure, phase, restart | Quadratic datum 102 Pa midpoint vs 106 endpoint at .1 s, 100.75 vs 102 after retry at .05 s, 0 Pa error over 860 Q8 samples per step. Closure/restart guards, first/last/static phase handoffs and retries passed |
| Scoped CTest | 12/13 including fault-disabled explicit_dg_compositions. pressure_constraint statistics line 20, field 13, 76.1249075 vs 76.1249100. Both normalized files and differences match the SDK. References preserved |

## Reproduce

Use the overnight environment, production source e15225580 and the final result scripts. Retain the 4B SDK controls in the same scratch directory, or run the controls line first in fresh scratch. [build.py](build.py) recompiles the actual CMake unity units 54, 53, 52 and 0 with their Release commands and replaces each object in the original link. The compiler emitted the existing Trilinos Kokkos inlining warning in unit 54. No transport probe in this link. SHA256 of the tested executable 45396fb8ab742a25cf8576a045bf99e256a08e975d10b24f2797b6a07325ea3a. [verify.sh](verify.sh) uses the Stage 4A command blocks to avoid a second set of control definitions.

~~~bash
test -d "$w/prod" || bash "$three/production/controls.sh" "$sdk" "$w/prod"
python3 -B "$g/4c/build.py" "$b" "$w/final"
for group in baseline ctest candidate controls; do bash "$g/4c/verify.sh" "$w" "$group"; done
p=benchmarks/growing_fault/nodal_friction
pilot=$sdk/pilot/libnodal_pilot.release.so
python3 -B "$p/run.py" "$sdk/aspect-release" "$pilot" "$w/direct-old" --mode static --cells 16 --solver direct
python3 -B "$p/run.py" "$w/final/aspect-release" "$pilot" "$w/direct-new" --mode static --cells 16 --solver direct
for f in "$w/direct-old/output/"*.csv; do cmp "$f" "$w/direct-new/output/$(basename "$f")"; done
"$w/final/aspect-release" --test 'Fault Newton*'
~~~
