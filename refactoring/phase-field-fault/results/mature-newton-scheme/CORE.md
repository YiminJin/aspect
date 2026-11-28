# Scheme dispatch and release controls

The global parameter reader already resolves the two single-advection names to distinct enums. Once the simulator has created and parsed its material, the mature model can identify its mechanics from the enum and any explicitly supplied legacy value. Its operator is available at this point, before assembler selection or timestep dispatch. Growing strip mechanics return no mature operator.

| Source entry | Responsibility and check |
| --- | --- |
| `PhaseFieldFault::parse_trace_parameters` in `source/material_model/phase_field_fault.cc` | Resolves the global scheme, rejects explicit conflicts and checks geometry, field methods and physical stress transport. The no-advection compatibility route retains its zero field stages. The startup diagnostics and valid/invalid decks are exercised by the dipping-fault test. |
| `Simulator` constructor in `source/simulator/core.cc` | Material parsing precedes the choice of the stock viscosity-derivative Newton handler. Mature Newton receives the ordinary constrained Stokes matrix and pressure-mass preconditioner. The existing `Simulator::set_assemblers` in `source/simulator/assembly.cc` uses that choice and the material adds its projected stress load at the existing signal. The fixture inspects the actual registered assemblers. The nonlinear channel control exercises the stock Newton handler. |
| `solve_single_advection_iterated_newton_stokes` in `source/simulator/solver_schemes.cc` | Advances the temperature and composition stages, dispatches once to the configured mature correction, and returns its completion signal. Growing retains its separate midpoint call. Picard uses the ordinary shared Picard loop. The legacy no-advection entry and the canonical Newton entry call the same `solve_stokes_by_mature_fault_newton`. The heated, rejected and retried specimen counts field and mechanics completions per attempt. |
| `StokesSolver::solve_mature_fault_newton` in `source/simulator/solver/mature_fault_newton.cc` | The [reviewed correction](../mature-newton/operator.md) still uses physical pressure for the section force, scaled pressure for the distributed Stokes correction, and the projected slip derivative in momentum. Line search operates on the attempted state. The existing post-accept hook publishes after the repeat decision. The one-/two-rank Jacobian, common parent, cutback and BP3 comparison exercise those consumers. |
| `SimulatorAccess::get_newton_handler` in `source/simulator/simulator_access.cc` | A Release caller requiring the stock viscosity-derivative handler now receives a diagnostic if the chosen mechanics supplies its own tangent. The ordinary channel control includes the stock `spd factor` visualizer. Selecting that visualizer with mature Newton exercised the diagnostic. |

The assembler interface alone cannot implement this selection. The simulator chooses the handler before creating its assemblers, and the global scheme owns field scheduling and the mechanics completion signal. The two routes share the existing section state, Stokes blocks, scaling and Krylov solver. The selection adds no per-cell or per-rank numerical state.

## Reproduce the non-fault control

The existing ASPECT single-advection nonlinear channel uses its `simple nonlinear` benchmark material and `spd factor` visualization. Each installation supplies its own DSO. Start from the repository root with a fresh comparison directory. On this machine the old and new prefixes were `build-mature-newton/install` and `build-newton-scheme/install`.

```sh
set -eu
ROOT=$PWD
OLD=$ROOT/build-mature-newton/install
NEW=$ROOT/build-newton-scheme/install
WORK=$ROOT/build-newton-scheme/stock-replay
mkdir "$WORK"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 DEAL_II_NUM_THREADS=1
for run in before after; do
  if test "$run" = before; then prefix=$OLD; else prefix=$NEW; fi
  mkdir "$WORK/$run"
  cat > "$WORK/$run/case.prm" <<PRM
include $ROOT/tests/benchmarks/nonlinear_channel_flow_velocities_single_advection_Newton_Stokes.prm
set Output directory = output
set Additional shared libraries = $prefix/benchmarks/newton_solver_benchmark_set/nonlinear_channel_flow/libsimple_nonlinear.release.so
PRM
  (cd "$WORK/$run" && "$prefix/bin/aspect-release" case.prm > run.log 2>&1)
  rg 'Newton system information|Relative nonlinear residual|Switching from defect correction' \
    "$WORK/$run/run.log" > "$WORK/$run/iterations.txt"
done
cmp "$WORK/before/iterations.txt" "$WORK/after/iterations.txt"
cmp "$WORK/before/output/statistics" "$WORK/after/output/statistics"
for file in "$WORK"/before/output/solution/*.gnuplot; do
  rg -v '^#' "$file" > "$WORK/old-field.txt"
  rg -v '^#' "$WORK/after/output/solution/${file##*/}" > "$WORK/new-field.txt"
  cmp "$WORK/old-field.txt" "$WORK/new-field.txt"
done
ctest --test-dir build-6b/release --output-on-failure -j1 \
  -R '^(unit_tests|growing_fault|layered_fault_traction_step|layered_moving_fault)$'
```

Both single-rank executables ran on a 256-cell mesh through 4 s. The 39 reported iteration/switch/residual lines matched exactly, including 12 reports with Newton derivative scaling factor one. Accepted statistics and all 1,024 physical rows in each of the three visualization files matched byte for byte. The gnuplot file headers record the wall-clock write time.

The growing midpoint, moving Picard and traction-step CTests passed. The unit suite passed 3,262 assertions in 75 cases. An additional one-rank check used the public curve at initial refinement 2 and end time 0, selected the global Newton scheme, and enabled `visualization` with `List of output variables = spd factor`. The computed mature solve reached visualization, which diagnosed that this operation requires ASPECT's viscosity-derivative Stokes solver.
