# Per-field SSPRK3 selection

The Release executable used here contains the selector removal on top of `a58cd87ef`. Its SHA-256 is `a62002e6065e22c7d8d4d11f74b07524c86db3a15bf4bed19414c4e05af5352b`. Each ASPECT process used one numerical thread. Partition checks used two ranks on this machine.

```text
subsection Compositional fields
  set Names of fields = companion, tracer
  set Compositional field methods = field, explicit DG SSPRK3
end
```

For these names, replace the former `set SSPRK3 fields = tracer` with the method line above. In an override that cleared an inherited selection, use `set Compositional field methods = field` for all-implicit advection. The 3-D slab uses `field, explicit DG SSPRK3, explicit DG SSPRK3` for companion, bounded damage and signed tracer. An omitted method still defaults to `field`. Compositional field type, Q2/DG degree and mesh admission checks run after method-list expansion as before. The only solver-core file touched for this change is `source/simulator/parameters.cc`. The ordinary composition stage still advances each scalar or the three named mature tensor members together.

| Calculation | Measured result |
|---|---|
| Both 2-D mixed orders | Implicit companion coefficients match the all-implicit control. Diagonal composition block counts at 0, 12.5 and 25 ms are (324, 0) in both orders and the all-implicit control, and (0, 0) for the all-explicit pair. Signed tracer nodal error 3.05e−16. Serial versus two ranks differs by at most 1.39e−16. Coefficients match the previous executable exactly for mixed, swapped, default, two ranks and a generic tracer named stress_xy. |
| Invalid input | ASPECT rejects the removed setting with “No entry with name <SSPRK3 fields> was declared in the current subsection”. Wrong number of methods and applying midpoint phase to a generic tracer each hit their own diagnostics. Selected reacting or prescribed tracers, an inadmissible phase mean on one rank, underqualified Q7 velocity and the fictitious empty second owner are rejected in their existing controls. |
| Bounded phase | Retried 2-D and 3-D trajectories coincide with clean coefficients. The 2-D strong-vortex moment is 0.08029762752455 at 12.5 ms, against 0.08030260050417 with refined macrosteps. Constant Q2 phase is preserved exactly. Physical extrema are 0.25 and 0.9 despite a Bernstein coefficient of 1.55. |
| 3-D slab | Upper-slab phase and tracer integrals are 0.18748774999999998 and −0.062512249999999991. Errors are 2.78e−17 and 1.39e−17. The partition carries signed stage-weighted transfers 0.0037375 and −0.0012625. All 162 coefficients per clock agree within 1.94e−16 across layouts. |
| Compatibility | 2-D and 3-D same-basis continuation passes and both mismatch directions fail. The pre-basis writer produces actual nodal checkpoints. 3-D implicit continuation is identical, and switching its signed tracer to SSPRK3 gives 4.44e−16 column error. The protected pre-6A writer uses the slab input from `0d605a75a`; the new reader matches uninterrupted field identities, FE bases and all 162 coefficients at 0, 10, 20 and 30 ms exactly. |
| Mature stress and retry | Receiving-cell Stokes action −0.29364437004440325 Pa m², versus −0.29364437004440386 analytically and −0.3084580370518121 using old receiving-cell stress. The clean/retry stress and labels coincide. On the layered moving run, there is no transport batch at initialization. Each of three positive-duration attempts has one tensor advance, including the rejected 25 ms attempt (two substeps) and its 12.5 ms retry (one). The 3 stress fields and phase each issue one completion per attempt. All nine accepted physical tables match the clean trajectory byte for byte. |
| BP3 | Preserved package SHA-256 `ba1c08dfc171e158f08ec901b68997dd29f5856ea394f507d502a62ab8c12555`. Its canonical full-grid deck validated. Its package plugin was rebuilt against the installed SDK (DSO SHA-256 `0727a5e1fb150c7f569dc2fea255e7098f0d1e4e09dfd2db3820c5e96458f884`). The two-rank crop completed two restarts through 9687.713629712427 s. At five clocks, 16 label records and 5,552 native patches per frame matched the saved transport-on package exactly, including the individual stored physical stress components. The four physical steps took 2, 4, 4, 4 Newton corrections and one tensor batch of one substep apiece. |
| Scoped CTest | explicit_dg_compositions, explicit_dg_phase, explicit_dg_phase_statistics and explicit_dg_slabs all passed (23.18 s including test plugin compilation). |

## Replay

Run from the worktree root using a fresh destination. Below, `I` is the Release install with examples and `T` the run and SDK-plugin build root. The earlier executable, its matching probe and saved results remain read-only. Before the build of the separate growing-solver change, the tests above used `build-growing-krylov/selector-install` and `build-growing-krylov/transport`. To refresh the installed parameter files and scripts only, use the parent install rule with `cmake -DCMAKE_INSTALL_COMPONENT=examples -DCMAKE_INSTALL_LOCAL_ONLY=ON -DCMAKE_INSTALL_PREFIX="$I" -P build-6b/release/cmake_install.cmake`.

```sh
ROOT=$PWD
I=$ROOT/build-growing-krylov/selector-install
T=$ROOT/build-growing-krylov/transport-replay
R=$ROOT/refactoring/phase-field-fault
A=$ROOT/build-6a/baseline
S=$I/benchmarks/explicit_dg_transport
MPI=/opt/openmpi/5.0.6/bin/mpiexec
OLD=$ROOT/build-4b/final-capture/aspect-review
OP=$ROOT/build-4b-repair/tests-release
export ASPECT_SOURCE_DIR=$ROOT OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DEAL_II_NUM_THREADS=1
mkdir -p "$T/sdk-plugins"
cat > "$T/sdk-plugins/CMakeLists.txt" <<'CMAKE'
cmake_minimum_required(VERSION 3.13.4)
find_package(Aspect 3.1 REQUIRED HINTS ${Aspect_DIR})
DEAL_II_INITIALIZE_CACHED_VARIABLES()
project(transport_checks)
foreach(plugin explicit_dg_compositions fixed_fault dg_stress_transport dg_stress_spin_order nonlinear_solver_history)
  add_library(${plugin} SHARED "${SOURCE_ROOT}/tests/${plugin}.cc")
  ASPECT_SETUP_PLUGIN(${plugin})
endforeach()
CMAKE
cmake -S "$T/sdk-plugins" -B "$T/plugins" -DAspect_DIR="$I/lib/cmake/Aspect" -DSOURCE_ROOT="$ROOT"
cmake --build "$T/plugins" -j2
cmake -S "$I/benchmarks/layered_moving_fault" -B "$T/layered" -DAspect_DIR="$I/lib/cmake/Aspect"
cmake --build "$T/layered" -j2
python3 -Bu "$S/check.py" "$I/bin/aspect-release" "$T/plugins" "$T/scalar" --mpiexec "$MPI"
python3 -Bu "$S/check_3d.py" "$I/bin/aspect-release" "$T/plugins" "$T/slabs" "$OLD" "$OP" --mpiexec "$MPI"
python3 -Bu "$S/check_compatibility.py" "$I/bin/aspect-release" "$T/plugins" "$T/compat" --legacy-aspect "$OLD" --legacy-plugins "$OP"
python3 -Bu benchmarks/fixed_fault/check_transport.py "$I/bin/aspect-release" "$T/plugins" "$T/stress" --mpiexec "$MPI"
python3 -Bu "$R/replay_6a.py" restart "$I/bin/aspect-release" "$T/plugins" "$T/pre6a-restart" --writer "$A/aspect-release" --writer-plugins "$A"
python3 -Bu "$R/replay_6a.py" moving-retry "$I/bin/aspect-release" "$T/plugins" "$T/moving-group" --layered-plugin "$T/layered/liblayered_moving_fault.release.so"
cmake -S tests -B "$T/ctest" -DAspect_DIR="$I/lib/cmake/Aspect" -DASPECT_BINARY="$I/bin/aspect" -DASPECT_COMPARE_TEST_RESULTS=ON
ctest --test-dir "$T/ctest" --output-on-failure -R '^explicit_dg_(compositions|phase|phase_statistics|slabs)$' -j1

unzip -q "$R/results/unified-stress/bp3-stampede3.zip" -d "$T"
cmake -S "$T/bp3/plugins" -B "$T/bp3/plugins" -DAspect_DIR="$I/lib/cmake/Aspect"
cmake --build "$T/bp3/plugins" -j2
(cd "$T/bp3" && ./plugins/aspect-release --validate production.prm)
python3 -Bu "$R/results/bp3-fresh-start/local_launch.py" "$T/bp3" "$T/two-rank" --ranks 2
python3 -Bu "$R/results/mature-newton-scheme/replay_final.py" "$T/bp3" "$T/two-rank" "$T/dense"
PYTHONPATH="$R/results/unified-stress" python3 -B - "$T" <<'PY'
from pathlib import Path
from compare_package import compare, compare_accepted_steps, check_logs, frames, read, COMPONENTS
import csv
import sys
import numpy as np
old, new = Path('build-unified-stress/package'), Path(sys.argv[1])
compare_accepted_steps(old/'two-rank', new/'two-rank')
check_logs(new/'two-rank', new/'timings.csv')
with (new/'timings.csv').open() as stream:
    counts = [int(row['transport_substeps']) for row in csv.DictReader(stream)]
if counts != [0, 1, 1, 1, 1]:
    raise ValueError(f'Unexpected tensor substeps {counts}')
old_dir, new_dir = [directory/'dense/historical-output' for directory in (old, new)]
compare(old_dir, new_dir, through_step=4)
a, b = map(frames, (old_dir, new_dir))
np.testing.assert_equal(list(a), list(b))
for time in a:
    names = ['stress_'+c for c in COMPONENTS]
    i, x, _ = read(a[time], names)
    j, y, _ = read(b[time], names)
    np.testing.assert_array_equal(i, j)
    for name in names:
        np.testing.assert_array_equal(x[name], y[name])
PY
```

Historical outputs include the name-list inputs used by their producing executables. The current generators use field methods. Only the protected cross-binary replay supplies the historical mixed-basis deck to its identified pre-6A writer.
