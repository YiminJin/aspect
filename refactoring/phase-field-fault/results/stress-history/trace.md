# Prescribed-trace and scalar transport comparisons

The prescribed-trace test integrates a three-component physical stress in Pa over a fixed Cartesian DGQ2 mesh. Upwind fluxes use accepted velocity and the incoming boundary value at the SSPRK stage time. The mature material rotates the arriving parent before the midpoint Stokes solve. At acceptance, the fixture records every in-plane DG coefficient against its component, local basis index and cell, and records material labels with age, slip and speed. The two-cell patch places the jump across the MPI partition. A discrete polynomial trace and signed shared-face integral supply the independent reference.

The checkpoint test uses the existing five-station dipping trace with its 12.5 ms Picard checkpoint and Newton reader. The ordinary DG coefficient postprocessor provides the actual xx, yy, xy coefficients alongside the native quadrature and traction samples. The cross-version continuation copies just generation 02 from the Stage A writer into an empty directory. The two readers compare their published fields at 25 ms. Each fresh or retried path evaluates its physical duration with its own stage-time inflow. At initialization the common zero-duration parent initializes mechanics.

## Constraint fixture

The original initial-corner constraint correctly rejected at initialization. The original late-constraint case failed during its zero-duration Stokes setup. The endpoint-only `initial composition` provider could not satisfy the explicit-stage interface required of every active provider. That failure occurred before any accepted clock, so it could not exercise the intended physical-step constraint. The endpoint-only temperature function has the same interface limitation.

For these cases the DG stress test library now supplies a prescribed-field provider that evaluates the configured indicator and value at the requested stage time. The late case prescribes xx only at the lower-left corner (x < 0.01 m and y < 0.01 m) for t > 0. The temperature case prescribes 301 K on x < 0.51 m without constraining the stress. The checker looks for the matching Release test library in the supplied install's `test-plugins` and `lib` directories and in its sibling `test-plugins` directory. An explicit `--plugin` selects a library elsewhere. If none is available the checker uses the historical input for earlier toolchains. Both revisions used the same fixture. On both one and two ranks, the fresh runs with automatic discovery reproduced the explicit-library diagnostic text, accepted clocks, resolved parameter files and published label files byte for byte.

## Results

Both builds passed the existing physical tolerances. The second column gives the Stage B measurements. The last column compares Stage A and B at the same rank count, solver and accepted clock.

| Check | Measurement | A to B |
| --- | --- | --- |
| Two-cell translation, signed Stokes action at 12.5 ms | −0.29545217683799635 Pa m², independently −0.2954521768379962 Pa m², stale cell −0.31035900913613285 Pa m². Allowed absolute error 2e−11 Pa m². | Exact |
| Two-cell stress and shared-face transfer | Maximum accepted stress error 8.33e−15 Pa. Maximum signed integrated flux error 3.56e−14 Pa m²/s. | All 54 mature output files byte-identical |
| Translation followed by receiving-cell spin | On one rank xy = 0.055984908139818004 Pa, independent value 0.055984908139817526 Pa, reversed order 0.05523738513725088 Pa. Two ranks give 0.05598490813981795 Pa. | Exact |
| Retry after a discarded 25 ms attempt | Recovered 12.5 ms and 25 ms labels, slip, age, rates and DG stresses exactly match clean runs. One- and two-rank clean solutions differ by at most 7.25e−15 Pa in accepted stress (2e−10 Pa budget). | Exact |
| Five-vertex Picard checkpoint at 12.5 ms read by Newton | At 25 ms both readers of the same A checkpoint agree on all 432 DG coefficients (16 cells × 3 components × 9 local values), 144 native quadrature samples, five labels and their age, slip and speed, raw/filtered normal and shear tractions, and work of 4.963548602586e−05 J/m. Maximum sampled stress difference from the uninterrupted Picard solution is 2.79e−14 Pa. | Exact |
| Strong constraints on one and two ranks | Initial stress constraint rejected before publication. Late stress constraint rejected after publishing only t = 0. The temperature-only constraint published 301 K at 12.5 ms. | Identical diagnostics and all six published label files byte-identical |
| Mixed scalar explicit and implicit compositions | Independent tracer nodal error 3.05e−16. Serial versus two ranks differ by 1.39e−16. The smallest implicit-to-explicit endpoint separation is 1.60e−4. | All 58 scalar coefficient/publication files byte-identical |

The finite-data controls on each rank layout detected nonfinite exterior yy at SSPRK stage 2 (4.166666666666667 ms) and nonfinite owned yy at stage 3 (2.0833333333333333 ms), both before a positive-time publication. In the mature checkpoint fixture each attempted sweep emitted five field completions, including the rejected sweep. Newton took 5, 3, and 3 nonlinear iterations across the three clean clocks. Picard took 28, 12, and 12. Both Newton readers used three iterations for the resumed step.

Each positive attempt below called the production tensor operator exactly once. Zero denotes initialization with no DG transport. Counts exclude manufactured calls from the postprocessor that separately verifies the spatial operator.

| Fixture | Rank layout | SSPRK3 substeps in successive attempts, identical A and B |
| --- | --- | --- |
| Two-cell clean Picard / Newton | 1, 2 Picard and 1 Newton | 0, 3, 3 |
| Two-cell rejected first step, then Picard | 1 | 0, 5 (discarded), 3, 3 |
| Receiving-cell spin | 1 and 2 | 0, 3 |
| Five-vertex clean Picard / Newton | 1 | 0, 1, 1 |
| Five-vertex rejected first step, then Newton | 1 | 0, 1 (discarded), 1, 1 |
| Five-vertex checkpoint continuation | 1, A → A, B → B, A → B | 1 |

## Commands

The two SDK prefixes contain each revision’s copy of the benchmark inputs. The comparison launcher accepts both `-n` and `-np` and pins one thread per MPI rank to the same cores in each revision. Build the four tests with ASPECT_SETUP_PLUGIN from `tests/{fixed_fault,dg_stress_transport,dg_stress_spin_order,explicit_dg_compositions}.cc`, using the matching SDK. Each build loads its own coupled Newton probe.

```sh
export PATH=/opt/openmpi/5.0.6/bin:$PATH
export LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export ASPECT_SOURCE_DIR=$PWD OMPI_MCA_accelerator=null
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 DEAL_II_NUM_THREADS=1
w=$PWD/build-history-handoff
d=refactoring/phase-field-fault/results/stress-history
mkdir -p "$w/test-plugins-src"
cat > "$w/test-plugins-src/CMakeLists.txt" <<'CMAKE'
cmake_minimum_required(VERSION 3.13.4)
find_package(Aspect 3.1 REQUIRED HINTS ${Aspect_DIR})
DEAL_II_INITIALIZE_CACHED_VARIABLES()
project(transport_checks)
foreach(plugin fixed_fault dg_stress_transport dg_stress_spin_order explicit_dg_compositions)
  add_library(${plugin} SHARED "${SOURCE_ROOT}/tests/${plugin}.cc")
  ASPECT_SETUP_PLUGIN(${plugin})
endforeach()
CMAKE
cat > "$w/mpi-trace" <<'MPI'
#!/usr/bin/env python3
import os
import shutil
import sys
args = ['-np' if arg == '-n' else arg for arg in sys.argv[1:]]
for option in ('--bind-to','--map-by'):
    if option in args:
        i = args.index(option)
        del args[i:i + 2]
i = args.index('-np')
ranks = args[i + 1]
del args[i:i + 2]
mpi = shutil.which('mpiexec')
pin = 'cores=(8 10); exec taskset -c "${cores[OMPI_COMM_WORLD_LOCAL_RANK]}" "$@"'
os.execv(mpi, [mpi, '--mca', 'accelerator', 'null', '--bind-to', 'none', '-np',
               ranks, 'bash', '-c', pin, 'rank', *args])
MPI
chmod +x "$w/mpi-trace"
for side in A B; do
  p=$w/$side
  cmake -S "$w/test-plugins-src" -B "$p/test-plugins" -DAspect_DIR="$p/sdk" -DSOURCE_ROOT="$PWD" -DCMAKE_BUILD_TYPE=Release
  cmake --build "$p/test-plugins" -j1
  cmake -S benchmarks/layered_moving_fault -B "$p/layered" -DAspect_DIR="$p/sdk" -DCMAKE_BUILD_TYPE=Release
  cmake --build "$p/layered" -j1
  taskset -c 8 python3 -Bu benchmarks/fixed_fault/check_transport.py "$p/prefix/bin/aspect-release" "$p/test-plugins" "$p/mature-transport" --mpiexec "$w/mpi-trace"
  for n in 1 2; do
    taskset -c 8 python3 -Bu benchmarks/fixed_fault/check_stress_constraints.py "$p/prefix" "$p/constraint-probe-$n" --ranks "$n" --plugin "$p/test-plugins/libdg_stress_transport.release.so" --mpiexec "$w/mpi-trace" >"$p/constraint-probe-$n.log"
    taskset -c 8 python3 -Bu benchmarks/fixed_fault/check_stress_constraints.py "$p/prefix" "$p/constraints-default-$n" --ranks "$n" --mpiexec "$w/mpi-trace" >"$p/constraints-default-$n.log"
    cmp "$p/constraint-probe-$n.log" "$p/constraints-default-$n.log"
    (cd "$p/constraint-probe-$n" && for f in */output/parameters.prm */output/fault-labels-*.txt; do cmp "$f" "$p/constraints-default-$n/$f"; done)
  done
  taskset -c 8 python3 -Bu benchmarks/explicit_dg_transport/check.py "$p/prefix/bin/aspect-release" "$p/test-plugins" "$p/scalar" --only mixed --mpiexec "$w/mpi-trace"
  prior=()
  if [ "$side" = B ]; then prior=(--prior "$w/A"); fi
  taskset -c 8 python3 -Bu "$d/trace_replay.py" "$p" "$w/mpi-trace" "${prior[@]}"
done
python3 -B "$d/trace_compare.py" "$w/A" "$w/B"
```
