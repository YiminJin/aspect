# Installed Release regressions

The installed Release executable with SHA-256 `8080953439d774832cb6830b4a3e8b983ac4e1b880fe1752f609190985549654` passed all 10 scoped regression CTests and all 3,262 unit assertions in 75 cases. All calculations used one MPI rank and one numerical thread. The regression group took 42.42 s and the unit suite took 2.43 s during the local qualification. The earlier executable `761ce36e89408673e0740af21ca0cde1abf75fa34c01381604a606d604d02d20` also passed both suites. Before the second run, the previous test output directories were archived and CMake recreated empty output directories. The installed SDK stayed at the same prefix.

| Coverage | Passing ordinary parameter-file tests |
| --- | --- |
| Signed tracers, bounded phase and composition statistics | `explicit_dg_compositions`, `explicit_dg_phase`, `explicit_dg_phase_statistics`, `explicit_dg_slabs` |
| Batched mature stress and Stokes coupling | `dg_stress_transport`, `dg_stress_spin_order`, `layered_fault_traction_step`, `layered_moving_fault` |
| Growing midpoint and phase functional | `growing_fault`, `postprocess/phase_field_surface_energy_at2` |

The unrelated stock `quick_mpi` screen-output reference was outside this scoped suite.

Run from the worktree root with a fresh test build directory. This configures the tracked ASPECT test harness against the installed executable and its exported CMake package. CTest builds each benchmark extension against that SDK and runs the test through the ordinary executable.

```sh
W=$PWD/build-growing-krylov
I=$W/install
export ASPECT_SOURCE_DIR=$PWD CMAKE_BUILD_PARALLEL_LEVEL=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DEAL_II_NUM_THREADS=1
cmake -S tests -B "$W/qualified-ctest" -DCMAKE_BUILD_TYPE=Release \
  -DAspect_DIR="$I/lib/cmake/Aspect" -DASPECT_BINARY="$I/bin/aspect" \
  -DASPECT_COMPARE_TEST_RESULTS=ON -DASPECT_RUN_ALL_TESTS=OFF
ctest --test-dir "$W/qualified-ctest" -E '^quick_mpi$' --output-on-failure -j1
cmake -S unit_tests -B "$W/qualified-unit" -DASPECT_BINARY="$I/bin/aspect"
ctest --test-dir "$W/qualified-unit" --output-on-failure -j1
```

## Prescribed pressure datum

Both executables published exactly 100 Pa at step 1 (5 ms), with a wall speed of 0.015959292143521042 m/s. The time-zero observer saw the initial 200 Pa in the solution. The stock constraint connector prescribes 100 Pa at the first pressure coefficient. The existing midpoint observer reads the accepted physical pressure there. The forcing, friction compression and all other material values come from the public growing seed.

```sh
cmake -S tests -B "$W/qualified-constraints" -DCMAKE_BUILD_TYPE=Release \
  -DAspect_DIR="$I/lib/cmake/Aspect" -DASPECT_BINARY="$I/bin/aspect" \
  -DASPECT_COMPARE_TEST_RESULTS=ON -DASPECT_RUN_ALL_TESTS=ON
cmake --build "$W/qualified-constraints" --target pressure_constraint -j1
D=$W/qualified-datum
mkdir "$D"
cat benchmarks/growing_fault/growing_seed.prm > "$D/case.prm"
cat >> "$D/case.prm" <<PRM

set Additional shared libraries = $W/qualified-constraints/libpressure_constraint.release.so, $W/operator/plugin/libgrowing_fault_checks.release.so
set Output directory = $D/output
subsection Solver parameters
  set Growing fault linear solver = distributed Krylov
end
subsection Postprocess
  set List of postprocessors = midpoint publication
end
PRM
"$I/bin/aspect" "$D/case.prm" > "$D/log" 2>&1
python3 - "$D/output/published-constraints" <<'PY'
import sys
from pathlib import Path
step, pressure, wall_speed = Path(sys.argv[1]).read_text().splitlines()[-1].split()
assert int(step) == 1 and float(pressure) == 100.
print("Accepted pressure", pressure, "Pa")
PY
```

## Datum retained across hanging-node refinement

The final installed executable `7e7e80c64a5e9747f67eb333b343226dc52555ee57679fa2b3b40ef60e286716` passed the installed unit suite (3,262 assertions, 75 cases, 2.67 s). It accepted all three 5 ms steps in the loaded-remesh case with a prescribed 100 Pa pressure datum and forced distributed Krylov. On one rank, the first pressure DoF changed from 306 to 714 after refinement. The accepted observer read exactly 100 Pa at 5, 10 and 15 ms, and the wall speed was 0.01125 m/s at each physical endpoint. The mesh went from 32 to 77 active cells, with 657 and 1,523 bordered rows respectively. The 5 and 10 ms samples exercise the datum on both sides of the mesh change. The time-zero pressure was 200 Pa.

This executable changed the largest-partition Arnoldi workspace guard after the ten-file regression sweep. Its 64 MiB per-rank target has a minimum of three distributed Arnoldi vectors for a one-slot restart. These small cases remain within the target. Replay with the same pressure connector and observer from the commands above:

```sh
E="$W/release-install/bin/aspect-release"
cmake -S unit_tests -B "$W/release-unit" -DASPECT_BINARY="$E"
ctest --test-dir "$W/release-unit" --output-on-failure -j1
python3 - "$W" <<'PY'
from pathlib import Path
import sys
w = Path(sys.argv[1])
inputs = Path('benchmarks/growing_fault')
case = w/'datum-remesh-final'
case.mkdir()
seed = (inputs/'growing_seed.prm').read_text()
remesh = (inputs/'loaded_remesh.prm').read_text()
assert remesh.count('include growing_seed.prm\n') == 1
overlay = (w/'qualified-datum/case.prm').read_text().removeprefix(seed)
overlay = overlay.replace(str(w/'qualified-datum/output'), str(case/'output'))
(case/'case.prm').write_text(remesh.replace('include growing_seed.prm\n', seed+'\n') + overlay)
PY
"$E" "$W/datum-remesh-final/case.prm" > "$W/datum-remesh-final/log" 2>&1
python3 - "$W/datum-remesh-final" <<'PY'
from pathlib import Path
import sys
case = Path(sys.argv[1])
records = [line.split() for line in (case/'output/published-constraints').read_text().splitlines()]
assert [int(row[0]) for row in records] == [0,1,2,3]
assert all(float(row[1]) == 100. for row in records[1:])
log = (case/'log').read_text()
assert 'Number of active cells: 32 ' in log and 'Number of active cells: 77 ' in log
print(records)
PY
```
