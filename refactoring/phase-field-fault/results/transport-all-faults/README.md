# Mandatory transport of physical fault stress

The reviewed start is `e5c3326ca`. Production commit `cc87c35d7` uses one ordinary compositional stage for both 2-D fault formulations. The receiving-cell experiment, the [stationary-reference negative control and figure](receiving.md), the [representation, remesh and lifecycle measurements](REPRESENTATION.md), and the [two-rank granite startup, checkpoint migration and package commands](../fault-parcel/PACKAGE.md) cover different parts of the calculation. The original native-only outputs remain at their recorded revisions.

## One positive attempt in source order

1. `Simulator::assemble_and_solve_composition` dispatches at the first owned tensor member. `Transport::advance_fault_stress_fields`, in `source/simulator/solver/explicit_composition.cc`, reads the three named stress components and physical velocity from the accepted solution. The latter is in m/s. Growing mechanics writes its displacement increment divided by the half-duration back to this velocity field. The physical transport duration is the whole attempted interval. Clock zero publishes the material's initial tensor. A zero accepted velocity on a positive interval gives zero SSPRK3 substeps.
2. Both routes call `Transport::advect_stress` in `source/simulator/solver/dg_transport.cc`. For each Cartesian component, a cell test v receives the volume integral of τ (u·∇v + v div u) and the negative face integral of v (u·n) τ_upwind. The test multiplies the physical area or face measure. Local mass inversion gives Pa/s. The three stage halos carry the current stage, with incoming traces at t, t+h and t+h/2 for a substep h. The growing adapter packs the three resolved components of recoverable cohesive strain into the same six-component stage vector. New exterior rock has zero cohesive strain. The granite supplies its initial physical shear at inflow, and BP3 supplies zero perturbation stress.
3. The mature coupling rotates the arriving parent by accepted bulk-minus-slip spin, relaxes it and uses it in both the section and Stokes equations. For growing faults, `StripMaterialHistory::prepare_transported_parent` evaluates the stress and strain increment at native points. The old, unresolved cohesive strain stays at its native points. The receiving, formed shear plane takes the resolved increment along its own shear mode. See [the measured consequence of omitting this reconstruction](REPRESENTATION.md). `MidpointSystem::assemble_stage` and `select_prospective_planes` use that same parent for the predictor, signed friction solve, momentum residual, phase drive and direction. Plane strain supplies zz = −(xx + yy) in contractions and elastic energy. This growing model is Cartesian small strain. It has no objective spin update.
4. The midpoint stage uses half the physical duration. The local constitutive update recovers its native endpoint as twice the stage less the incoming parcel. Post-repeat acceptance commits strip slip and optional age, projects the endpoint stress onto the three nodal DGQ2 fields, and evaluates that polynomial at every native point. Volume visualization of those fields, native output, the restored solution and the next attempt use the same resolved stress. The ledger records the change from the previous physical endpoint to the incoming stress and reconstructed strain in `transport_energy`, and the final DG stress projection in `projection_energy`, both J/m. Local slip production and frictional dissipation use the constitutive increment. Each rejected attempt discards its private tensor. Mesh transfer uses the accepted DG fields and transfers native signed shear, absolute shear and recoverable strain by strip.

The [strip material history header](../../../../include/aspect/material_model/phase_field_fault/strip_material_history.h) gives the interface and ownership. The tensor fields add 27 scalar DoFs per cell. The granite has 19,926 such DoFs and 13,800 bordered unknowns. The per-attempt native cache holds two 3-D symmetric tensors per owned point, about 2.89 MiB of value data across both ranks for 31,536 points. Map, vector and native quadrature storage are additional. The growing halo packs 6 × 9 scalars per exchanged DGQ2 cell per stage. The two-step granite clean log timed the DG operator at 0.0367 s with stationary initial velocity and 0.0185 s on the subsequent physical step.

Only the existing opt-in composition dispatch, its owner diagnostic in `Simulator` construction, and the checkpoint compatibility checks change in shared simulator code. The scalar field method cannot identify a coherent physical tensor or its incoming stress. The fault material resolves the physical roles once, including for externally registered growing laws. The historical mature field-name migration applies only to mature checkpoints. A native-only growing record lacks the three old-solution DG blocks used for the next physical transport. Both the former one-field granite checkpoint and the old fresh input receive an actionable migration diagnostic. The previous ordinary scalar paths were exercised by the signed, bounded, 3-D slab and statistics CTests.

## Release replay

Run from the checkout. Choose fresh run directories. The production build reused `build-6b/release` and configured a separate install prefix. The earliest binary used to collect manufactured and granite measurements and the final rebuilt binary contain the same constitutive/transport corrections. The last rebuild also removes unused old affine stress fits during remesh packing and moves the incompatible-count diagnostic before the generic DG-layout check. The final installed binary SHA-256 is `e81a9c0ab92ec9d401023d6d6377f661591270b0b9e937dbb1ad10d62de8ae20`. The configure-time version banner still names the start revision of this incremental build. Use the production commit and executable identity above for provenance.

```sh
ROOT=$PWD
W=$ROOT/build-fault-parcel
I=$W/install
A=$I/bin/aspect-release
P=$W/plugins
R=$ROOT/refactoring/phase-field-fault/results
MPI=/opt/openmpi/5.0.6/bin/mpiexec
export PATH="$(dirname "$MPI"):$PATH"
export ASPECT_SOURCE_DIR=$ROOT OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DEAL_II_NUM_THREADS=1
cmake -S . -B build-6b/release -DDEAL_II_DIR=/opt/dealii/9.6-local -DCMAKE_BUILD_TYPE=Release \
  -DASPECT_UNITY_BUILD=ON -DASPECT_PRECOMPILE_HEADERS=ON -DASPECT_INSTALL_EXAMPLES=ON -DCMAKE_INSTALL_PREFIX="$I"
cmake --build build-6b/release --target aspect -j4
cmake -DCMAKE_INSTALL_LOCAL_ONLY=ON -P build-6b/release/cmake_install.cmake
cmake -S "$I/benchmarks/growing_fault" -B "$P/growing" -DAspect_DIR="$I/lib/cmake/Aspect"
cmake --build "$P/growing" -j2
G=$P/growing/libgrowing_fault_checks.release.so
cmake -S "$I/benchmarks/fixed_fault/coupled_newton" -B "$P/probe" -DAspect_DIR="$I/lib/cmake/Aspect"
cmake --build "$P/probe" -j2
cmake -S "$I/benchmarks/layered_moving_fault" -B "$P/layered" -DAspect_DIR="$I/lib/cmake/Aspect"
cmake --build "$P/layered" -j2
mkdir -p "$W/test-plugins"
cat > "$W/test-plugins/CMakeLists.txt" <<'CMAKE'
cmake_minimum_required(VERSION 3.13.4)
find_package(Aspect 3.1 REQUIRED HINTS ${Aspect_DIR})
DEAL_II_INITIALIZE_CACHED_VARIABLES()
project(transport_checks)
foreach(plugin fixed_fault dg_stress_transport dg_stress_spin_order explicit_dg_compositions)
  add_library(${plugin} SHARED "${SOURCE_ROOT}/tests/${plugin}.cc")
  ASPECT_SETUP_PLUGIN(${plugin})
endforeach()
CMAKE
cmake -S "$W/test-plugins" -B "$P/test-plugins" -DAspect_DIR="$I/lib/cmake/Aspect" -DSOURCE_ROOT="$ROOT"
cmake --build "$P/test-plugins" -j2
python3 -Bu benchmarks/fixed_fault/check_transport.py "$A" "$P/test-plugins" "$W/face-replay" --mpiexec "$MPI"
python3 -Bu benchmarks/fixed_fault/coupled_newton/check.py "$I" "$P/probe/libmature_newton_probe.release.so" \
  "$P/layered/liblayered_moving_fault.release.so" "$P/test-plugins/libfixed_fault.release.so" "$W/mature-replay" --mpiexec "$MPI"
python3 -Bu benchmarks/growing_fault/check_repairs.py "$A" "$G" "$W/mixed-replay" companion
python3 -Bu benchmarks/growing_fault/check_repairs.py "$A" "$G" "$W/cold-replay" friction
```

The mature receiving-cell Stokes action was −0.29364437004440325 Pa m² against −0.29364437004440386 from the independent integral. The old-cell prediction is −0.3084580370518121. The rejected long attempt gave exactly the clean stress and label output. The moving layered case, Picard/Newton curve checks and heated retry passed. The growing phase-first permutation reproduced all three named stress fields and the native and strip CSVs at 5 and 10 ms while its implicit companion advanced. Cold creep retained a positive strip-0 root of 1.51442e−22 m/s at 5 ms.

The BP3 test uses the existing deployment archive. Its SDK plugin binds the executable in the selected prefix. On two ranks the 1,388-cell startup, two restarts and dense replay of the last interval reached 9,687.713629712427 s. All 16 IDs, all stored stress components and physical diagnostics on 5,552 native patches matched the previous transport-on package exactly at all five accepted clocks.

```sh
unzip -q "$R/unified-stress/bp3-stampede3.zip" -d "$W"
cmake -S "$W/bp3/plugins" -B "$W/bp3/plugins" -DAspect_DIR="$I/lib/cmake/Aspect"
cmake --build "$W/bp3/plugins" -j2
python3 -Bu "$R/bp3-fresh-start/local_launch.py" "$W/bp3" "$W/bp3-two" --ranks 2
python3 -Bu "$R/mature-newton-scheme/replay_final.py" "$W/bp3" "$W/bp3-two" "$W/bp3-dense"
PYTHONPATH="$R/unified-stress" python3 -B - "$W" "$ROOT/build-unified-stress/package" <<'PY'
from pathlib import Path
import sys
import numpy as np
from compare_package import compare_accepted_steps, compare, frames, read
w, old = map(Path, sys.argv[1:])
compare_accepted_steps(old/'two-rank', w/'bp3-two')
a, b = old/'dense/historical-output', w/'bp3-dense/historical-output'
compare(a, b, through_step=4)
extras = ('T', 'stress_xx', 'stress_yy', 'stress_xy')
ref, cur = frames(a), frames(b)
assert len(ref) == 5 and ref.keys() == cur.keys()
for t in sorted(ref):
    ka, va, _ = read(ref[t], extras)
    kb, vb, _ = read(cur[t], extras)
    np.testing.assert_array_equal(ka, kb)
    for field in extras:
        np.testing.assert_array_equal(va[field], vb[field])
PY
```

The Release suite passed 10 scoped parameter-file CTests (122.83 s including their plugin builds) and 3,262 unit assertions across 75 cases. The nine-strip CTest keeps the native-only reference accessible and uses the integrated signed slip of the new ordinary run as the active reference. At 15 ms independent quadrature of native cumulative shear gives 0.00016936797630215438 m². The historical endpoint gives 0.000169302306477 m². Both are checked with the existing absolute and relative tolerances. The two-rank distributed run gives 0.0001693679763021575 m².

```sh
cmake -S tests -B "$W/ctest" -DAspect_DIR="$I/lib/cmake/Aspect" -DASPECT_BINARY="$I/bin/aspect" \
  -DASPECT_COMPARE_TEST_RESULTS=ON -DASPECT_RUN_ALL_TESTS=OFF
ctest --test-dir "$W/ctest" -E '^quick_mpi$' --output-on-failure -j1
mkdir -p "$W/unit"
(cd "$W/unit" && "$A" --test)
python3 tests/growing_fault.sh --output build-growing-krylov/lifecycle/principal/output --transport-off-reference
python3 benchmarks/growing_fault/check_midpoint_solvers.py run "$A" "$W/seed-replay" --solver 'distributed Krylov' --ranks 2 --mpiexec "$MPI"
python3 tests/growing_fault.sh --output "$W/seed-replay/output"
```

## Remesh comparison with a common parent

Two fresh direct and Krylov starts first exceed the existing angle tolerance on strip 14 at 5 ms. Both backends reproduce *their own* pre-transport direction exactly at that clock, including the smaller within-budget difference on strip 13. The accepted initial rock velocity is zero. In radians the direct and distributed values are −0.49047549772989707 and −0.49047534117701597 on strip 14. Their difference of +1.56553e−7 exceeds 1.49048e−7. The [strict checker output](remesh-backends.txt) also identifies out-of-budget xx and yy DG coefficients, beginning on this first projected endpoint, and sampled stresses at the next two clocks. Each trajectory by itself passes remesh transfer. Continuing direct and Krylov from the *same* transported 5 ms direct checkpoint passes all the original comparisons at 10 and 15 ms, including those DG coefficients. Maximum differences are 5.51e−11 Pa in native stress, 2.06e−16 m/s in strip speed and 2.78e−17 J/m in wall work. This leaves the independent-start direction comparison open. The [older comparison](../growing-krylov/REFINED.md) preserves the corresponding native-only result.

```sh
B=benchmarks/growing_fault/check_midpoint_solvers.py
D=$W/final-remesh/clean
# Produce the direct parent with the clean/retry/restart command in REPRESENTATION.md.
python3 -Bu "$B" run "$A" "$W/remesh-krylov" --case remesh --solver 'distributed Krylov' --ranks 2 --plugin "$G" --mpiexec "$MPI"
# Expected nonzero for the independent starts.
python3 -Bu "$B" compare "$D/output" "$W/remesh-krylov/output"
C=$W/remesh-krylov-common
mkdir -p "$C/output/restart"
cp -a "$D/output/restart/02" "$C/output/restart/02"
cp "$W/remesh-krylov/input.prm" "$C/input.prm"
cat >> "$C/input.prm" <<PRM
set Output directory = $C/output
set Resume computation = true
subsection Checkpointing
  set Resume checkpoint = 2
end
PRM
"$MPI" -np 2 "$A" "$C/input.prm" > "$C/log" 2>&1
python3 -Bu "$B" compare "$D/output" "$C/output" --from-step 2
```

The compact advancing seed exercised a physical refine-and-repeat at unchanged duration. The first 2.5 ms trial reached four underresolved, seed-connected cells. ASPECT repeated the full field and mechanics steps on the refined mesh. There were three tensor advances for two accepted intervals, with 0, 0 and 1 spatial substeps in the discarded, replayed and subsequent intervals. An independently initialized uniform run reached 2.5 and 5 ms on the same 128 cells and 15 strips. All ten accepted physical CSVs, including all 8,640 native points at each clock, matched byte for byte.

```sh
D=benchmarks/granite_fault_growth/amr
python3 -Bu "$D/run_advancing.py" "$A" "$W/mesh-repeat" miss --case compact --ranks 1
python3 -Bu "$D/run_advancing.py" "$A" "$W/mesh-repeat-clean" uniform --case compact --ranks 1
python3 -Bu "$D/check_recovery.py" "$W/mesh-repeat" "$W/mesh-repeat-clean" --compact --ranks 1 --steps 2
```
