# Mechanics and field identity in the shared SSPRK3 method

The reference is the installed transport-on Release core at `1571296ec`, with
the probes and parameter files from the reviewed head `6545bdf7b`. The
renamed fields are the rock's accepted deviatoric xx, yy and xy stresses in
Pa. Their values and ordering in the tensor are independent of their slots in
the parameter file. The public visualization quantities `fault_tau_xx`,
`fault_tau_yy`, `fault_tau_xy` and the section-traction table retain their names
and physical meaning.

## Operators and observations

For each native DGQ2 stress component the cell action on test function
`v` is the volume integral of `tau*(u_old.grad(v) + v*div(u_old))` minus
the outward face integral of `v*(u_old.n)*tau_upwind`. With mapped Gauss-8
weights, the local inverse mass gives Pa/s. The same SSPRK3 stages,
upstream stage halos and tensor exterior function transport all three
components together. The mechanics solve freezes the transported parent,
rotates it with accepted bulk-minus-slip spin and relaxes and projects its
stress. The actual negative virtual work on the Stokes right-hand side and
the section shear in friction both use this parent. Publication follows
the time manager's repeat decision.

The two-cell Stokes probe applies the assembled `FaultStressLoad` to the
test displacement (x,0) in the receiver. A separate affine tensor advected
0.1 m in 12.5 ms distinguishes using the local old stress from translating
the accepted field before rotation. The independent scalar bisection
uses the prescribed 5 Pa compression and the accepted age. It checks the
rates, tractions and physical DG stress reported by the converged solver.
The [original derivation](../mature-stress-transport/MECHANICS.md) gives the
same analytic data and tolerances. On the permuted two-rank input the field
order is phase, xy, xx, yy and the checker reads each accepted component by
name.

## Reproduce on an installed Release core

From the worktree root, use an empty mechanics run directory. The old input
and output stay in the previous installation and build tree. To reproduce
the previous checkpoint, use the Picard run from the mechanics driver at the
reviewed revision. `--previous-checkpoint` verifies its expanded field names
and original transport methods before using generation 02. No plugin binary
is shared between the installations.

```sh
ROOT=$PWD
I=$ROOT/build-unified-stress/install
B=$ROOT/build-unified-stress/mechanics
OLD=$ROOT/build-mature-transport/mechanics/guard-mechanics/picard/output
MPI=/opt/openmpi/5.0.6/bin/mpiexec
export ASPECT_SOURCE_DIR=$I OMP_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$B/test-plugins"
cat > "$B/test-plugins/CMakeLists.txt" <<'CMAKE'
cmake_minimum_required(VERSION 3.13.4)
find_package(Aspect 3.1 REQUIRED HINTS ${Aspect_DIR})
DEAL_II_INITIALIZE_CACHED_VARIABLES()
project(transport_checks)
foreach(plugin fixed_fault dg_stress_transport dg_stress_spin_order explicit_dg_compositions)
  add_library(${plugin} SHARED "${SOURCE_ROOT}/tests/${plugin}.cc")
  ASPECT_SETUP_PLUGIN(${plugin})
endforeach()
CMAKE
for name in probe layered test-plugins; do
  case "$name" in
    probe) src="$I/benchmarks/fixed_fault/coupled_newton";;
    layered) src="$I/benchmarks/layered_moving_fault";;
    test-plugins) src="$B/test-plugins";;
  esac
  cmake -S "$src" -B "$B/$name-build" -DAspect_DIR="$I/lib/cmake/Aspect" -DSOURCE_ROOT="$ROOT"
  cmake --build "$B/$name-build" -j1
done
python3 -Bu benchmarks/fixed_fault/coupled_newton/check.py "$I" \
    "$B/probe-build/libmature_newton_probe.release.so" "$B/layered-build/liblayered_moving_fault.release.so" \
    "$B/test-plugins-build/libfixed_fault.release.so" "$B/coupled" --mpiexec "$MPI" --previous-checkpoint "$OLD"
python3 -Bu benchmarks/fixed_fault/check_transport.py "$I/bin/aspect-release" \
    "$B/test-plugins-build" "$B/face" --mpiexec "$MPI"
mkdir "$B/moving"
printf 'include %s\nset Additional shared libraries = %s\nset Output directory = %s\n' \
    "$I/benchmarks/layered_moving_fault/layered.prm" "$B/layered-build/liblayered_moving_fault.release.so" \
    "$B/moving/output-layered_moving_fault" > "$B/moving/case.prm"
(cd "$B/moving" && "$I/bin/aspect-release" case.prm && python3 "$ROOT/tests/layered_moving_fault.sh")
python3 -Bu benchmarks/fixed_fault/check_stress_output.py "$I/bin/aspect-release" "$B/physical-stress"
python3 -Bu benchmarks/explicit_dg_transport/check.py "$I/bin/aspect-release" "$B/test-plugins-build" "$B/tracers" --only mixed --mpiexec "$MPI"
```

## Measured results

The installed core was `faea95bb12be5f784fdb7673400e40fe40dd5f7b`,
Release executable SHA-256
`336239682179167dfb7789dc3cf9c35389b44db129a1b7f61ddbc4c47bdbd7fe`.
The original core's SHA-256 was
`38aa740729e34d8f4a6ffe484b9e907d6042aa9e8a7b32057d392a42347e4f70`.
Runs used one thread per rank.

| Measured quantity | Picard | Newton | Independent value |
|---|---:|---:|---:|
| Receiving-cell Stokes load (Pa m²) | −0.29364437004440325 | −0.2936443700444038 | −0.29364437004440386 |
| Translated-shear speed at 12.5 ms (m/s) | 0.0755989521879 | 0.0755989521879 | 0.0755989521878976 |
| Largest stress error on 18 native points at 12.5 ms (Pa) | 1.64e−14 | 3.11e−15 | 2e−10 tolerance |

Using the receiving cell's old stress gives −0.3084580370518121 Pa m² and
0.0621828412259187 m/s. At 12.5 ms, a two-rank case with xy first in the
group had at most 2.89e−15 Pa error and reproduced both rates. The field
stage reported one tensor batch with three substeps, after the preceding
phase notification and before the first stress completion. Both solvers
retained zero transport at initialization. Newton's rejected 25 ms trial
and its two 12.5 ms physical steps each had one tensor batch. The accepted
trajectory, including all 144 native samples and five IDs at each clock,
matched the clean trajectory exactly. On the transported parent the coupled
directional differences, prescribed-compression control and the tests of
nonfinite inflow and stage overflow passed on the same cases as before.
The signed interior-face transfers for xx, yy, xy were 14.6666666667,
29.3333333333 and 44.0000000000 Pa m²/s.

Restarting the previous transport-on Picard checkpoint from 12.5 to 25 ms
gave zero difference from both uninterrupted runs on all five material IDs,
all 144 native samples, all three tractions per vertex and the integrated
shear work. Swapping xx and yy at resume failed the checkpoint field-name
check. A missing yy, repeated xx, static yy and generic xy each failed their
own admission check. With a simple material the unowned stress group was
rejected. Adding an explicit scalar to the boundary-spanning Newton input
retained the scalar solver-scheme diagnostic.

On the moving interior fault all four fields selected SSPRK3. At 25 ms the
largest sampled absolute phase change since initialization was
0.0470303288586. Material ID 9 crossed x=0 m, with speed 0.162394328437 m/s
at 12.5 ms and 0.156010926698 m/s at 25 ms. Across the three clocks, all 20
ID rows and all 1,728 native rows per clock matched the original
transport-on output exactly. The physical output check read stress_xx, yy,
xy and the separately named fault_tau_* at 36 points. At 12.5 ms the
accepted shear was 0.0325 Pa and the ordinary viscous stress estimate was
−0.0121783 Pa.

Recompare the fresh outputs to the independently saved trajectories. Use
the variables from the replay above. The default exact check compares all
columns by physical keys.

```sh
PYTHONPATH=benchmarks/fixed_fault/coupled_newton python3 -B - "$B" <<'PY'
from pathlib import Path
import sys
from check import compare_step, compare
b = Path(sys.argv[1])
old = Path('build-mature-transport/mechanics')
for name in ('picard','newton','newton-two','newton-retry','shear-picard','shear-newton','shear-permuted'):
    ranks = 2 if name in ('newton-two','shear-permuted') else 1
    for i in range(2 if name.startswith('shear') else 3):
        check = compare if name.startswith('shear') else compare_step
        check(old/'guard-mechanics'/name/'output', b/'coupled'/name/'output', i, ranks, ranks, exact=True)
for i in range(3):
    compare(old/'moving/output-layered_moving_fault', b/'moving/output-layered_moving_fault', i)
PY
```

The mixed signed-scalar suite used a simple material and a generic tracer
also named `stress_xy`. Its own time-dependent scalar inflow and transported
nodal values agreed with the independent scalar reference to 3.05e−16.
Both mixed field orders reproduced their original coefficients. The
implicit companion retained the measured (324, 0) sparsity entries on all
three clocks. The normal two-rank tracer case had an active partition face
and a maximum serial/MPI coefficient difference of 1.39e−16.
