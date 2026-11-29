# Incoming stress and accepted mechanics

The two unit-square cells share a face at x = 1 m. Their initial horizontal rock velocity is
(24 + 3(y − 0.5))(0.5 − y) m/s for y in metres. On the left wall, the lower half brings in new rock and the upper half carries
rock out. The directions reverse on the right wall. The growing case starts at (15, −8, 30) Pa
in xx, yy, xy order. Its incoming stress is (18 + 2y + 30t, −5 − 3y − 50t, 34 + y + 40t) Pa,
with y in metres and t in seconds. The mature case scales both sets of stresses by 0.01.
The fixture sets the initial rock velocity at acceptance of timestep zero. The wall velocity
function prescribes the same initial flow. During the mechanical update the growing walls hold
still and the mature lid has tangential motion. The mature measurement uses the four permitted
compositions with static phase. The separate layered calculation exercises transported phase
on the same list of fixed boundaries as stress.

The independent calculation applies the strong material derivative to nodal DGQ2 polynomials,
adds the inverse-mass face lift of the upstream-minus-interior jump at incoming Q8 face points,
and advances at the three SSPRK3 stage clocks. For a 10 ms step the executable reports two 5 ms
substeps. On the mature route the check rotates the arriving tensor with the accepted
bulk-minus-slip spin, adds the returned Maxwell deformation and slip response, and projects to
DGQ2. On the growing route it checks the native accepted tensor from the transported parent,
converged strain rate and published cohesive strain, using the midpoint endpoint identity.
These are checks of how the arriving stress reaches ordinary mechanics for the measured
mechanical response. The pre-existing receiving-slab control independently tests the returned
strip rate, direction, and assembled momentum.

| 10 ms accepted stress | Maximum xx error (Pa) | Maximum yy error (Pa) | Maximum xy error (Pa) |
|---|---:|---:|---:|
| Mature | 2.08e−16 | 1.46e−16 | 5.55e−16 |
| Growing | 1.42e−14 | 4.44e−15 | 2.49e−14 |
| Mature using only the endpoint clock for inflow | 5.93e−4 | 1.28e−3 | 1.88e−3 |
| Growing using only the endpoint clock for inflow | 1.02e−1 | 1.70e−1 | 1.36e−1 |

Adding 10,000 Pa to each component on just the outward half of each vertical wall changed
every compared accepted row by zero on both routes. Rewriting the growing boundary function
and step duration in years also changed every native row by zero. Removing the left
prescription failed on the actual incoming boundary 0 (left) and named stress_xx on each route.
Both closed-wall controls completed 10 ms with an empty list of fixed composition boundaries.

![Accepted shear stress near the left wall](mixed-wall.png)

**Figure.** Cartesian shear stress after 10 ms at the closest sampled column to the left wall.
Lower shaded halves receive rock. Circles are the accepted ASPECT field, evaluated on mature
Q8 quadrature or on growing native points. The solid line is the independent stage-time
prediction. The dashed line shows its change if every incoming value is sampled at 10 ms.

## Existing transport and retry controls

- The mature receiving half-cell's assembled Stokes action was −0.29364437004440325 Pa m²,
  compared with −0.29364437004440386 from transported stress and −0.3084580370518121 from
  the stale receiving cell. Maximum first-endpoint stress error was 1.62e−14 Pa. Picard versus
  Newton differed by at most 1.15e−12 Pa for stress. Rejection of the 25 ms trial and clean
  12.5 ms steps gave identical accepted labels and every DG stress coefficient through 25 ms.
  The serial clean case also matched the retained pre-change clean output exactly.
- On one and two ranks the nonfinite exterior yy was diagnosed at stage 2, 4.166666666666667 ms,
  and overflow of the owned yy stage coefficient at stage 3, 2.083333333333333 ms. In the
  two-rank case only one rank supplied the bad data, both ranks diagnosed it and only time zero
  was published. Serial and parallel nodal transport actions matched exactly. Spin-order and
  signed face tests passed on both layouts.
- The growing receiving slab's 10 ms integrated momentum was 29.6815193631 Pa m² and its
  solved rate was 0.00172249993646 m/s. The old receiving cell would give 29.1574215267 Pa m²
  and 0.0016905927551 m/s. The independent six-component parcel control passed at 20 and 30 ms.
  Through 30 ms all matched serial fields, native points, sections and balance values agreed
  exactly with the retained pre-change direct run. On two ranks one slab belonged to each
  rank. The maximum serial–parallel native stress difference was 1.78e−12 Pa and the maximum
  strip rate difference was 1.02e−17 m/s. The first graphical output matched the Float32
  rounding of all 54 accepted DG stress coefficients.

## Reproduction

The final installed executable reported `760c4bbd3` and SHA-256
`424c11cbee273367bd56eb77236241aeed288b94dbfa8c71773f19d424b57ddf`. The final
mixed-wall, three-step parcel, mature retry and one-/two-rank comparisons used that executable
and plugins built against its installed headers.
The Release dg_stress_transport and dg_stress_spin_order CTests both passed in 6.14 s.

Run from the worktree root with fresh destinations.
The mixed-wall and existing parcel checks use NumPy and SciPy; the mature jump checker runs
with standard-library Python.

```sh
prefix=$PWD/build-stress-inputs/install
work=$PWD/build-stress-inputs/inflow
aspect=$prefix/bin/aspect-release
parcel=$prefix/benchmarks/growing_fault/transport
export MPIEXEC=/opt/openmpi/5.0.6/bin/mpiexec
export DEAL_II_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLBACKEND=Agg MPLCONFIGDIR=$work/mpl
mkdir -p "$MPLCONFIGDIR"
cmake -S "$parcel" -B "$work/final/plugin" -DAspect_DIR="$prefix/lib/cmake/Aspect"
cmake --build "$work/final/plugin" -j1
plugin=$work/final/plugin/libparcel_probe.release.so
cmake -S tests -B "$work/regression" -DAspect_DIR="$prefix/lib/cmake/Aspect" \
  -DASPECT_BINARY="$aspect" -DASPECT_RUN_ALL_TESTS=ON
cmake --build "$work/regression" --target fixed_fault dg_stress_transport dg_stress_spin_order -j1
ctest --test-dir "$work/regression" -j1 --output-on-failure -R '^(dg_stress_transport|dg_stress_spin_order)$'

python3 -Bu "$parcel/mixed_wall.py" "$aspect" "$plugin" "$work/final/qualified" \
  --figure "$work/final/mixed-wall.png"
python3 -Bu "$parcel/mixed_wall.py" "$aspect" "$plugin" "$work/final/qualified" \
  --plot-only --figure "$work/final/mixed-wall.png"
python3 -Bu benchmarks/fixed_fault/check_transport.py "$aspect" "$work/regression" \
  "$work/final/face" --mpiexec "$MPIEXEC"
python3 -Bu "$parcel/run.py" "$aspect" "$plugin" "$work/final/parcel-serial" --steps 3 --visualization
python3 -Bu "$parcel/run.py" "$aspect" "$plugin" "$work/final/parcel-mpi" --steps 3 --ranks 2
python3 -Bu "$parcel/compare.py" "$work/final/parcel-serial/output" "$work/final/parcel-mpi/output"
python3 -Bu "$prefix/benchmarks/growing_fault/check_midpoint_solvers.py" compare \
  build-formed-mechanics/final/parcel-direct/output "$work/final/parcel-serial/output"
```
