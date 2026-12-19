# First slip and sustained advance from a finite seed

Run a plane-strain elastic box for 8 µs. The horizontal guide is supplied.
Both ends of the slipping part can advance as the imposed shear increases.
The material plugin sets up the disk, the guide, zero body force and birth
age. Its time-stepping plugin supplies the next target and requests
a repeat when a new section is located. The Simulator solves every trial.

The companion hold example continues to 44 µs. The displacement on
each wall is `(S(t)y/G,0)` where `S(t)` rises linearly to 82 MPa in 8 µs
and then stays constant. The midpoint velocity on the walls falls to
zero on the first interval after 8 µs. Elastic energy in the rock can
still drive slip, damage and new material clocks. Fault shear resistance
and the wall reactions evolve throughout the hold.

Use a Release build with binary128 and libquadmath. From the checkout root
choose an existing ASPECT build and a fresh example directory.

~~~sh
a=$PWD/build-20b-e3cb8be0a/build
case_dir=$PWD/build-finite-seed
cmake -S benchmarks/growing_fault/finite_seed -B "$case_dir" -DAspect_DIR="$a"
cmake --build "$case_dir" -j2
cd "$case_dir"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DEAL_II_NUM_THREADS=1
"$a/aspect" --validate seed.prm
"$a/aspect" seed.prm
awk '$1==108 && ($3==184 || $3==192 || $3==200)' output-seed/sections.txt

# Longer calculation with the complete schedule from time zero
"$a/aspect" --validate hold.prm
"$a/aspect" hold.prm
awk '$3==184 && $1>=108 && $1<=109' output-hold/sections.txt
~~~

Start each fresh run in an empty output directory. The output appends text
on restart. At 8 µs the three right-hand slips should be approximately
0.94558, 0.30495 and 0.01265 µm. The initial 64 stations expand to 96
and then 112. Columns count from zero on the left. A permission does
not give a station positive slip until a subsequent accepted solve.

## Changing one physical assumption

For a different initial state, edit `Initial section age` in `Finite seed`
in seconds. This affects both the relaxed disk and future births. Keep the
same value across restart. To change peak shear edit `Final shear load`
in Pa and set the x velocity in `Boundary velocity model / Function` to
`S_final*y/(G*T)` in m/s using numerical constants. The supplied coefficient
is 384.375 s⁻¹. If changing the duration T, change `End time` too and keep
the corner in the velocity function at T. Use a cap at least T/64. The qualified input uses 82 MPa, 8 µs
and the default 1 s birth age. Other loads or durations can require a
different temporal resolution.

This example follows the frozen stationary cuts benchmark. Select
`stationary elastic cuts`, `Fix cohesive phase = false` and the signed
curve law with a compatible finite obstacle provider. Use the supplied
fixed square mesh, full-depth horizontal guide, zero gravity, AT1 and
constant compression. The AT1 normalization gives 60 kPa for the specified
fracture energy and length. The pressure datum fixes the lower-left node.
No pressure feedback, mesh changes, transport or autonomous turning is
included. Set `Growing fault linear solver = distributed Krylov` to use
the alternative backend. Two-rank Krylov checks cover the two ramp
entries and a later window from 20.125 to 20.375 µs. Use the default
direct backend for the full hold on a small box.

In the hold example set `Schedule refinement = 2` inside `Finite seed`
to double the base resolution before the early low-load split. For a
separate mesh refinement set the box repetitions to 48 and 32 with
the original schedule. The guide, disk, length scale and physical panel
breaks stay fixed. Each change requires a fresh run. A ramp-only
checkpoint cannot be used to introduce a hold.

## Interpreting a hold

At both ends of the guide, the connected trace at phase 0.020 reaches
a distance of 2.50ℓ from the center in the interval (40.250, 40.375] µs on
the base grid. At this time the nearby stations have already exceeded
0.01 µm of signed slip and 1 µm of travel. Here ℓ = 0.0625 m.
Linear interpolation between neighboring stations gives 4.41021 µm
of slip at 2.50ℓ at 44 µs. The mesh refinement shifts this prediction
by about 8%. A small difference in release time can also cause the
recovered resistance to miss a 1 Pa comparison with an independent
calculation. See the verification record before using pointwise rates
or tractions.

## Reading the output

* `attempts.txt` records step, proposed end and duration in seconds,
  elapsed wall seconds and CPU seconds on rank zero. Repetition adds
  another row without adding an accepted state.

* `sections.txt` gives accepted step, physical time (s), station ID,
  x (m), clock origin (s), age (s), signed slip (m) and instantaneous
  endpoint velocity (m/s). Read it with whitespace separation. Only
  stations with accepted history are printed. IDs order column, panel
  and strike Gauss point from left to right.
* `work.txt` gives step, cumulative wall work, friction and radiation,
  then current rock, spring and fracture energies, all in J/m.
* `stepNNNN.bin` records both physical stages, including pressure divided
  by G, displacement relative to the affine solution, DG coefficients,
  reactions, masks, section values and normal samples. `step0000.bin` is
  the relaxed initial state. `high` and `rejected` files are trial evidence.
  The reader below uses platform-native long doubles. `geometryR.txt`
  lists sample ID, cut, normal cell, x, unit cell coordinates, ds and dr
  for each owner rank R.
* Ordinary ASPECT velocity and pressure are midpoint fields. Phase uses
  the actual endpoint coefficients. The DG stress fields display endpoint
  cell means. Native samples, ages, permissions and targets persist in
  ASPECT's checkpoint. The ramp deck saves the pending first entry on this run.
  To resume in another directory, copy its `restart` tree, keep checkpoint
  settings unchanged and set `Resume computation = true`. The next
  proposal's metadata time can exceed the stored material time.

The independent readers, restart commands and numerical reviews are here.

```text
refactoring/phase-field-fault/results/aspect-first-growth/check20a.py
refactoring/phase-field-fault/results/aspect-first-growth/RUN.md
refactoring/phase-field-fault/results/aspect-first-growth/README.md
refactoring/phase-field-fault/results/aspect-sustained-growth/check20b.py
refactoring/phase-field-fault/results/aspect-sustained-growth/RUN.md
refactoring/phase-field-fault/results/aspect-sustained-growth/README.md
```
