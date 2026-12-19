# First slip beyond a finite seed

Run a plane-strain elastic box for 8 µs. The horizontal guide is supplied.
Both ends of the slipping part can advance as the imposed shear increases.
The material plugin sets up the disk, the guide, zero body force and birth
age. Its time-stepping plugin gives ASPECT the next ramp target and requests
a repeat when a new section is located. The Simulator solves every trial.

Use a Release build with binary128 and libquadmath. From the checkout root
choose an existing ASPECT build and a fresh example directory.

~~~sh
a=$PWD/build-20a-31f9811d5/build
case_dir=$PWD/build-finite-seed
cmake -S benchmarks/growing_fault/finite_seed -B "$case_dir" -DAspect_DIR="$a"
cmake --build "$case_dir" -j2
cd "$case_dir"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DEAL_II_NUM_THREADS=1
"$a/aspect" --validate seed.prm
"$a/aspect" seed.prm
awk '$1==108 && ($3==184 || $3==192 || $3==200)' output-seed/sections.txt
~~~

Start each fresh run in an empty output directory. The output appends text
on restart. The final three right-hand slips should be approximately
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
the time cap strictly above T/64. The qualified input uses 82 MPa, 8 µs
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
the alternative backend. Verification with that backend covers both
entry windows.

## Reading the output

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
  ASPECT's checkpoint. The deck saves the pending first entry on this run.
  To resume in another directory, copy its `restart` tree, keep checkpoint
  settings unchanged and set `Resume computation = true`. The next
  proposal's metadata time can exceed the stored material time.

The independent reader, exact restart commands and numerical review are here.

```text
refactoring/phase-field-fault/results/aspect-first-growth/check20a.py
refactoring/phase-field-fault/results/aspect-first-growth/RUN.md
refactoring/phase-field-fault/results/aspect-first-growth/README.md
```
