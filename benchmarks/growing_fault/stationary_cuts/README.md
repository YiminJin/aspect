# A stationary cohesive band in a square

This small 2D example loads a straight band, holds the load and unloads. The band has finite shear stiffness even with damage production frozen. A sharp phase profile and the material stations stay fixed in space. This is a coarse timestep rejection test. It underresolves the slip peak.

## Run

Use a normal ASPECT Release build from this branch with GCC and libquadmath. From the source root, choose fresh directories and set `build` to the absolute ASPECT build path. The plugin follows the sibling nodal friction example.

~~~sh
build=/absolute/path/to/aspect-build
case_dir=$(mktemp -d)
cmake -S benchmarks/growing_fault/stationary_cuts -B "$case_dir" -DAspect_DIR="$build"
cmake --build "$case_dir" -j2
cd "$case_dir"
export DEAL_II_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$build/aspect" --validate stationary.prm
"$build/aspect" stationary.prm > run.log
tail -1 output-stationary-cuts/band.txt
~~~

The 30° case has 352 cuts and 5,184 native points. Expect one repeated step at the hold and 16 accepted positive intervals ending at 0.0126953125 s. Cumulative frictional work reaches 3.14104075 J/m. The columns in `band.txt` give the accepted step number, time (s), duration (s), peak absolute midpoint slip rate (m/s), peak absolute signed slip (m), peak travel (m), cumulative work (J/m), free midpoint and endpoint residual norms (m), Newton corrections, area minus line work and energy imbalance (both J/m). The file appends on continuation. Use a fresh output directory for an independent run.

For a two-rank continuation, stay in that plugin directory. The first checkpoint stores the accepted state at 8D and ASPECT's **next** proposal ending at 9D. Keep the checkpoint and fresh output separate.

~~~sh
mkdir -p continued/restart
cp -r output-stationary-cuts/restart/01 continued/restart/
cat > resume.prm <<'EOF'
include stationary.prm
set Output directory = continued
set Resume computation = true
subsection Checkpointing
  set Resume checkpoint = 1
end
EOF
mpirun -np 2 "$build/aspect" resume.prm > continued.log
~~~

## What to change

- In `Stationary shear band`, set `Angle = 0` to rotate both the fault and its forcing. The walls stay fixed. This gives 96 cuts, 13 steps and 0.14937809 J/m. The half width is in metres. The band must lie strictly inside the box.
- In `Material model / Phase field fault`, changing `Direct effect` from 0.0137 to 0.014 gives 2.86868605 J/m at 30°. For the neutral and weakening checks keep `Evolution effect = 0.010` and change only `Direct effect` to 0.010 or 0.009. Start each from initial conditions in a fresh directory. With the supplied adaptive policy these give 14.880122 and 23.373402 J/m. Each has its own clock and checkpoint times. These coarse runs test the solver. The spatial accuracy of the transient remains open.
- Supply positive compression in Pa. For stationary cuts with 0 < a ≤ b the full band must satisfy `(F w/G) σ b < (1−F) Dc`, using inelastic shear fraction F, full width w in m, shear modulus G in Pa, compression σ in Pa and slip distance Dc in m. The supplied example has 0.64795 < 0.80253 after division by Dc. The transported nodal law still requires strengthening.
- To inspect individual stations, set `List of postprocessors = phase field fault history`. The cut table gives index, position and line weight (m), endpoint age (s), signed slip and travel (m), then the previous midpoint rate (m/s), resistance (Pa) and age (s). At initialization those last three entries are zero. Point files give cell, sample, position, area, cut, segment, sharp phase, oriented shear stress (Pa), recoverable engineering shear and cumulative signed and absolute shear. DG stress and phase are cell averages for output. Velocity and pressure are midpoint fields.
- For distributed correction use `Growing fault linear solver = distributed Krylov` and launch with MPI. Keep the load-knot limiter active. The benchmark's optional comparison times and first hold duration are for the regression only.

`Cohesive integration = stationary elastic cuts` selects fixed kinematics and fitted quadrature together. Keep `Fix cohesive phase = true` and omit viscosity. Ordinary transported nodal history remains the default. The provider supplies the trace, age, uniform prestress and whole-domain body force. Its time plugin limits the next duration to load knots. ASPECT owns Newton, repetition, publication and checkpoints.
