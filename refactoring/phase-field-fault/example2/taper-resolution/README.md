# Granite taper resolution

The experiment ends at 100.35 ms. The four-strip member uses the published coarse trajectory through step 3318 at 100.30 ms and continues from a copy of its pending-step-3319 generation. The eight-strip member starts from the analytic initial state. The seed ends at 1.125 m. The taper is 0.125 m wide and the AT1 length is 0.0625 m. The strip and local FE widths are 31.25 and 15.625 mm. Both calculations use four MPI ranks on physical CPUs 0, 1, 3 and 6 and one thread per rank.

The fresh refined calculation follows the early production timestep budgets until the physical clock of coarse step 2511. It then uses a 0.9 proposal factor, 0.2 maximum slip fraction and 0.1 logarithmic age budget. The common transition clock is an explicit stop and restart on the fine mesh. Event clocks on either side evolve under the usual acceptance checks. The local refinement includes the interior of the original seed, where differences can shift event timing.

## Refined startup recovery

The original four-rank calculation accepted refined steps 1 and 2. On the third step its auxiliary projection missed the 8e−13 true linear residual target in both warm and cold attempts. A 512-fold reduction in duration gave essentially the same defect. The original accepted state and retry record are retained under

```text
build-granite-taper-resolution/fine-original
```

The private recovery build first tries the original projection. On a projection failure it interpolates the imposed wall function as an interior initial velocity guess. For this problem that function is an affine simple shear with zero divergence. The code checks all prescribed velocities, distributes the hanging-node constraints and runs the ordinary continuity test again. The pressure, phase, accepted stress, RSF history, physical equations and solver tolerances follow the original code path. The first two accepted clocks, all 96 strip states and all native phase coefficients are checked against the original fine calculation. Steps 1 and 2 reproduced exactly across every checked field. The fallback passed at step 3 at the full 7.5 µs duration, with zero wall mismatch, a divergence norm of 2.16917e−26 m² and a final projected phase residual of 1.07142e−12. Additional startup checkpoints protect the accepted refined parents. No change is installed in the production executable.

## Physical measurement

The material owns the accepted strain, stress, age, slip and formation history. The simulator evaluates the converged midpoint with its accepted parent frozen. A private observer writes the owned physical phase rows after residual assembly. Only an accepted strip publication promotes these observations into the step history. Each rank's raw rows carry their trial duration, cell identity, local Bernstein index, phase bounds and stage coefficient. The postprocessor checks the clock and the set of owned rows. Restart begins with a cold phase working set.

The signed margin is (AT1 mass + gradient + face contribution − elastic drive) / AT1 mass. A positive margin is a deficit and zero is the first-variation threshold for increasing a movable coefficient at its lower bound. Volume uses the native Q2 Bernstein gradients and fifth-order Gauss rule. Faces include the remaining full native symmetric interior-penalty stiffness, including neighbor and hanging-face terms. The drive uses the same quadrature, transported parent, returned resistance and midpoint strain as the material. Each physical balance closes against the independently assembled solver residual. AT1 mass is 60,000 J/m³ times the test area. Raw row totals have units J/m.

The fixed patch is the 31.25 mm square [1.125, 1.15625] × [0.34375, 0.375] m. Summing all nine test functions per cell before dividing by their total AT1 mass gives the same physical test on both meshes. The patch spans one coarse cell or four fine cells. Its total AT1 cost is 58.59375 J/m on both meshes. A single Bernstein coefficient on one of those cells costs 6.51042 J/m on the coarse mesh and 1.62760 J/m on the fine mesh. The most favorable row minimizes signed normalized margin among all movable rows whose cell touches an eligible unformed strip. Its identity may change. A separate search maximizes the drive divided by AT1 mass. The final history records both winning rows and their coordinates. The finite-element row support includes the full cell wherever a cell spans two material strips.

A local event must reach a slip-rate magnitude of 0.1 m/s on a formed strip in x ∈ [0.96875, 1.125) m, covering the approach cell and taper. The event table retains the preceding quiet minimum, the last sample before the 0.01 m/s up-crossing, normalized drive peaks during rapid slip and across the full event, both minimum margins, the first subsequent reading below 0.1 m/s, and the first quiet reading below 0.01 m/s. An event still active at the endpoint has an open tail. A second detection uses the entire seed. At an observed drive peak, the table includes both patch and mobile-row readings on that same physical step. All clocks for rates and balances are physical midpoints. A run's closest approach is the furthest instantaneous tipward threshold crossing. The matched-clock comparison linearly interpolates between bracketing accepted midpoints. The matched-location comparison uses the same physical station coordinates on each mesh.

## Data and reproduction

The report and figure update from retained observations. Before historical recovery completes, empty residual entries are unmeasured. The legacy first-strip samples provide full fixed-patch sums on some clocks. They do not cover the whole eligible region. The separate diagnostic replay uses the same private executable and the 3,318 published accepted durations, retains the RSF and obstacle checks, and validates clock, strip identity, formation, speed, slip, age, angle and native phase by cell against the archive. Only verified replay data are joined to published coarse rates. The older strip-36 observer supplies an independent balance check. The historical recorder also measures nine rows on one nonconstant interior taper cell at step 1. Seven-point integration of the saved midpoint phase on that cell and its four neighbors independently checks its nonzero volume and signed face contributions. The figure caption is in the report.

```text
refactoring/phase-field-fault/example2/taper-resolution/results/REPORT.md
refactoring/phase-field-fault/example2/taper-resolution/results/taper-resolution.png
refactoring/phase-field-fault/example2/taper-resolution/results/events.csv
refactoring/phase-field-fault/example2/taper-resolution/results/matched-clocks.csv
build-granite-taper-resolution/coarse/margins.csv
build-granite-taper-resolution/fine/margins.csv
build-granite-taper-resolution/fine-late/margins.csv
```

From the worktree root, with fresh private run directories and the archived release build available, the sequential commands are

```sh
d=refactoring/phase-field-fault/example2/taper-resolution
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VTK_SMP_MAX_THREADS=1
export MPLCONFIGDIR=/tmp/granite-taper-plot
python3 -B "$d/run.py" build
python3 -B "$d/archive.py"
python3 -B "$d/run.py" coarse
python3 -B "$d/recover.py" build fine fine-late
python3 -B "$d/backfill.py" build history-late history-early
python3 -B "$d/compare.py" --final
```

To regenerate the current report and figure from the available partial observations, run

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/granite-taper-plot python3 -B refactoring/phase-field-fault/example2/taper-resolution/compare.py
```

The independent run and analysis services used for this execution are `granite-taper-comparison` and `granite-taper-analysis`. The latter waits for the physical runs to exit before allocating ranks for the coarse residual recovery.
