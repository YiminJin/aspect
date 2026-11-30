# Historical 60° BP3-QD thrust on Stampede3

Start from zero slip and the 5,776 initial ages in `historical-vertices.txt`. Edit `production.prm` for the scientific inputs. The finite 150 × 50 km box solves friction at IDs 0–4000, from the surface to just short of 40 km down dip. The shared ID 4001 at 40 km and IDs 4002–5775 to the base at 57.735 km creep updip at 1e−9 m/s. The last free segment interpolates between its free and prescribed endpoints. The same plate speed sets the wall velocity through the integral of the transverse AT1 slip density. The top is traction-free. The native core supplies mature fault mechanics, aging and timestep selection. The extension supplies the historical spatial law, loading, mesh and observers.

Under `Material model / Phase field fault`, the production input sets `Slip speed prescription = BP3 deep creep` and `Deep creep start arclength = 40000` m. Change only the selection to `set Slip speed prescription = none` to start a fully frictional control in a fresh directory. Initial slip rate sets the free initial guess. Reference speed belongs to RSF. A prescribed station advances its slip and state age at the imposed speed.

The production input selects the coupled Newton correction for velocity, pressure and slip rates with one top-level line.

```text
set Nonlinear solver scheme = single Advection, iterated Newton Stokes
```

For a fresh Picard comparison, change this line to `set Nonlinear solver scheme = single Advection, iterated Stokes`. Both solvers advect the accepted perturbation tensor with the accepted rock velocity once per physical attempt, before rotation and Maxwell relaxation. The three DGQ2 fields `stress_xx`, `stress_yy` and `stress_xy` use `explicit DG SSPRK3`. The prescribed phase and temperature are static. Visualization writes the accepted tensor under these composition names and also as the physical stress diagnostics `fault_tau_xx`, `fault_tau_yy` and `fault_tau_xy`. The historical AT1 initial composition model sets the three DG stress fields to zero. The boundary composition function sets their incoming values on the left, right, top and bottom walls. The exterior reservoir carries the prescribed background thrust shear and compression only, so its perturbation (xx, yy, xy) is (0, 0, 0) Pa at every inflow boundary and time. The friction calculation adds the background once. The 20 m filter applies to the resolved normal perturbation.

## Build the matching software

Load the same Intel compiler, MPI, deal.II and dependency modules for the core build, extension build and job. Set `ASPECT_SOURCE` to the pf-rsf checkout at the qualified commit in the shipped `CORE_REVISION`, `DEAL_II_DIR` to the matching MPI deal.II SDK, and `ASPECT_PREFIX` and `CORE_BUILD` to dedicated installation and build directories. Set `BP3_ZIP` to the absolute path of this archive and `TACC_ALLOCATION` to your allocation. Stampede3 supplies `SCRATCH`. Keep icpx and the finite-arithmetic compiler settings for both builds.

```bash
test "$(git -C "$ASPECT_SOURCE" rev-parse HEAD)" = "$(unzip -p "$BP3_ZIP" bp3/CORE_REVISION)"
cmake -S "$ASPECT_SOURCE" -B "$CORE_BUILD" -DCMAKE_BUILD_TYPE=Release \
  -DUSE_MPI=ON -DCMAKE_CXX_COMPILER=icpx -DDEAL_II_DIR="$DEAL_II_DIR" \
  -DASPECT_ADDITIONAL_CXX_FLAGS="-fno-finite-math-only -fp-model=precise" \
  -DCMAKE_INSTALL_PREFIX="$ASPECT_PREFIX"
cmake --build "$CORE_BUILD" -j4 && cmake --install "$CORE_BUILD"
```

MPI support is inherited from deal.II. Verify that its installed configuration has DEAL_II_WITH_MPI enabled. The coupled solver is part of the ASPECT core. Rebuild the extension against that installation before validating the new input.

Extract in a fresh parent directory for this deployment. `mkdir` below must succeed before unpacking.

```bash
export BP3_DEPLOY="$SCRATCH/bp3-deep-creep"
mkdir "$BP3_DEPLOY" && unzip "$BP3_ZIP" -d "$BP3_DEPLOY"
cd "$BP3_DEPLOY/bp3/plugins"
cmake -S . -B . -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=icpx \
  -DCMAKE_CXX_FLAGS="-fno-finite-math-only -fp-model=precise" \
  -DAspect_DIR="$ASPECT_PREFIX/lib/cmake/Aspect"
cmake --build . -j4
test "$(realpath aspect-release)" = "$(realpath "$ASPECT_PREFIX/bin/aspect-release")"
cd "$BP3_DEPLOY/bp3"
./plugins/aspect-release --validate production.prm
sbatch -A "$TACC_ALLOCATION" submit.sh start
```

The launcher runs on two ICX nodes with 80 MPI ranks per node and one thread per rank. It checkpoints and verifies step 1, resumes and verifies step 3, then continues in the same allocation. Startup checks use actual cell widths on the support and at each contact, accepted clocks, all material histories, native frames and three resolved slip-density cuts. The total mesh count is informational. The launch log records the binary revision, effective parameter files, hashes, paths and rank layout under `jobs/`. An exclusive lock prevents overlapping writers. Keep the original installation, inputs, jobs directory and output together.

## Time and output controls

The Maxwell initialization interval is 100 s. The first physical ceiling is 4e6 s, the subsequent ceiling 4e7 s and the growth cap 25%. For each identity with b > 0 and a ≤ b the slip budget in units of Dc is 0.5 a/b. All ages obey |Δ ln Θ| ≤ 0.2. The 0.99 margin applies to proposals. A solved trial uses the unscaled budgets. At 16 km a=b, so that station allows Dc/2. Velocity-strengthening stations retain the log-age budget. Stations at and beyond the creep cutoff also maintain the imposed speed. ASPECT checks the bulk nonlinear residual at 1e−8 and solves the linear system at 1e−9.

Quiet bulk output uses the 100-year time cadence, a 1 m per-ID accumulated slip interval and ASPECT's step-count cadence. Full profiles use one year or 0.1 m. Both writers capture the accepted onset and completion. Peak and station statistics cover every accepted step. Onset is the first accepted peak ≥0.001 m/s. Completion is the fifth consecutive subsequent accepted peak below that threshold. The statistics record the two bracketing clocks for each milestone. A run also stops at 1,500 Julian years. During the bounded startup checks both writers emit every accepted step. Cadences do not change the physical timestep.

`shear_Pa` is the projected mechanical shear in Pa, positive updip. The second comment line lists the inclusive prescribed ID ranges actually used by the solver. The traction tool reports the rate control, mechanical shear, mechanical shear minus ηrad V, raw compression and friction-used compression at each accepted ID and clock. Compression is positive in closure. Free rows solve the weak friction balance. Prescribed rows can carry a reaction, so the CSV leaves their `frictional_shear_Pa` column empty.

```bash
cd "$BP3_DEPLOY/bp3"
python3 tools/tractions.py historical-output/fault-profile-0000001.txt > startup-tractions.csv
python3 tools/history.py historical-output/statistics accepted-history
# Optional full-field reconstruction requires NumPy 2+, SciPy and VTK.
OPENBLAS_NUM_THREADS=1 python3 tools/check_historical.py historical-output --through-step 3
```

## Resume this fresh run

A native wall-time criterion uses the remainder of the 48-hour allocation with 30 minutes reserved for checkpointing. Checkpoints also run every 1,800 wall seconds. Monitor actual solve and filesystem time and increase the reserve if needed. To stop at an accepted boundary, create `historical-output/terminate-aspect` and wait for the checkpoint. Preserve and move aside that file before resuming.

```bash
cd "$BP3_DEPLOY/bp3"
cat historical-output/startup-step-{1,3}.ok
sbatch -A "$TACC_ALLOCATION" submit.sh resume
```

A resume checks the run identity, hashes, native checkpoint and completed startup markers. The solver log and the completion marker identify the termination criterion. The historical donor's warm interseismic steps averaged 63.16 s on 160 ranks. Measure the current solver on the server before extrapolating a first-event date.
