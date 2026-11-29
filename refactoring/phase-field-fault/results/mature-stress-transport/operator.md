# Incoming stress in a mature fault step

The three named nodal DGQ2 compositions hold the accepted plane-strain
deviatoric stress in Pa (xx, yy, xy; zz follows from zero 3-D trace). BP3
stores the stress perturbation. Its friction law adds the specified background
once. The exterior tensor describes incoming rock at the time it crosses a
physical boundary. For the fresh BP3 experiment this rock carries the
background loading and zero perturbation throughout the calculation.

## One attempt, in source order

1. `Simulator::start_timestep` calls `PhaseFieldFault::update` to select the
   Maxwell interval, reset the trial geometry and initialize the trace from
   the accepted phase as needed. At initialization the Maxwell interval can
   be 100 s while the physical transport and spin duration is zero.
2. Both qualified global solver schemes call
   `Simulator::assemble_and_solve_composition` once. At the first composition
   with method `mature fault stress`, `Transport::advance_mature_stress_fields`
   (in `source/simulator/solver/explicit_composition.cc`) checks the DG blocks
   for prescribed DoFs collectively and reads the three components by name
   from `old_solution`. For positive
   duration it calls `Transport::advect_stress` once, with the velocity from
   that same vector. The stage returns owned coefficients keyed by CellId.
   Other compositions can precede or follow this group. Bounded moving phase
   keeps its own Bernstein field update.
3. For each stress component and test function $v$ the volume and face
   operators form $M\dot\tau=\int_K\tau(u^n\cdot\nabla v+v\,\nabla\cdot
   u^n)-\int_{\partial K}v(u^n\cdot n)\widehat\tau$. Gauss(8) volume and
   face rules use physical gradients, outward normals and mapped weights.
   A coarse face integrates each adjacent child's trace over its subface.
   A fine face evaluates the coarse polynomial at the same physical points.
   After the local inverse mass the result has units Pa/s. The directional
   speed CFL bound is 0.1. The three SSPRK stages exchange current-stage
   coefficients and evaluate exterior values at $t,t+h,t+h/2$.
4. `FaultStokesCoupling::prepare_parent` projects the transported tensor
   rotated by the spin of the **accepted** velocity gradient minus the
   accepted slip gradient. Its owned DG coefficients stay fixed in every
   subsequent Picard iteration, Newton difference and line search. The
   temporary spatially transported tensor can now be released.
5. At a boundary-spanning trace `sample_bulk` uses the relaxed parent to
   resolve shear and, for resolved friction, normal compression at section
   samples. `stokes_stress_offset` uses the same parent plus the projected
   slip stress in the momentum load $-\int\varepsilon(v):\tau_\mathrm{offset}$.
   The effective viscosity multiplying the trial strain rate stays in the
   ordinary Stokes block. Interior Picard uses the Q8 returned projection
   with its coupled convergence check. The two physical consumers therefore
   see the same translated history while solving for the current fields.
6. The time manager decides whether to repeat. After a veto the field stage
   recomputes from `old_solution` at the new duration. After acceptance
   `FaultStokesCoupling::accept_step` publishes the constitutive endpoint to
   the solution blocks and material labels. Normal postprocessing and
   checkpointing read that pair. The temporary tensor, rotation and stage
   halos are rebuilt on restart.

The two core dispatch changes in `source/simulator/core.cc` associate this
method with its top-level material and exclude it from implicit advection
matrix allocation. Per-field validation in `source/simulator/parameters.cc`
requires a two-dimensional DGQ2 stress composition. The mature material
requires the three named components, single-advection scheduling and Q2
velocity. Its boundary-spanning phase remains static. The growing midpoint
method calls its own native material update with the accepted stress and
cohesive strain at quadrature points; it has no spatial transport of that
native tensor in this change.

The unmodified donor at abbc9b0c0 documents the unlimited smooth and signed
jump in PF4_REPORT.md and PF4_LIMITER_REPORT.md in
doc/reconstructed_fault/particle_free. Its moving and historical BP3 decks
used different stress transport choices. The archived historical BP3 deck
is a changed-physics comparison for the positive-duration tests here.

## Curved and homogeneous controls

In the serial public 16 × 16 curved case, an independent strong-form DG
replay at 25 ms recovered the measured cell-mean relaxed parent shear to
5.47e−17 Pa. Reversing only the slip spin gave 8.23e−4 Pa error. Reading the
old receiving-cell tensor in this transported run gave 2.97834e−4 Pa error
at the original 2e−13 Pa tolerance. A NaN in one accepted velocity-gradient
sample also failed the checker. On the retained transport-off public run
the historical analysis gave 5.99e−17 Pa correct-sign and 8.25e−4 Pa
wrong-sign error.

The two 16 × 16 public trajectories agree exactly at 0 and 12.5 ms by
material ID and native (CellId, q). At 25 ms carrying the nonuniform tensor
changes speed by up to 1.75488e−5 m/s, slip by 2.19360e−7 m, age by
1.95434e−4 s and native stress by 2.47438e−3 Pa. Likewise the fitted free-32
trajectory meets the frozen Q8 tolerances at the first two clocks. At
25 ms all 38 labels exceed the historical rate, slip and age budgets; maximum
absolute differences are 1.33742e−3 m/s, 1.67177e−5 m and 1.94218e−2 s.
The strict historical audit still reports those differences. Both
stationary-stress references retain their original values and tolerances.

The homogeneous donor control specifies what enters its two open faces.
On the first physical interval the top admits the zero initial stress.
On the second the bottom admits the uniform 0.0325 Pa shear of the
accepted parent. This preserves spatial homogeneity under actual transport.
With zero incoming shear at the bottom the original 25 ms check instead
measured 0.167272 m/s against 0.167244 m/s. The matched-inflow case passes
the original clocks, rates, ages, slip and all three stress components.
The same two-rank moving-column control retains its own exterior history.

Run from the worktree root, with the SDK observers built as in MECHANICS.md.
Use fresh output paths.
```bash
ROOT=$PWD
I=$ROOT/build-mature-transport/install
M=$ROOT/build-mature-transport/mechanics
W=$ROOT/build-mature-transport
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 DEAL_II_NUM_THREADS=1
export ASPECT_SOURCE_DIR=$I
mkdir "$W/public-replay"
cat > "$W/public-replay/case.prm" <<EOF_PRM
include $I/benchmarks/fixed_fault/curved_mature/curved_mature.prm
set Additional shared libraries = $M/layered-build/liblayered_moving_fault.release.so
set Output directory = $W/public-replay/output
subsection Postprocess
  set List of postprocessors = moving fault samples, mature fault statistics
end
EOF_PRM
"$I/bin/aspect-release" "$W/public-replay/case.prm"
python3 benchmarks/fixed_fault/curved_mature/check_curve.py "$W/public-replay/output"
python3 benchmarks/fixed_fault/curved_mature/check_curve.py build-newton-scheme/public/picard/output
cmake -S benchmarks/fixed_fault/phase_ridge -B "$W/ridge-plugin" -DAspect_DIR="$I/lib/cmake/Aspect"
cmake --build "$W/ridge-plugin" -j1
python3 benchmarks/fixed_fault/phase_ridge/run.py "$I/bin/aspect-release" \
  "$W/ridge-plugin/libphase_ridge.release.so" "$W/free-32" free 32
# Expected strict failure at 25 ms for this changed physical history.
PYTHONPATH=benchmarks/fixed_fault/phase_ridge python3 -c "from pathlib import Path; from check import check_case; check_case(Path('$W'),'free',32)"
```

The final production pin for the package, 1571296ec, was tested again with
all three mechanics observers built from scratch against its installed
Release SDK. In the commands in MECHANICS.md, the build directories in
this replay were final-probe, final-layered and final-test-plugins and
the two output directories were guard-mechanics and guard-face. Both
drivers passed. The full moving-layered comparison also covered displacement
in both directions, migration between two MPI owners, retries, a checkpoint
continuation, the constant-viscosity case and the homogeneous boundary control.

Additional commands from the root (same variables and thread settings as above):

```sh
MPI=/opt/openmpi/5.0.6/bin/mpiexec
ASPECT_SOURCE_DIR=$PWD python3 benchmarks/fixed_fault/check_lifecycle.py \
  "$I/bin/aspect-release" "$M/test-plugins-build/libfixed_fault.release.so" "$W/homogeneous-final"
ASPECT_SOURCE_DIR=$PWD python3 benchmarks/fixed_fault/check_lifecycle.py \
  "$I/bin/aspect-release" "$M/test-plugins-build/libfixed_fault.release.so" "$W/stationary-final" --case stationary_fault
python3 -u benchmarks/layered_moving_fault/run.py "$I/bin/aspect-release" \
  "$M/layered-build/liblayered_moving_fault.release.so" "$M/test-plugins-build/libfixed_fault.release.so" \
  "$W/layered-all" --mpiexec "$MPI"
MPLBACKEND=Agg python3 -B benchmarks/layered_moving_fault/check.py "$W/layered-all" \
  build-4c/donor/output "$W/layered-all.png" --zero build-4c/donor-zero/output --reverse build-4c/donor-reverse/output
cmake -S benchmarks/fixed_fault/transfer_work -B "$W/transfer-plugin" -DAspect_DIR="$I/lib/cmake/Aspect"
cmake --build "$W/transfer-plugin" -j1
python3 benchmarks/fixed_fault/transfer_work/run.py "$I/bin/aspect-release" \
  "$W/transfer-plugin/libtransfer_work.release.so" "$W/transfer-first"
```

The virtual-shear control gives 0.494235968292736 m from the actual Stokes
load and 0.494235968292737 m from the section row. Both use the same Q8
point samples; the independently split integral of the middle hat is 0.5 m.
