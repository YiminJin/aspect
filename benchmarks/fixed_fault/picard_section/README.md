# Prescribed and free rates in the mature Picard section solve

Run the ordinary `single Advection, iterated Stokes` scheme on a stationary
horizontal trace in a 1 m square. The input extends the mature fixed-fault
example. The three material vertices, ordered by increasing x, are at 0, 0.5
and 1 m. Only the first speed is prescribed, at 0.45 m/s. The remaining two
share a section, so their Newton increments are coupled.

## Physical equation and measurement

ASPECT calls `Simulator::solve_stokes_by_picard_iteration`. Its preparation
signal calls `FaultStokesCoupling::prepare_iteration`, which samples the
current bulk iterate and calls `solve_rates`. Picard checks the returned
Stokes solution by equilibrating the section again. The material publishes
the section speeds after timestep acceptance.

For each material vertex i, let Nᵢ be its Q1 shape function, V = Σ Nⱼ Vⱼ
the interpolated speed (m/s), χ the normalized transverse density (1/m),
κ the stage viscosity (Pa s), τ the resolved driving shear (Pa) and f the
resistance (Pa). With the bulk iterate, geometry and incoming material state
fixed, the physical residual and the positive tangent K = −∂r/∂V are

    rᵢ  = ∫ χ Nᵢ [τ − κ χ (V − Vref) − f(V)] dA                 [Pa m]
    Kᵢⱼ = ∫ χ Nᵢ Nⱼ [κ χ + f′(V)] dA                       [Pa s]

Prescribing the speed fixes its **increment** at zero. The two free rows
solve Kff ΔVf = rf. The signed reaction reported here is r₀, driving minus
resistance, evaluated with the original physical row. Its opposite is the
force required to balance that row. The convergence norm is max |rᵢ|/sᵢ on
free rows, where sᵢ = ∫ χ Nᵢ max(|τ|,|f|) dA. The section returns when that
norm is at most 64 times double-precision epsilon.

The first bulk iterate has zero stress and velocity, uniform phase 0.35,
χ = 1/m and Vref = 0. The initialization clock is zero, and its constitutive
interval of 0.02 s gives κ = 0.01/1.01 Pa s for G = 1 Pa and η = 1 Pa s.
The three label shear tractions are (3.25, 3.28, 3.25) Pa. The stateless
benchmark law uses f(V) = [4 + log(V / (1 m/s))] Pa. The constant phase and
aligned cell/section boundaries allow the reference to integrate along x
after integrating the unit height analytically.

The benchmark brackets the first actual Picard preparation using its existing
signal. Each call to the resistance law records the speed it received and
the physical quadrature point. At those same speeds the observer sums the
unmodified `BulkPoint::add_balance` rows on each owning rank before the
solver replaces the prescribed row. The checker reconstructs the three
nodal speeds from the Q1 samples, sums the physical force contributions, and
compares the physical rows, tangent entries and rate increments against Q24
integration and an independent dense solve of the two free equations. A Q8
check verifies the sampled convergence scale. The checker also compares the
original linearized reaction r₀ − (K ΔV)₀ after applying the measured
increment. The prescribed reaction
also remains observable at free-row convergence.

The two successful cases differ only in the minimum speed, 0.10 or 0.35 m/s.
Both free speeds start at 1 m/s. The first run measures the unscaled
correction. Dividing the second run's observed increments by the first run's
increments measures the fraction actually applied to each free speed. The
reference checks it against min(1, 0.9 (Vᵢ − Vmin)/(−ΔVᵢ)) over crossing
vertices. A third case starts the free speeds at the floor with insufficient
drive. It checks the ordinary failure diagnostic and the absence of an
accepted state.

## Reference values

The first undamped free increments are −0.68295369 and −0.77234669 m/s.
The prescribed increment is zero. The fraction in the higher-floor run is
0.757431876752 at both free vertices, giving (0.45, 0.48270911, 0.415)
m/s. The physical prescribed row at the start is −0.0673189940482 Pa m.
After applying the first correction, the original *linearized* row is
+0.0141553445272 Pa m for the full step and −0.00560773287396 Pa m for
the damped step. At convergence of either frozen-bulk section solve, the
*nonlinear* prescribed reaction is +0.00618973794291 Pa m.

The dense oracle integrates each of the eight x intervals with 24 Gaussian
points. It compares the physical rows and tangent with an independent Q8
integration and uses Q8 for the denominator containing the pointwise maximum.
The absolute comparison budget is 3e−12 in the quantity's units (Pa m for
force, Pa s for tangent, m/s for speed, dimensionless for the fraction).
The convergence test separately uses the solver's 64-epsilon threshold.
Omitting only the shared free–free off-diagonal changes the two dense
increments by −0.17727711 and −0.34147684 m/s.

## Reproduction

From the worktree root, build the plugin against the SDK for your ASPECT
executable. The checker takes the executable, plugin and a new output directory,
with an optional MPI launcher. For a single build, use its `aspect-release`
for the candidate. The paths below reproduce the two archived builds. Each
invocation below writes new case directories. The default is one thread per
rank on one and two MPI ranks. The ordinary launcher is `mpiexec`; the
recorded run used the local launcher shown below.

```sh
export PATH=/opt/openmpi/5.0.6/bin:$PATH
export LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export ASPECT_SOURCE_DIR="$PWD" OMPI_MCA_accelerator=null
export DEAL_II_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
patch=benchmarks/fixed_fault/picard_section
work="$PWD/build-picard-section"
sdk="$PWD/build-maxwell-curve/release"
baseline="$PWD/build-fault-timing/publication4/prefix/bin/aspect-release"
candidate="$work/candidate/prefix/bin/aspect-release"
plugin="$work/plugin/libpicard_section.release.so"
mpi="$PWD/build-midpoint-source-review/mpi-failure-local"

cmake -S "$patch" -B "$work/plugin" -DAspect_DIR="$sdk" -DCMAKE_BUILD_TYPE=Release
cmake --build "$work/plugin" -j1
python3 -B "$patch/check.py" "$baseline" "$plugin" "$work/section-baseline" --mpiexec "$mpi"
python3 -B "$patch/check.py" "$candidate" "$plugin" "$work/section-candidate" --mpiexec "$mpi"
```

The mature midpoint regression uses the same executable and its matching
midpoint plugin. It exercises the ordinary physical Stokes rows, section
tangent and accepted DG stresses under both Picard and coupled Newton.

```sh
midpoint=benchmarks/fixed_fault/midpoint_patch/check.py
midpoint_plugin="$PWD/build-fault-timing/publication4/plugins/libmature_midpoint_patch.release.so"
python3 -B "$midpoint" "$baseline" "$midpoint_plugin" "$work/midpoint-baseline" \
  --mpiexec "$mpi" --ranks 1 2 --methods Newton Picard
python3 -B "$midpoint" "$candidate" "$midpoint_plugin" "$work/midpoint-candidate" \
  --mpiexec "$mpi" --ranks 1 2 --methods Newton Picard
```
