# Physical Stokes rows at a common midpoint

Use the Cartesian Q2/Q1 element on an 8 by 8 unit square. Fix the following
budgets before running either operator. For physical row and tangent comparisons
allow 2e-11 absolute plus 2e-11 times the absolute reference, in Pa m for
momentum and m²/s for continuity (unit out-of-plane thickness). Apply these
budgets to both free rows and reactions. For endpoint coefficients allow
2e-10 Pa absolute plus 2e-11 relative, and for integrated mechanical power
2e-11 W/m absolute plus 2e-11 relative. These are the established mature patch
budgets applied to row scales of order one. Compare rational transfer profiles
against their respective discrete quadratures, and separately report their
differences from refined continuum integration.

## Physical state and equations

The inputs extend the growing and mature decks in `benchmarks/growing_fault/formed_reduction`.
The observer follows the final cell assembler and the affine scatter in
`benchmarks/fixed_fault/midpoint_patch`. Coordinates below are in metres and
the width and height are both 1 m. All four walls prescribe velocity and one
pressure coefficient at the origin prescribes 0.5 Pa. Gravity is zero. The
square has 64 affine cells and no hanging nodes. There is no balanced
reference velocity. Each rank contributes owned cells and raw wall reactions.

The step lasts 0.025 s. With half-duration h = 0.0125 s, G = 100 Pa and
η = 20 Pa s, the parent weight is B = 1/(1+hG/η) = 16/17 and the stage
viscosity is κ = hGB = 20/17 Pa s. The physical stage trial is
u = (0.3y, 0.3x) m/s, p = 0.5 + 0.16x − 0.1y + 0.08xy Pa. It has shear
and zero spin. The transported deviatoric parent T in Pa has
Txx = Tyy = 1 + 0.3y, Tzz = −2Txx and Txy = 0. The startup wall velocity
is horizontal along the parent isolines. Its in-plane eigenvalues are equal.
The checker verifies the parent at the material points.

Let t and n point along +x and +y. For engineering slip rate γ in s⁻¹ and
D = sym ∇u, the midpoint stress for this test in Pa is

    τm = B T + 2κ (D − I div(u)/3) − κ γ (t⊗n + n⊗t).

The zero out-of-plane strain enters the three-dimensional deviator. The
independent Cartesian Q2 velocity tests w and Q1 pressure tests q give

    Ru(w) = ∫ [τm : sym ∇w − p div(w)] dA       [Pa m]
    Rp(q) = −∫ q div(u) dA                      [m²/s]
    τend  = 2 τm − T                             [Pa]

The direction δu = (0.08x² + 0.07y, −0.12y² + 0.07x) m/s and
δp = 0.2x + 0.1y Pa has div(δu) = 0.16x − 0.24y. Its constant shear
perturbation changes the growing strip traction at fixed integrated speed.
Consequently δγ vanishes for this particular direction. The tangent uses
2κ dev(sym ∇δu) and both signed pressure couplings. The wall values change
along the direction. The pressure datum has zero increment.

The offline checker repeats the element integral with the plane-strain
one-third divergence correction omitted. It reports the first free
momentum row that rejects this directional derivative. A second growing
direction δu = (y²/2, 0) m/s, δp = 0, keeps the parent, phase, plane and
section rate fixed. Its engineering shear variation is y. The mobility
fraction F is symmetric about y = 1/2, so each section traction changes by
κ/2 Pa and the local slip-rate variation is δγ = F(y)(y − 1/2) s⁻¹.
In particular, this quantity is nonzero in the section-split cell
[1/4, 3/8] × [3/8, 1/2] m. The independent momentum integral uses the
shear contribution κ(y − δγ). The probe compares the condensed momentum,
continuity and phase actions with centered residuals at steps 10⁻³ and
10⁻⁴. It also recovers δγ directly from the two native endpoint shear
increments. Both endpoint evaluations start from the same incoming state.

On the mature path ASPECT assembles its incompressible Stokes terms, its
plane-strain divergence correction, and the material's `FaultStressLoad`.
The probe evaluates the actual cell matrix and stress RHS at the supplied
trial, before eliminating wall and pressure rows. It independently multiplies
the assembled global matrix on the free columns and subtracts the lifted RHS
reconstructed with ASPECT's affine scatter. The tangent includes the action
of the constrained columns on the changing wall lift. The pressure unknown
is p/S and the continuity row must be divided by the Simulator's pressure
scale S. Dirichlet reactions are the raw rows of A x − b.

On the growing path the production `FaultStageSystem::assemble_stage` consumes
(h u, p/G, d). The probe retains the accepted phase coefficients and sets the
phase direction to zero. Multiplying its native momentum row by G and
dividing its continuity row by h recovers the physical equations. Eliminating
the traction border gives δf = −J_fx δx before applying the bulk Jacobian.
Centered residual differences at 1e−3 and 1e−4 check the resulting action.
Geometric constraint interpolation and its transpose reduce to identity on
this mesh. The growing hanging-node case in
`benchmarks/growing_fault/check_stage_constraints.py` exercises the master
rows with a nonzero prescribed wall velocity.

## Prescribed slip and work

The stationary trace at y = 0.5 has three sections with boundaries at x = 1/3
and 2/3. A constant V = 0.04 m/s is representable by both mature Q1 vertex
speeds and growing strip speeds. The benchmark prescribes every vertex and
uses the kinematic relation f = (Vfree − V)/M in the growing resistance
interface. Both calls start from the same history. Friction, age evolution
and plane selection do not set this rate. The initial growing trace already
covers the three section centres. The stored cohesive strain starts at zero.

First the probe sets V = 0. Uniform resolved shear gives zero local slip at
every native point, so all cells test the intact Maxwell bulk contribution.
A strictly positive normal integral is needed on a mature trace. The ridge
also exercises 48 cells with d = 0 throughout. Then the probe sets V = 0.04
at the same fields. To change just the physical transfer profile, replace the
constant phase d = 0.2 by d = 0.2 max(0, 1−8|y−0.5|)² in both the initial
and boundary composition. The two branches of the runner do this together.

For the chosen degradation and virgin cohesive state, put E = 4d(1+d)/(1−d)²
and F = E/(1+E). The analytic mature shear density is E/∫E dy. The growing
mobility density is F/∫F dy. Multiplying by V gives γ. Both densities are
1/m on the uniform control. The mature fault projects the Q8 cell moments of
its slip stress onto DGQ2 and ASPECT tests that projection on Q3. On affine
cells every strain test lies in tensor-product Q2, so its slip work equals
the Q8 work. Mature normal rays use adaptive Q12. Growing integrates Q6
along each section span and chord, splitting the cell at a section boundary,
and normalizes its area sum by section length. The NumPy reference builds
Q1/Q2 shape gradients in physical coordinates, integrates both discrete
measures, and evaluates their continuum limits at Q24 and Q32 independently
of the exported samples. It checks the local rates, cut-cell areas, and the
power (R₀−Rᵥ)·u against ∫ κ γ (∂y ux + ∂x uy) dA in W/m.

The normal positive step publishes all three DGQ2 stresses. Its actual
imposed speed is 0.04 m/s on the uniform control, and the positive floor
1e−30 m/s on the ridge to keep an affine analytic solution. Even at the
profile maximum that floor changes the endpoint by less than 4e−29 Pa.
The checker reads the accepted phase, velocity, pressure and stress after publication.
The equilibrium pressure for the ordinary step is 0.5 + 0.3 B y Pa.
The separate finite-slip ridge trial checks native endpoints and row loads
at 0.04 m/s before publication.

The original positive floor is below the strip-rate transfer roundoff on
the distributed Krylov backend. For a matched comparison of both growing
backends, use `--ridge-speed 1e-22 --growing-nonlinear-tolerance 1e-15`.
The former changes the ordinary ridge startup rate and its analytic stress
by less than 4e−21 Pa. The latter resolves the accepted pressure to the
existing endpoint budget on both backends. The common operator trials still
use 0 and 0.04 m/s. The finite-slip check pins the signed mature-minus-growing
x-momentum row at (0.1875, 0.4375) m to +0.00567625787210 Pa m.

## Run from the worktree root

Use a Release SDK configured at the same source revision as the executable.
The commands below reproduce the recorded run in a fresh destination. The
runner uses one numerical thread per rank. A standard installation can use
the default launcher, mpiexec, by omitting the launcher option.

```sh
export PATH=/opt/openmpi/5.0.6/bin:$PATH
export LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export ASPECT_SOURCE_DIR="$PWD" OMPI_MCA_accelerator=null
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 DEAL_II_NUM_THREADS=1
patch=benchmarks/fixed_fault/bulk_stokes_patch
work="$PWD/build-bulk-stokes-patch"
exe="$PWD/build-fault-timing/publication4/prefix/bin/aspect-release"
lib="$work/plugin/libbulk_stokes_patch.release.so"
mpi="$PWD/build-midpoint-source-review/mpi-failure-local"
sha256sum --check build-fault-timing/publication4/SHA256SUMS
cmake -S "$patch" -B "$work/plugin" -DAspect_DIR="$PWD/build-maxwell-curve/release" -DCMAKE_BUILD_TYPE=Release
cmake --build "$work/plugin" -j1
python3 -B "$patch/run.py" "$exe" "$lib" "$work/final" --mpiexec "$mpi"
python3 -B "$patch/run.py" "$exe" "$lib" "$work/final" --inspect
python3 -B "$patch/plot.py" "$work/final" "$work/transfer.png"
```

For the matched case, repeat the runner with the two options above for
each of `--backend direct` and `--backend 'distributed Krylov'`, using a
fresh directory for each. To compare assembly costs between builds, supply
the executables and their matching probes to the timing runner.

```sh
python3 -B "$patch/cost.py" "$baseline" "$baseline_plugin" "$candidate" "$candidate_plugin" \
  "$work/cost" --mpiexec "$mpi" --pairs 5
```

After one discarded warmup pair, this command alternates launch order.
Each observer times its stage setup and the existing two linearization,
five residual and two endpoint-recovery evaluations. For each call the
comparison uses the largest elapsed time across ranks before taking the
median by mode within a run. The timestep timer and solve counts come
from the ordinary simulation. Retain the per-rank CSV files to inspect
the timings or repeat the summary with `--inspect`.
The additional nonuniform-shear evaluations run outside these timers.
`--inspect` can replay row exports made before this probe was added.

The offline replay includes the wrong-time-level control. It substitutes the
endpoint stress in the zero-slip momentum integral and reports the first
failing free velocity row ordered by component, x and y. Results and the
production ownership recommendation are in the [comparison record](../../../refactoring/phase-field-fault/results/bulk-stokes-patch/README.md).

## Varying prescribed speed

The companion comparison prescribes $V(x)=0.04(0.5+x)$ m/s on the unit horizontal
trace, with $x$ in metres. It checks the two operators against independent quadrature
and their physical section reactions, then uses the formed-reduction inputs to check
accepted slip and recoverable energy over 25 ms. Run it with the corresponding
Release plugins and a fresh destination.

```sh
python3 -B benchmarks/fixed_fault/bulk_stokes_patch/varying_transfer.py \
  "$aspect" "$bulk_plugin" "$formed_reduction_plugin" "$output"
```
