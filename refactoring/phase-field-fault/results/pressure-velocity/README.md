# Shared cell pressure–velocity coupling

The reference is `b2095dfd71e9f185f62cee82e224dca38d57a6e2` on `pf-rsf`.
Its archived Release executable has SHA-256 `895b6b19b5ac815aebbbb314baedccb2cc941a2ec28d0a5ce359cd97374dee25`.
The implementation is `995dde26fed175b98c054cbeb0151d53f4702b0b`. Its Release executable has SHA-256 `859352682a0729a15c5aca8f1849e34cd48f19f04fd4deac771c9d119383975c`.
The filename change is independently reviewable at `ac8153ffc`. The paired
header and implementation are now `include/aspect/simulator/solver/fault_stokes_coupling.h`
and `source/simulator/solver/fault_stokes_coupling.cc`.

## Discrete equations and ownership

For velocity shape function $v_j$ and pressure test $q_i$, define
$B_{ij}=-\int_K q_i\,\nabla\!\cdot v_j\,dA$ (metres in plane strain).
The pressure force is $B^T p$ in Pa m, and continuity is $Bu$ in m²/s.
The same entries act on a direction $(\delta u,\delta p)$ for the derivative.
At the midpoint $t_n+h$, growing stores $z=hu$ and $s=p/G$, with
$h=\Delta t/2$ in seconds and shear modulus $G$ in Pa.
Consequently $G B^T s$ and $Bz/h$ are the two physical rows.
Stress, slip, phase and their derivatives still use their own constitutive and transfer operators.

Ordinary ASPECT Stokes enters `StokesIncompressibleTerms::execute` during system
assembly. The release analogue is the same assembler in ASPECT 3.1.0
(`0d97d2d33`). Its full scratch and copy data belong to the Stokes system
and its quadrature, while growing already has mapped shapes on its cut cells.
The shared operation accepts only the data needed for a cell integral.
The ordinary assembler supplies mapped shape values, velocity divergences, the ASPECT
pressure scale and the cell quadrature weight to `Assemblers::assemble_pressure_divergence`
and inserts the two adjoint entries into its existing local matrix, applying
the pressure scale to the test shape first in each direction.
The equal-order stabilization and prescribed-dilation terms have their original
assembly and scaling. Growing enters `MidpointSystem` from the coupled fault solve.
It uses unit pressure scale with the variables above and constructs the cell
block once per attempted timestep using its native strip-split quadrature.
The residual, its two Jacobian blocks and the continuity predictor consume this
block. The predictor retains its quadrature-based unsigned roundoff estimate.
There is no additional global Stokes matrix or solve. An unconstrained Q2/Q1
cell stores 72 doubles and 22 local indices (664 bytes of entries and indices,
excluding container and allocator overhead).

For a hanging face, growing interpolates both test and trial shapes onto
independent masters before integrating $P_p^T B P_u$. The full trial contains
the inhomogeneous velocity lift. A prescribed velocity therefore contributes
to continuity, and a prescribed pressure contributes to momentum. Homogeneous
corrections keep those values fixed. The residual at a prescribed row gives its
signed reaction before row replacement. Distributed assembly adds off-rank
contributions to the owner. Cell blocks and evaluations belong to the attempt.
The fault material retains accepted history until the simulator accepts the
endpoint.

## Test states and acceptance budgets

The uniform-mesh patch has 64 cells, 578 momentum rows, 81 continuity rows,
128 wall reactions and one pressure datum. It checks the two formulations at
the same trial velocity, pressure and transported stress at 12.5 ms, and
checks the accepted 25 ms endpoint separately. The ridge load uses 0.04 m/s.
The independent row, tangent and power budget is $2\cdot10^{-11}$ absolute plus
$2\cdot10^{-11}$ relative. Endpoint stress and pressure use $2\cdot10^{-10}$
Pa absolute plus $2\cdot10^{-11}$ relative. The checks use the full precision
of the identified x-momentum row at (0.1875, 0.4375) m. [Bulk equations and patch](../../../../benchmarks/fixed_fault/bulk_stokes_patch/README.md)

The default growing direct case uses a ridge startup prescription of
$10^{-30}$ m/s. On the pinned baseline, distributed Krylov rejects this input
before publication. For strip 0 the signed root is $+10^{-30}$ m/s and stored
shear increments reconstruct $-5.34375\cdot10^{-30}$ (one rank) and
$-2.6963\cdot10^{-30}$ m/s (two). The transfer roundoff budgets are
$8.91688\cdot10^{-28}$ and $9.01853\cdot10^{-28}$ m/s. The absolute error
must also be smaller than the nonzero root magnitude for its sign to be
resolved. At a startup speed of $10^{-22}$ m/s, the original one-rank
Krylov nonlinear tolerance accepts pressure 0.4999999997531026 Pa at
(0.125, 0) m, against 0.5 Pa. For the matched runs both backends therefore
use $10^{-22}$ m/s at startup and the ordinary growing nonlinear tolerance
$10^{-15}$. The physical trial, quadratures and comparison tolerances are
identical to the original patch.

The adaptive growing case prescribes $(0.002+0.001y,\,0.001x)$ m/s on the
walls. The trial adds a boundary-vanishing Q2 bubble with nonzero local
divergence. Its pressure is bilinear. A second polynomial direction has
homogeneous wall and datum data. Full-cell four-point Gauss in each axis
integrates the physical polynomials independently of the strip quadrature.
The test reconstructs coarse-face interpolation from geometry, then adds the
raw slave test integrals to their coarse masters. Subtracting a zero-pressure
trial isolates the pressure force from the constitutive stress. In the
partitioned case four coarse faces cross a rank boundary. Both backends
advance this case to 5 ms. [Adaptive check](../../../../benchmarks/growing_fault/check_stage_constraints.py)

## Adaptive mesh results

There are 77 cells, 714 velocity and 98 pressure coefficients, including 48
Q2 and eight Q1 hanging coefficients. The maximum prescribed wall speed
component is 0.003 m/s. The table gives maximum absolute errors against the
independent polynomial integral across the direct and distributed Krylov
runs on one and two ranks. Each adaptive row must satisfy $2\cdot10^{-11}$
in its physical units.

| Physical row | Unit | Baseline residual | Candidate residual | Baseline and candidate derivative |
|---|---|---:|---:|---:|
| Free momentum | Pa m | 1.79e−15 | 8.36e−16 | 1.17e−16 |
| Wall reaction | Pa m | 1.62e−15 | 7.43e−16 | 6.97e−17 |
| Free continuity | m²/s | 9.49e−20 | 7.19e−19 | 8.64e−20 |
| Datum reaction | m²/s | 4.03e−21 | 1.74e−20 | 2.12e−22 |

Omitting the slave test contributions changes a momentum row by 0.119227 Pa m
and a continuity row by $9.64355\cdot10^{-6}$ m²/s. Omitting the wall lift
changes continuity by $5.98958\cdot10^{-4}$ m²/s. All eight baseline and
candidate solves took one continuity projection and five Newton solves,
including two positive directions, four backtracks and one plane change.
The largest accepted mechanics and projected-phase norms were $1.27\cdot10^{-11}$
and $5.33\cdot10^{-9}$ against tolerances $10^{-9}$ and $10^{-7}$.
The original two-rank hanging tests retained exact transfer transpose work;
the largest constrained-master reaction directional-difference error was
$3.80\cdot10^{-13}$ relative. A prescribed dependent datum was rejected
before endpoint publication.

## Common bulk rows and ridge

Maximum candidate errors against the independent cell integrals across both
phase profiles, both growing backends on the matched input and the original
direct control follow. Momentum entries have units Pa m, continuity entries
m²/s and DG stress Pa. Every physical row is checked individually.

| Route | Ranks | Free momentum | Free continuity | Wall reaction | Datum reaction | Momentum derivative | Continuity derivative | Accepted DG |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Mature | 1 | 1.34e−15 | 5.66e−18 | 8.43e−16 | 3.54e−19 | 3.71e−16 | 2.60e−18 | 5.02e−12 |
| Mature | 2 | 1.26e−15 | 5.66e−18 | 6.52e−16 | 3.54e−19 | 3.71e−16 | 2.60e−18 | 5.05e−12 |
| Growing | 1 | 3.92e−16 | 1.73e−17 | 3.75e−16 | 1.36e−19 | 4.06e−16 | 5.20e−18 | 2.93e−13 |
| Growing | 2 | 2.65e−16 | 1.73e−17 | 1.53e−16 | 1.36e−19 | 4.06e−16 | 5.20e−18 | 2.96e−13 |

At the common finite-slip trial the mature and growing free x-momentum rows
are +0.0365147822389 and +0.0308385243668 Pa m, respectively. Their signed
difference is **+0.0056762578721 Pa m**. The mature and growing powers are
**0.0282352941174 and 0.0282352941176 W/m**. Each run passes the existing
continuum and discrete checks. The crossing cell retains its first-section
area of 0.0106459670576 m² (mature Q8) and 0.0104166666667 m² (growing
cut Q6). On both backends all measured directional actions are identical
between revisions. The largest baseline-to-candidate free momentum, wall,
free continuity and datum differences are $8.94\cdot10^{-17}$ Pa m,
$7.64\cdot10^{-17}$ Pa m, $1.81\cdot10^{-17}$ m²/s and
$1.23\cdot10^{-19}$ m²/s, respectively. Substituting endpoint stress into
the stage momentum equation still fails first at row 17, free y-momentum
at (0.0625, 0.0625) m, by +0.00012254902 Pa m.
[Spatial pattern, loading and signs](../bulk-stokes-patch/README.md)

The default direct ridge case passed on both rank counts and revisions.
The default $10^{-30}$ m/s Krylov case fails the same strip-0 acceptance
condition on the candidate, with reconstructed rates of $+4.50341\cdot10^{-30}$
and $+3.26021\cdot10^{-30}$ m/s. With the resolved startup and the original
nonlinear tolerance, the candidate's first pressure defect is
$-2.45900\cdot10^{-10}$ Pa on one rank at (0.125, 0) m. On two ranks the
first defect is $-2.74328\cdot10^{-10}$ Pa on the baseline and
$-2.73496\cdot10^{-10}$ Pa on the candidate at (1, 1) m, where the independent
pressure is 0.7823529411764706 Pa. The matched nonlinear tolerance passes
all accepted pressure checks.

## Ordinary ASPECT and evolving-seed controls

The ordinary Q2/Q1, stabilized Q1/Q1 and DG-pressure/direct controls match the
baseline in every printed statistics and normalized screen entry. The DG
case ran on one and two ranks. The pressure scale is 50 in the DG case.
Applying this scale to the test shape first in both off-diagonal blocks
preserves upstream arithmetic. An initial implementation that used a single
scaled entry for both directions changed the initial top heat flux by
$-1.73\cdot10^{-6}$ W on one rank. Growing's unit scale permits sharing
one block and its transpose.

The checked-in two-rank DG statistics fixture differs from both executables
at the initial bottom heat flux, 0.00216348356 W observed against
0.00216348699 W in the fixture ($10^{-10}$ W absolute tolerance).
The initial top heat flux differs by $+6.20\cdot10^{-7}$ W
($2.23\cdot10^{-8}$ W relative allowance). These values match exactly
between the baseline and candidate. Reproduce by running the stock
`tests/pressure_compatibility_dg_direct.prm` with two ranks and inspecting
columns 14 and 15 of `statistics` at step 0.

The independently replayed nine-strip 8×4 evolving seed passed its existing
accepted-state comparisons at 0, 5, 10 and 15 ms. Direct and distributed
Krylov each used 3, 3 and 5 corrections on both revisions. Across both
backends the largest native stress, pressure and rate differences were
$1.76\cdot10^{-9}$ Pa, $1.10\cdot10^{-10}$ Pa and $3.20\cdot10^{-16}$
m/s. The candidate unit suite passed 3,459 assertions in 83 cases.

## Assembly and solver cost

These are medians in milliseconds for the same resolved 25 ms ridge input
and tolerances. Each pair ran consecutively on the same Intel Core Ultra 7
165H, with one thread per rank. Five measured pairs followed a discarded
warmup pair and their launch order alternated. Each cell entry in the table
is baseline → candidate. Setup includes constructing the midpoint system
and its cell blocks. The three assembly columns time the actual stage
evaluations at identical probe states. The timestep column comes from the
ordinary coupled solver timer, outside the observer.

| Growing solver | Ranks | Setup (ms) | Linearization (ms) | Residual (ms) | Recovery (ms) | Coupled timestep (ms) | Solves per timestep |
|---|---:|---:|---:|---:|---:|---:|---:|
| Direct | 1 | 15.281 → 14.767 | 18.373 → 17.812 | 1.599 → 1.501 | 2.891 → 2.631 | 207 → 201 | 2 → 2 |
| Direct | 2 | 8.082 → 7.837 | 9.819 → 9.312 | 0.838 → 0.758 | 1.594 → 1.391 | 133 → 131 | 2 → 2 |
| Distributed Krylov | 1 | 15.030 → 15.658 | 18.911 → 17.894 | 1.578 → 1.464 | 3.008 → 2.641 | 173 → 167 | 3 → 3 |
| Distributed Krylov | 2 | 7.930 → 7.881 | 9.363 → 9.056 | 0.869 → 0.792 | 1.694 → 1.437 | 130 → 127 | 3 → 3 |

The observed timestep ranges overlap or touch in all cases. On one/two ranks
the direct ranges were [204,209] → [201,208] and [132,134] → [131,132] ms;
Krylov gave [170,176] → [166,173] and [128,131] → [125,129] ms.
The time per physical interval moved by a few milliseconds in this case.
The 64-cell cache occupies 42,496 bytes for entries and indices across all
ranks. The two-rank case splits it across 32 owned cells per rank.

Counting calls on the ordinary accepted step gave two linearizations, one
residual and one recovery for direct, and three linearizations, two residuals
and one recovery for Krylov. Each step takes one continuity projection, then
one direct or two Krylov Newton solves. Direct factors twice. The Krylov
iteration counts for projection and both corrections are (129, 109, 117)
and (135, 116, 124) on one and two ranks, respectively, on both revisions.
All 40 measured steps completed without a rejected attempt. The nine
additional benchmark stage evaluations used to sample assembly cost make
no linear solves.

## Reproduction

Use the environment in the bulk patch README (one thread per rank). Set
`ASPECT_SOURCE_DIR` to the source root. Use a Release executable and plugin
built against the same revision on each side. The midpoint cell layout changed.
From the source root, these commands reproduce the two growing backends, both
MPI layouts, the ordinary direct control, and the timing comparison. Use a
fresh output directory on each invocation.

```sh
work="$PWD/build-pressure-velocity"
bulk=benchmarks/fixed_fault/bulk_stokes_patch
adaptive=benchmarks/growing_fault/check_stage_constraints.py
base="$PWD/build-picard-section/candidate/prefix/bin/aspect-release"
final="$work/candidate/prefix/bin/aspect-release"
mpi="$PWD/build-midpoint-source-review/mpi-failure-local"
cmake --build build-maxwell-curve/release --target aspect.exe.release -j2

for side in baseline candidate; do
  exe="$base"
  if [ "$side" = candidate ]; then exe="$final"; fi
  probe="$work/plugin-$side/libbulk_stokes_patch.release.so"
  hanging="$work/hanging-plugin-$side/libgrowing_fault_checks.release.so"
  python3 -B "$bulk/run.py" "$exe" "$probe" "$work/replay-$side-default" --mpiexec "$mpi"
  for backend in direct 'distributed Krylov'; do
    python3 -B "$bulk/run.py" "$exe" "$probe" "$work/replay-$side-${backend%% *}" \
      --mpiexec "$mpi" --backend "$backend" --ridge-speed 1e-22 --growing-nonlinear-tolerance 1e-15
  done
  python3 -B "$adaptive" "$exe" "$hanging" "$work/replay-$side-adaptive" --mpiexec "$mpi" --group pressure
done

python3 -B "$bulk/cost.py" "$base" "$work/plugin-baseline/libbulk_stokes_patch.release.so" \
  "$final" "$work/plugin-candidate/libbulk_stokes_patch.release.so" "$work/replay-cost" \
  --mpiexec "$mpi" --pairs 5
```

To reproduce the original too-small ridge prescription on distributed Krylov,
run the bulk runner with `--backend 'distributed Krylov' --ranks 1` and then
`--ranks 2` in separate fresh directories with its defaults. The first
failing diagnostic is in `ridge-growing-1/log` or `ridge-growing-2/log`.
The parameter file beside each log can also be run directly.

On this checkout the matching baseline SDK include tree came from
`git archive b2095df include/aspect`. Both benchmark plugins were built
from the candidate benchmarks against the same configured Release
dependencies, with the matching include tree first. The baseline plugin
build used `-DCMAKE_PROJECT_INCLUDE="$work/sdk-baseline/include-before.cmake"`,
which calls `include_directories(BEFORE "${CMAKE_CURRENT_LIST_DIR}/include")`.
The candidate uses the ordinary Release SDK. For example, the candidate
plugin builds are

```sh
for source in "$bulk" benchmarks/growing_fault; do
  dest="$work/plugin-candidate"
  if [ "$source" = benchmarks/growing_fault ]; then dest="$work/hanging-plugin-candidate"; fi
  cmake -S "$source" -B "$dest" -DAspect_DIR="$PWD/build-maxwell-curve/release" -DCMAKE_BUILD_TYPE=Release
  cmake --build "$dest" -j1
done
```

The archived executable and plugin checksums are in
`build-pressure-velocity/manifest/{solvers,probes}.sha256`. Exact stdout for
the measured pairs is in `build-pressure-velocity/cost.log`. The curved-trace pilot plugin built against the renamed public header and
loaded successfully in the candidate executable during parameter validation.
