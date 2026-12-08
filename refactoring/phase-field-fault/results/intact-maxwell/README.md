# Intact Maxwell momentum and fault solver ownership

The reference revision is `b5c1538f4a552743ad6514d0e43e7117b00a8e27`.
The Release executable has SHA-256 `859352682a0729a15c5aca8f1849e34cd48f19f04fd4deac771c9d119383975c`.
The numerical executable has SHA-256 `c14d6878ae435f171da158d581b6301ece8033afeab1458c038b176090ef37e7`. The final executable has SHA-256 `31cef5bc3c32942b0c84c51446abd6f2a313f3b9262aeca055ffd671e61bebd9`.
The preceding pressure–velocity qualification includes the common load, gauge
and stage definitions. [Pressure–velocity comparison](../pressure-velocity/README.md)

## Physical equations

At $t_n+h$, $h=\Delta t/2$, define $B=(1+hG/\eta)^{-1}$ and
$\kappa=hGB$ (Pa s). For dimensionless velocity test shape $w$ and physical
velocity $u$ (m/s), the planar Maxwell momentum row is
$\int_K 2\kappa[D(w):D(u)-(\nabla\cdot w)(\nabla\cdot u)/3]dA$
in Pa m per metre out of plane. The factor one third comes from the
three-dimensional deviator with zero out-of-plane strain. The signed
transported-parent load on the residual side is
$\int_K B T_n^*:D(w)\,dA$. Equivalently it has negative sign on the RHS.
Mature Stokes uses stage viscosity $\kappa$, its velocity shape gradients and
its plane-strain correction.

Growing stores $z=hu$ (m) and $s=p/G$ (dimensionless). Its momentum residual
is the physical row divided by $G$. The intact action is therefore
$\int_K 2B[D(w):D(z)-(\nabla\cdot w)(\nabla\cdot z)/3]dA$ in metres.
The derivative replaces $z$ by $\delta z$. The parent contributes
$(B/G)T_n^*:D(w)$ under the integral. Let $P=\mathrm{sym}(t\otimes n)$ and
$c_n=2 E^c_n:P$. If $c$ is the midpoint engineering cohesive shear, the
remaining momentum stress is $-2G(c-Bc_n)P$. Its variation at fixed parent
and plane is $-2G\,\delta c\,P$. Evaluating these quantities directly
avoids recovering small slip by subtracting full loaded stresses. The
cohesive and strip equations retain the native integration measure and the
full stress determines endpoint recovery and the energy ledger. The
continuity predictor uses the full symmetric-gradient metric, which adds
the positive one-third divergence product back to the physical deviatoric
operator.

## Numerical change and independent checks

Commit `c0ada2e67e307a2ea9c1e3692026f0402ef25637` shares
`Assemblers::viscous_strain_rate_work`, the symmetric-gradient integrand in
ASPECT's ordinary `StokesIncompressibleTerms::execute`. The latter supplies
mapped in-plane gradients and viscosity with its original multiplication
order. `StokesCompressibleStrainRateViscosityTerm::execute` supplies the
mature plane-strain divergence correction. Growing supplies two mapped
three-dimensional deviators which already include their out-of-plane
components. Their contraction includes precisely the same subtraction. The
operator works for prescribed or free rates and for intact or damaged rock.
The slip law stays with the material. No global matrix or persistent velocity
block was added. The existing pressure block still occupies 664 bytes of
entry and index payload per unconstrained Q2/Q1 cell. Two temporary arrays
hold the plane projections and accumulated slip load on one cell at a time
(496 bytes of entries for 31 local Q2/Q1/phase shapes).

The constitutive law returns the signed slip strain and its derivative. A
unit check balances $2^{54}$ Pa of midpoint shear by prescribed resistance,
leaving a 0.125 Pa driving force. At $G=1$ Pa and mobile fraction 0.75 the
local slip strain is exactly 0.09375, even though subtracting the rounded
total shear from its predictor gives zero. The analytic and centered
derivatives of the slip strain with respect to resistance both give
−0.75 Pa⁻¹. The total stress is still used to extrapolate accepted native
tensors and to calculate stored energy.

At the common midpoint, the first failing free row in the independent
element integral with the one-third term deliberately omitted is x-momentum
row **16**, at (0.0625, 0.0625) m. The reference direction gives
−0.0003540305010893245 Pa m. Omitting the term gives −0.00122549019607843
Pa m, a signed error of **−0.000871459695 Pa m** against approximately
$2.00\cdot10^{-11}$ Pa m allowed.

A second direction, $\delta u=(y^2/2,0)$ in the coordinates of the unit
box, redistributes slip across each prescribed-speed strip. Keeping the
accepted history, plane and total strip speed fixed gives a strip
resistance derivative of $10/17$ Pa and a nonzero local engineering
slip-rate derivative. In the ridge cell [1/4,3/8] × [3/8,1/2] m the
largest local magnitude is 0.0132910779 s⁻¹. At its x-momentum bubble
(0.3125,0.4375) m the analytic action is −0.00868564886391881 Pa m.
Centered perturbations of $10^{-3}$ and $10^{-4}$ give −0.00868564886391792
and −0.00868564886390166 Pa m. The comparison includes the pressure and
phase rows and the condensed section derivatives. The benchmark README
defines both directions and its independent integral.
[Bulk patch equations](../../../../benchmarks/fixed_fault/bulk_stokes_patch/README.md)

![Native slip-rate direction at each sampled height in the cut cell](mixed-shear.png)

**Figure.** Two-rank distributed Krylov ridge at the common finite-slip
trial. For a unit perturbation in the manufactured direction, symbols give
the native rate derivative on either side of the strip boundary at $x=1/3$
m. The line uses the independent profile $F(y)(y-1/2)$ for the given mobility
fraction $F$. The integrated speed on each whole strip is prescribed even
though the local derivative is nonzero.

The one- and two-rank uniform and cut-ridge comparisons retain the existing
row and power budgets ($2\cdot10^{-11}$ absolute plus $2\cdot10^{-11}$
relative) and accepted pressure/stress budgets ($2\cdot10^{-10}$ Pa absolute
plus $2\cdot10^{-11}$ relative). At the identified free x-momentum row
(0.1875, 0.4375) m, mature minus growing remains **+0.0056762578721 Pa m**.
At 0.04 m/s the two powers remain 0.0282352941174 and 0.0282352941176 W/m.
All exported native stresses and rates at this trial matched the baseline
exactly. Across both backends and partitions the largest accepted DG stress
difference was $4.11\cdot10^{-14}$ Pa, pressure $1.56\cdot10^{-13}$ Pa.
The largest finite-slip momentum difference was $1.13\cdot10^{-16}$ Pa m,
and the largest mixed tangent difference was $1.08\cdot10^{-15}$ Pa m.

The largest absolute errors against the independent native integrals are
listed for the common bulk patch across both profiles and both backends.
Momentum quantities have units Pa m and continuity quantities m²/s.
Pressure-row entries retain the physical continuity units at the datum.

| Route | MPI ranks | Free momentum | Wall reaction | Free continuity | Datum reaction | Momentum derivative | Continuity derivative | Accepted stress (Pa) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Growing | 1 | 4.03e−16 | 3.47e−16 | 1.73e−17 | 1.36e−19 | 4.56e−16 | 4.01e−18 | 2.61e−13 |
| Growing | 2 | 2.44e−16 | 1.67e−16 | 1.73e−17 | 1.36e−19 | 4.56e−16 | 3.47e−18 | 2.97e−13 |
| Mature | 1 | 1.34e−15 | 8.43e−16 | 5.66e−18 | 3.54e−19 | 3.71e−16 | 2.60e−18 | 5.02e−12 |
| Mature | 2 | 1.26e−15 | 6.52e−16 | 5.66e−18 | 3.54e−19 | 3.71e−16 | 2.60e−18 | 5.05e−12 |

The original direct ridge startup at $10^{-30}$ m/s passed on one and two
ranks. With distributed Krylov, this input requires reconstructing a
prescribed rate below the precision of the native signed-shear inventory.
On the baseline the first failing strip was 0 on both layouts, with reconstructed
rates $+4.50341\cdot10^{-30}$ and $+3.26021\cdot10^{-30}$ m/s on one and
two ranks. After the numerical change the first failures were strip 2 on
one rank ($-1.37507\cdot10^{-30}$ m/s) and strip 0 on two
($+4.17850\cdot10^{-30}$ m/s). The prescribed value was $+10^{-30}$ m/s
in each case. The matched comparison uses the established $10^{-22}$ m/s
startup and $10^{-15}$ growing nonlinear tolerance with the same physical
trial and comparison budgets.

Holding the startup rate at $10^{-22}$ m/s but restoring the original
$10^{-10}$ nonlinear tolerance permits publication on both revisions.
The first one-rank endpoint pressure at (0.125, 0) m is 0.4999999997540999
Pa on the baseline and 0.4999999997372794 Pa on the numerical build,
against 0.5 Pa and $2.10\cdot10^{-10}$ Pa allowed. At two ranks the first
failing endpoint coefficient is at (1, 1) m. The respective defects are
$-2.73496\cdot10^{-10}$ and $-2.76904\cdot10^{-10}$ Pa, against
$2.15647\cdot10^{-10}$ Pa allowed. Reproduce with `--ridge-speed 1e-22`
and the runner's default nonlinear tolerance. The matched runs above retain
the same endpoint accuracy budget.

## Additional controls

* The 77-cell patch has 48 hanging Q2 velocity coefficients, eight hanging
  Q1 pressure coefficients and a nonzero 0.003 m/s wall lift. On direct and
  distributed Krylov, one and two ranks, the largest free momentum and wall
  reaction residual errors were $6.34\cdot10^{-16}$ and $6.39\cdot10^{-16}$
  Pa m. The free continuity and datum errors were $7.19\cdot10^{-19}$ and
  $1.74\cdot10^{-20}$ m²/s. The maximum corresponding direction errors were
  $1.17\cdot10^{-16}$, $6.97\cdot10^{-17}$ Pa m, $8.64\cdot10^{-20}$
  and $2.12\cdot10^{-22}$ m²/s. The separate constrained-master reaction
  finite-difference and dependent-datum rejection checks passed.
* The mature Newton and Picard patches on one and two ranks compared 213 rows
  and 756 DG coefficients per run. All 24 raw physical CSV files matched the
  baseline byte for byte. The largest accepted DG coefficient error against
  the independent endpoint was $7.58\cdot10^{-12}$ Pa.
* The evolving seed reached 5, 10 and 15 ms with 3, 3 and 5 accepted
  corrections on both backends and layouts. Solver calls including
  projections were 20 for direct and 19 for Krylov across all three steps,
  with zero retries. The largest baseline differences across the four
  cases were $1.13\cdot10^{-15}$ m/s in velocity, $1.96\cdot10^{-10}$ Pa
  in pressure, $3.36\cdot10^{-9}$ Pa in native stress,
  $4.79\cdot10^{-16}$ in phase and $6.11\cdot10^{-16}$ m/s in strip rate.
* Ordinary Q2/Q1, stabilized Q1/Q1, and DG/direct Stokes (one and two ranks
  for DG) matched the baseline in normalized statistics and screen output.
  The known initial DG heat-flux differences relative to the checked-in
  fixture are documented in the preceding qualification. The numerical unit
  suite passed 3,464 assertions in 84 cases.
* Fresh generation 02 from the baseline resumed in the mature fixed-interior
  case and the two-rank growing Krylov seed. Mature accepted labels matched
  the uninterrupted run exactly. The seed fields, sections, points and ledger
  passed the existing checkpoint comparison through 15 ms.

## Matched cost

The resolved 25 ms ridge case used the same 64 cells, 12.5 ms physical trial,
compiler and one-thread-per-rank layout in both builds. Each entry below is
the median [minimum, maximum] in ms for five alternating baseline/candidate
pairs, after discarding a warmup pair. Each probe timed one system
construction, two linearizations, five residuals and two endpoint recoveries.
Additional mixed-state checks ran outside these measurements. The ASPECT
coupled timestep timer closes before the observer runs.

| Solver | Ranks | Operation (ms) | Baseline | Shared intact work |
|---|---:|---|---:|---:|
| direct | 1 | setup | 15.464 [14.882,16.662] | 15.678 [15.133,16.642] |
| direct | 1 | linearization | 18.376 [17.588,20.047] | 17.920 [17.152,18.925] |
| direct | 1 | residual | 1.465 [1.456,2.044] | 1.686 [1.580,1.730] |
| direct | 1 | recovery | 2.637 [2.428,3.172] | 2.888 [2.649,3.084] |
| direct | 1 | timestep | 209.000 [202.000,221.000] | 207.000 [201.000,210.000] |
| direct | 2 | setup | 8.297 [8.122,9.992] | 10.810 [8.161,12.258] |
| direct | 2 | linearization | 9.654 [9.437,14.015] | 12.249 [9.567,14.211] |
| direct | 2 | residual | 0.924 [0.768,1.075] | 1.115 [0.874,1.316] |
| direct | 2 | recovery | 1.475 [1.423,1.962] | 1.922 [1.532,2.403] |
| direct | 2 | timestep | 141.000 [136.000,257.000] | 163.000 [135.000,190.000] |
| distributed Krylov | 1 | setup | 16.378 [15.571,18.701] | 16.643 [15.708,17.270] |
| distributed Krylov | 1 | linearization | 20.129 [18.367,23.071] | 18.498 [18.061,19.057] |
| distributed Krylov | 1 | residual | 1.535 [1.522,2.145] | 1.679 [1.641,2.021] |
| distributed Krylov | 1 | recovery | 3.038 [2.581,3.600] | 2.913 [2.710,3.144] |
| distributed Krylov | 1 | timestep | 174.000 [171.000,189.000] | 180.000 [177.000,189.000] |
| distributed Krylov | 2 | setup | 7.990 [7.775,8.137] | 8.450 [8.010,9.204] |
| distributed Krylov | 2 | linearization | 9.779 [9.178,10.500] | 9.481 [8.953,10.765] |
| distributed Krylov | 2 | residual | 0.854 [0.797,0.902] | 0.927 [0.904,0.987] |
| distributed Krylov | 2 | recovery | 1.471 [1.410,2.061] | 1.611 [1.560,2.095] |
| distributed Krylov | 2 | timestep | 135.000 [131.000,141.000] | 136.000 [130.000,142.000] |

Direct retained one projection and one Newton solve in every timed step.
Krylov retained one projection and two Newton solves. FGMRES iterations were
(129, 109, 117) → (129, 109, 116) on one rank and (135, 116, 124) on two
ranks. Neither solver needed backtracking or timestep rejection. The median
residual assembly cost rose 8.5–20.7% across the four configurations.
The two-rank direct median timestep went from 141 to 163 ms with substantial
spread in setup and total step time. The paired step differences for this case
were −67, −1, −5, +27 and +24 ms (median −1 ms). All four timestep ranges overlap.
The implementation retains independent parent and slip contractions and zero
persistent velocity-block storage. These timings qualify this small mesh.

## Solver names and boundaries

Commit `87f8661ffb11a93684dc6e4bfeae038678b6b486` was tested against
the numerical commit. The bulk suite produced 212 byte-identical physical
files, including the two intentional startup refusals' available outputs.
Another 196 files matched byte for byte across the adaptive, mature,
evolving-seed and restart cases. These comparisons exclude timing measurements.
All 84 unit cases passed on both executables.

All six affected active plugin targets built against the final SDK.
The bulk, adaptive and mature patches ran their ordinary comparisons.
The coupled Newton, formed reduction and transport probes also loaded with
eager symbol binding. The older pre-turn recorder uses the historical
linearized-obstacle algorithm. Its original source built and loaded against
the SDK used in that archived comparison. The stage-count replay identified
the assembly symbol in each current executable and observed the same ordered
70 evaluations on the three-step seed (52 residuals, 15 linearizations and
three recoveries). Both baseline-written checkpoints also resumed with the
renamed binary. The moved mature section, projection and stage-preparation
methods retained identical bodies modulo whitespace and role names, and all
914 string literals in the affected production files were preserved.

The Simulator enters `GrowingFault::advance_step` after the field stages.
The growing step obtains a correction for its phase bounds and verifies the
last plane map. `FaultNewton::iterate` continues to own common iteration
control. `FaultStageSystem` owns the complete trial residual, tangent and
candidate recovery. Direct and distributed Krylov solve the supplied rows.
The constitutive integrator is named `MaxwellStageCoefficients`;
`StepInterval::midpoint()` gives the physical sampling time.

| Start here for | Public or implementation file |
|---|---|
| Growing step and phase bounds | `include/aspect/simulator/solver/growing_fault_step.h`, `source/simulator/solver/growing_fault_step.cc` |
| Trial equations and state | `include/aspect/simulator/solver/phase_field_fault_assembly.h`, `source/simulator/solver/phase_field_fault_assembly.cc` |
| Prescribed-row direct and distributed backends | `source/simulator/solver/fault_stage_direct.cc`, `include/aspect/simulator/solver/fault_stage_krylov.h`, `source/simulator/solver/fault_stage_krylov.cc` |
| Mature wall and pressure lifts | `Simulator::prepare_mature_stokes_stage` beside `compute_stage_stokes_constraints` in `source/simulator/core.cc` |
| Mature Q1 residual, tangent, and tridiagonal solve | `include/aspect/simulator/solver/fault_section_balance.h`, `source/simulator/solver/fault_section_balance.cc` |
| Bulk sampling and physical stress projection | `source/simulator/solver/fault_stokes_coupling.cc` |

The section interface is `FaultStokesCoupling::SectionLinearization`.
Keeping the linearization with the coupling preserves access to the same
stage data. The Simulator owns the geometric and explicit-time constraints,
and the material still owns its accepted state. Prescribing the strip speed
or substituting a dashpot changes the resistance interface in the input;
both use the same cell operation. The solver rename retains inputs,
plugin registrations, serialization keys and physical time labels.

## Replay

Use native Release builds, one thread per rank, and a fresh output directory
for each invocation. From the repository root on this machine:

```sh
export PATH=/opt/openmpi/5.0.6/bin:$PATH
export LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export ASPECT_SOURCE_DIR="$PWD" OMPI_MCA_accelerator=null
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 DEAL_II_NUM_THREADS=1
work="$PWD/build-intact-maxwell"
mpi="$PWD/build-midpoint-source-review/mpi-failure-local"
baseline="$PWD/build-pressure-velocity/candidate/prefix/bin/aspect-release"
numerical="$work/numerical/prefix/bin/aspect-release"
named="$work/named/prefix/bin/aspect-release"
bulk=benchmarks/fixed_fault/bulk_stokes_patch
seed=benchmarks/growing_fault/check_linear_backends.py
cmake --build build-maxwell-curve/release --target aspect.exe.release -j3
```

The enhanced bulk observer builds with both the baseline and the numerical
revision's headers from `c0ada2e67` benchmark sources. Build the renamed
probe from its own sources. In a clean checkout the ordinary plugin build is
`cmake -S "$bulk" -B "$work/bulk-plugin-named" -DAspect_DIR="$PWD/build-maxwell-curve/release" -DCMAKE_BUILD_TYPE=Release`
followed by `cmake --build "$work/bulk-plugin-named" -j1`. The same commands
apply to the adaptive (`benchmarks/growing_fault`) and mature
(`benchmarks/fixed_fault/midpoint_patch`) plugins with distinct build
directories. The saved baseline probe was built with baseline headers first
on the compiler include path. The following commands select the pinned
executables and their matching plugins. Change each destination before a
second run.

```sh
for side in baseline numerical named; do
  case "$side" in
    baseline) exe="$baseline"; adapter="$PWD/build-pressure-velocity/hanging-plugin-candidate";;
    numerical) exe="$numerical"; adapter="$work/adaptive-numerical";;
    named) exe="$named"; adapter="$work/adaptive-named";;
  esac
  probe="$work/bulk-plugin-$side/libbulk_stokes_patch.release.so"
  out="$work/replay-$side"
  python3 -B "$bulk/run.py" "$exe" "$probe" "$out-default" --mpiexec "$mpi"
  for backend in direct 'distributed Krylov'; do
    python3 -B "$bulk/run.py" "$exe" "$probe" "$out-${backend%% *}" --mpiexec "$mpi" \
      --backend "$backend" --ridge-speed 1e-22 --growing-nonlinear-tolerance 1e-15
    for np in 1 2; do
      python3 -B "$seed" run "$exe" "$out-seed-${backend%% *}-$np" --solver "$backend" \
        --steps 3 --ranks "$np" --mpiexec "$mpi"
    done
  done
  for group in pressure hanging; do
    python3 -B benchmarks/growing_fault/check_stage_constraints.py "$exe" \
      "$adapter/libgrowing_fault_checks.release.so" "$out-$group" --group "$group" --mpiexec "$mpi"
  done
  python3 -B benchmarks/fixed_fault/midpoint_patch/check.py "$exe" \
    "$work/mature-$side/libmature_midpoint_patch.release.so" "$out-mature" --mpiexec "$mpi" \
    --ranks 1 2 --methods Newton Picard
done

python3 -B "$seed" compare "$work/replay-baseline-seed-distributed-2/output" \
  "$work/replay-named-seed-distributed-2/output"
python3 -B "$bulk/cost.py" "$baseline" "$work/bulk-plugin-baseline/libbulk_stokes_patch.release.so" \
  "$numerical" "$work/bulk-plugin-numerical/libbulk_stokes_patch.release.so" "$work/replay-cost" \
  --mpiexec "$mpi" --pairs 5
python3 -B refactoring/phase-field-fault/results/intact-maxwell/plot_mixed_shear.py \
  "$work/replay-named-distributed/ridge-growing-2" "$work/replay-mixed-shear.png"
```

To reproduce the below-resolution startup, run the bulk command separately
for each `--ranks 1` and `--ranks 2` with `--backend 'distributed Krylov'`
and its default ridge speed and nonlinear tolerance. Each run retains the
first failing native strip in its `ridge-growing-*/log`. The default direct
case and the matched Krylov case above also exercise the same 0.04 m/s trial.


The exact per-run inputs, logs and checkpoint generations are in
`build-intact-maxwell`. The additional ordinary controls used
`tests/simple_incompressible.prm`, `tests/q1_q1.prm` (with the Donea–Huerta
plugin) and `tests/pressure_compatibility_dg_direct.prm`. The final unit
invocation was `aspect-release --test` in a fresh working directory. To
verify preserved outputs without regenerating them on this machine:

```sh
python3 -B "$work/exact-bulk.py" numeric named
python3 -B "$work/compare.py" numerical named exact
cmp "$work/trace-role-numerical/stages" "$work/trace-role-named/stages"
sha256sum --check "$work/manifest/baseline.sha256" "$work/manifest/numerical.sha256" "$work/manifest/named.sha256"
```
