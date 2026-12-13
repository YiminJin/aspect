# Reproduce Stage 1

## Provenance and scope

The checkout was `YiminJin/aspect`, `experiment/nodal-cohesive-friction`. The reviewed production revision was `b350de655b061268c2ae6c86b40c02b6161eb81a`. Actual start `63b1d58d3c2855125ebdc2078f74800e2b4ad481` added only 16 lines of mathematical traceability guidance to the root instructions. There were no tracked edits. All 107 pre-existing untracked entries, including the assignment, research plan and optional rational solver, were excluded. The exact calculation and figure are in `a0a56603c0a5743694b40406896e02b0b62564ac`. This revision adds the probe and measurements. Neither commit changes ASPECT or the phase and history handoff.

The [phase and history build](../phase-handoff-and-history/REPRODUCE.md) supplied the final Release objects, executable and two separate control plugins. The retained build reports its original configure hash `b67c17095` in the banner. The rebuilt executable in that tree and the final copy compare bytewise equal. The private link adds only the test and the existing linear dashpot translation units, both with the ASPECT compiler. It loads neither control plugin. The original application controls use the matched plugin builds, with GCC 16.2.1 recorded in both ELF comment sections. ASPECT 3.1.0 used GCC 12.4.0, deal.II 9.6-local and Open MPI 5.0.6. Python 3.14.7, NumPy 2.5.3 and Matplotlib 3.11.2 were used here.

| Measured file | SHA-256 |
|---|---|
| Final ASPECT Release | `4ee001a8d58b7de829f53a5a3e606e6c19734e45d73d9a9e58d564441b5a39c9` |
| Nodal pilot plugin | `59e103dee55847ddea535f578f61543b07a9b30bb68e51732d636e43422cbf6f` |
| Picard section plugin | `79cb2dfe9b880900f8813375c8ce33e6347e7d74d82d4bd85b6c0513f589269b` |
| Private probe executable | `6789db4c8683575286eae1b790f33cb89287aa07d60f74d82c985c2b0872935d` |
| Optional supplied calculation | `8079dcaa061045f48e500b1ae1c59e130f798546e36279a7d6821369859cfb34` |

## Replay from the source root

Use Bash, a fresh output directory and one thread per MPI rank. The recorded destination was `build-transverse`. Use another unused name on replay. No cluster runs, reference regeneration or application study are needed.

~~~bash
set -eu
export PATH=/opt/openmpi/5.0.6/bin:/opt/gcc/12.4.0/bin:$PATH
export LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib OMPI_MCA_accelerator=null OMPI_MCA_btl=^smcuda
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 MKL_NUM_THREADS=1
export ASPECT_SOURCE_DIR=$PWD MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mpl-fault-newton PYTHONDONTWRITEBYTECODE=1
unset ASPECT_GENERATE_REFERENCE_OUTPUT
d=$PWD/refactoring/phase-field-fault
g=$d/results/transverse-mechanics
re=$d/results/newton-iteration
p=benchmarks/growing_fault/nodal_friction
pic=benchmarks/fixed_fault/picard_section
b=$PWD/build-handoff/build
sdk=$PWD/build-handoff/final
w=$PWD/build-transverse-replay
mkdir "$w"
git rev-parse HEAD
git status --porcelain -uall
git diff --stat b350de655 63b1d58d3
python3 "$g/section.py" "$w/sections.csv" > "$w/exact.log"
cmp "$w/sections.csv" "$g/sections.csv"
python3 "$g/figure.py" "$w/sections.csv" "$w/rates.png"
python3 -B "$g/check.py" "$g/raw" > "$w/saved.log"
~~~

The first script uses only the standard library. It eliminates the seven primitive equations using rational arithmetic and verifies the original rows, the null direction where applicable, independent external and internal work, both losses, friction, the section identity and history variance. In `sections.csv`, `rank` and `augmented` refer to these seven columns before any choice of representative. `internal_force` is the applied plane traction, `reaction1,2` the constraint stresses. `bulk` and `cohesive` are changes, `Ec_*` and `excess_*` are inventories. Energies and work are J/m². Blank entries are undefined, including the nonexistent recoverable state at zero stiffness.

The optional accompanying calculation was also run locally. Skip this comparison if the untracked file is absent. The checked-in reference is self-contained.

~~~bash
python3 "$d/section_reference.py" > "$w/supplied.log"
PYTHONPATH="$d:$g" python3 -B - <<'PY'
import section, section_reference
count = 0
for name, row in list(section.cases())[:24]:
    for key, value in section_reference.calculate(row["model"], row["load"], row["epsilon"]).items():
        assert row[key] == value, (name, key, row[key], value)
        count += 1
print("exact comparisons", count)
PY
~~~

## Build and measure the actual operators

Use the configured Release tree above with its unity compilation database and Unix Makefiles link command. If rebuilding on a clean checkout, replace `b` and `sdk` with fresh paths as in this block. This optional block mirrors the two compiler selections in the original build. A fresh configuration will have a different revision string and binary hashes.

~~~bash
b=$w/build
sdk=$w/final
mkdir "$sdk"
cmake -S . -B "$b" -DCMAKE_BUILD_TYPE=Release -DDEAL_II_DIR=/opt/dealii/9.6-local \
  -DCMAKE_CXX_STANDARD_LIBRARIES=/opt/openmpi/5.0.6/lib/libmpi.so \
  -DCMAKE_CXX_COMPILER=/opt/gcc/12.4.0/bin/g++ -DCMAKE_C_COMPILER=/opt/gcc/12.4.0/bin/gcc \
  -DASPECT_UNITY_BUILD=ON -DASPECT_PRECOMPILE_HEADERS=ON -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build "$b" -j3
cp "$b/aspect-release" "$sdk/"
(
  export OMPI_CXX=/usr/bin/g++
  cmake -S "$p" -B "$sdk/pilot" -DAspect_DIR="$b"
  cmake --build "$sdk/pilot" -j1
  cmake -S "$pic" -B "$sdk/picard" -DAspect_DIR="$b"
  cmake --build "$sdk/picard" -j1
)
~~~

`build.py` reuses the compile command of the unity unit containing `unit_tests/fixed_fault.cc` and the existing link objects. The two extra objects, executable and linker dependency output go to a new directory. No build target, source instrumentation or installed interface is required.

~~~bash
cmp "$b/aspect-release" "$sdk/aspect-release"
python3 -B "$g/build.py" "$b" "$w/first" > "$w/build.log" 2>&1
sha256sum "$w/first/probe" "$sdk/aspect-release" "$sdk/pilot/libnodal_pilot.release.so" \
  "$sdk/picard/libpicard_section.release.so"
python3 -Bu "$g/check.py" "$w/measured" --probe "$w/first/probe" > "$w/measured.log" 2>&1
cat "$w/measured.log"
~~~

For each of one and two ranks the checker writes `loads.txt` from the exact solutions, then executes `mpirun -np N /absolute/path/to/probe --test 'Transverse mechanics*'` in its own directory. The recorded CSVs were copied from the two measurement directories to `raw/r1` and `raw/r2`. Rechecking those files reproduced the entire maxima log byte for byte on this machine. Use the numerical comparisons across builds. Keep Python assertions enabled.

## Production call trace

The two shortest starting pairs for the physical point law and weak force rows are below. The last two files connect the pointwise response to the nodal balance.

~~~text
include/aspect/material_model/rheology/cohesive_maxwell.h
source/material_model/rheology/cohesive_maxwell.cc
include/aspect/simulator/solver/fault_stokes_coupling.h
source/simulator/solver/fault_section_balance.cc
include/aspect/reconstructed_fault/nodal_cohesive_transfer.h
source/simulator/solver/phase_field_fault_assembly.cc
~~~

1. In `Simulator::assemble_and_solve_composition` the material prepares stress history once per attempt. The incoming transport and any required rotation place the accepted parent at the midpoint. For transported mature phase the independent full-step composition is retained for acceptance and the midpoint is installed in the working solution. Repeated evaluations, linearizations and retries do not advance accepted history.
2. `Simulator::solve_coupled_fault_newton` dispatches the signed curve to `GrowingFault::advance_step` and `solve_cohesive_mechanics`. For $z=hu$, $p/G$ and bounded phase, `CohesiveFaultSystem::assemble` gathers native moments, solves the curve balance, assembles bulk response and finishes residuals. The fixed phase bounds coincide. The slip contribution in the momentum equation divided by $G$ is $-2\sum A B h q P:\varepsilon(v)$ at the same feet. Tangents include the implicit traction change. For signed RSF, `integrate_resistance` uses four panels of eight material stations per segment, weighted by current length, once on each replica. In recovery mode `assemble_bulk_response` reconstructs the native endpoint. `finish_endpoint_recovery` balances work and accumulates slip. `check_recovered_slip_moments` compares returned native moments to $MV$ before the material stages the outgoing history.
3. `solve_mature_fault_newton` uses the same `FaultNewton::iterate` corrections and search with constrained Stokes rows and normalized free section forces. Prescribed velocities retain their signed reactions. At the minimum speed a nonpositive force is a bound reaction. Separately `Simulator::solve_stokes_by_picard_iteration` calls `prepare_iteration` and `check_convergence` through signals. Picard's `solve_rates` removes prescribed corrections and uses 0.9 of the distance to a threatened speed floor. It checks the returned iterate again. `project_boundary_slip_load` projects the Q8 load into DGQ2 for Q3 Stokes integration on affine cells. `project_interior_response` handles the interior stress and strain rate. `recover_endpoint` uses the converged midpoint, compatible projection and rotation.
4. Both routes use the accepted velocity for the outgoing transport leg. `PhaseFieldFault::stage_transported_endpoint` prepares private fields. After the Simulator repeat decision, the `post_accept_timestep` callback installed by `PhaseFieldFault::initialize` publishes DG stress and endpoint phase for positive duration. `CohesiveCurveHistory::accept_endpoint` commits native tensors, slip and rates and advances material station ages. `FaultStokesCoupling::accept_step` and `PhaseFieldFault::accept_section_rates` commit mature labels, vertex rates, ages and pending Maxwell memory. Age sensitivities enter the nonlinear resistance at trial midpoint, independently of this endpoint publication.

## What the private probe measures

**Fixture.** A fixed horizontal 1 m Q1 segment joins $(0,1)$ to $(1,1)$ m. The signed route uses an interior trace in $[-1,2]\times[0,2]$ m and the mature route a spanning trace in $[0,1]\times[0,2]$ m. Only the same two 1 m layers under the element enter the test. The two Gauss points per layer have $s=(1\pm1/\sqrt3)/2$ m and area .5 m² each. Layer 0 is the lower layer. Each sample belongs to rank `layer % ranks`. Bulk moments or bands are summed once, the line mass remains replicated, and only rank zero writes the vertex data. The reader checks ownership, physical positions, projection, weights and row counts before comparing both layouts.

**Local.** `PrescribedCohesiveCurve::plane` supplies $P$. The prescribed inputs are $2t_nP$, $a_nP$, $h g_iP$, bounded phase, common material parameters and the actual registered dashpot set to 1 Pa s/m. The exact finite L solutions supply **only** parents, scales and gradients, including the two equilibrated loads. Neither $V$ nor $f$ is prescribed. The 12 compatible inputs, one perturbed, one reversed ($V=-2/13$ m/s), one affine and six difference inputs all use the same assembly. Free `CohesiveMaxwell::response` calls retain derivatives for this test. The actual transfer sums

$$
b=\sum A N q(f=0),\quad K=\sum A NN^T F/\kappa,\quad
(M+\beta K)V=b,\quad f=\beta V,\quad M=\frac{1\ {\rm m}}6
\begin{pmatrix}2&1\\1&2\end{pmatrix}.
$$

`inverse_rate_operator` and `vmult` perform the linear elimination in the same order as `solve_curve_balance`. The test re-evaluates `response` at the interpolated solved force and extracts $t=\tau:P$ and $a=2(A_c:P)$. It uses `MaxwellStageCoefficients::endpoint` and `cohesive_energy`. The fixture integrates the work and losses from those tensors and compares to the exact section. For affine fields it uses the analytic Q1 Gram matrix to integrate products of the independently solved endpoint fields along the line. This tests $\sum A Nq=MV$ and $2h\sum A(N^Tf)q=2h f^TMV$. Here “endpoint fields along the line” means the values at $s=0,1$ m at the relevant time.

**Mature.** `restore_completed_integrals` supplies $I=4$ m at each vertex with $m=1$. `sample` computes $\chi$ from phase and projects the foot. The profile scale cancels in this bounded ratio. No FE ray integration, exterior phase, pressure solution or normal filter is exercised. Set $D_i=B t_n+\kappa g_i$ by hand using stage coefficients, with 1 Pa dummy compression, no background shear and no lift. The dashpot ignores pressure and has no history. At positive trial speeds above the $10^{-20}$ m/s floor, `SectionBalance::add_point` calls the actual law, `mechanical_shear` and `add_balance`. `sum` reduces the signed force and bands. `rate_tangent` applied to each unit vector gives the columns of the stored **negative** derivative. Independently, at fixed bulk gradient,

$$
R=\sum A N\chi[t-\beta N^TV],\qquad
t=D_i-\kappa\chi_i N^TV,\qquad
-\partial_V R=(\beta+\kappa\langle\chi^2\rangle)M
=\begin{pmatrix}.75&.375\\.375&.75\end{pmatrix}\ {\rm Pa\,s}.
$$

The 11 inputs cover all three R zero-stiffness solutions, the deliberate finite R held speed, and seven affine and difference inputs. Recover the unconstrained root by a test-side two-by-two solve $V+(-\partial_V R)^{-1}R$. For held gradients, $D_i=.54$ Pa, so the root is $.54/2.25=.24$ m/s. At $V=2/11$ m/s the finite-R traction $GU_m/I=.13090909$ Pa contributes half its value times 1 m at each node. This explains the positive mature force. `projected_slip_stress` supplies the forward stress. The reverse work test checks both $-\sum A g\,t_{\rm slip}=\sum A\kappa g\chi N^TV$ using the measured force and tangent with the relaxed parent removed, and $\sum A tq=V^TR+\beta V^TMV$ including the nonzero trial residual. The resistance integral reduces to a line mass term here because the profile integrates to one under the test quadrature.

**Boundary of the evidence.** Calls to private drivers are traced above. The fixture invokes their underlying operations, with its own point loop, basis perturbations, integration and linear root extraction. It does not run the manufactured global Stokes problem, a production section iteration, active-set logic, projection to an FE stress field, transport, nonlinear friction or endpoint publication. Supplied equilibrated gradients are a constitutive replay. The existing coupled checks below exercise different inputs.

### Affine sensitivity, raw files and error budgets

For $\psi=2s/(1\ {\rm m})-1$, impose $g_i=(.15+.02\psi)$ s⁻¹ in L. Apply `derivative` at fixed parent, sum free rate variations, solve for $dV$, interpolate $\beta dV$, then call `derivative` and `stress_variation` on the returned response. Exact speed entries are (.176923077, .207692308) m/s, moments (.093589744, .098717949) m²/s and derivative with respect to gradient amplitude $(-10/13,+10/13)$ m. For mature rows keep $g_i=.15$ s⁻¹ and use $V=(.24+.02\psi)$ m/s. Expect $R=(.0075,-.0075)$ Pa m and directional derivative $-(-\partial_V R)(-1,1)^T$. Both linear systems are positive multiples of the line mass with 2-norm condition number 3. The exactly singular primitive systems were handled by rank, without floating-point inversion.

All comparisons use $|x-x_*|\le10^{-12}+10^{-11}|x_*|$ in the stated SI units. The checker reports the layout, case, first failed quantity, measured values, target and absolute errors. Maxima over both layouts for centered differences with fixed parent are below. The perturbation is in s⁻¹ for the first three columns and m/s for the last. The laws are affine here, so smaller steps mostly amplify subtraction error.

| Amplitude step | $dq$ (1) | $dt$ (Pa s) | $dV$ (m) | $dR$ (Pa s) |
|---|---:|---:|---:|---:|
| 1/64 | 6.11e−16 | 2.22e−15 | 8.88e−16 | 2.22e−16 |
| 1/256 | 2.89e−15 | 1.63e−14 | 1.33e−14 | 1.67e−15 |
| 1/1024 | 1.38e−14 | 1.95e−14 | 2.40e−14 | 7.11e−15 |

Additional maximum absolute errors were 3.33e−16 Pa for endpoint shear, 5.55e−17 for endpoint strain, 3.47e−18 J/m³ for endpoint cohesive energy density, 6.94e−18 J/m for the integrated cohesive energy change and 5.55e−17 J/m for the first law. The mature mechanical shear and forward stress power errors were 5.55e−17 Pa and 5.55e−17 W/m. The largest inter-rank difference occurred in `jump_64_L` endpoint shear.

| Deliberate change in test arithmetic only | First quantity outside the same budget | Absolute defect |
|---|---|---:|
| Replace the mature test weight $\chi$ by 1 m⁻¹ at the held root | Force at either vertex | .060 Pa m |
| Replace the local consistent mass by its diagonal row sums on the affine result | Slip moment at either vertex | .00512820513 m²/s |
| Retain only the top wall work in the unit L force case | External work | .00148 J/m² |

The raw `local-<rank>.csv` files contain each area's native midpoint and endpoint fields, endpoint energy densities and integrated-in-time loss densities (J/m³), plus gradient amplitude derivatives. `curve.csv` holds the two mass and mobility columns, free load, rates, forces, line moments, derivative and nodal work (J/m). `mature-<rank>.csv` records the bulk profile, rate, shear and signed slip contribution. `balance.csv` gives signed residual and both negative derivative columns. In the mature files `held_1_R` labels the supplied trial velocity only. The actual operation is always storage-free.

## Existing controls

Run with the same paths and environment, from the source root.

~~~bash
(
  cd "$w"
  "$sdk/aspect-release" --test > unit.log 2>&1
  mpirun -np 2 "$sdk/aspect-release" --test '*cohesive*,*mature*,*signed*' > two.log 2>&1
)
set -eu
exe=$sdk/aspect-release
pilot=$sdk/pilot/libnodal_pilot.release.so
mkdir "$w/checked-operator"
for ranks in 1 2; do
  python3 -B "$p/run.py" "$exe" "$pilot" "$w/A-$ranks" --mode operator --ranks "$ranks"
  python3 -B "$p/run.py" "$exe" "$pilot" "$w/signed-$ranks" --mode signed-rsf --speed 0 --cells 16 --solver 'distributed Krylov' --ranks "$ranks"
done
PYTHONPATH=$p:$re python3 -B - "$w" <<'PY'
from pathlib import Path
import sys
from check import operator
from verify import check_small_curve
root = Path(sys.argv[1])
operator(root,root/"checked-operator")
for n in (1,2):
    check_small_curve(root/f"signed-{n}/output")
PY
python3 -B "$pic/check.py" "$exe" "$sdk/picard/libpicard_section.release.so" "$w/picard" > "$w/picard.log" 2>&1
tail -3 "$w/picard.log"
~~~

The serial suite passed 3,422 assertions in 83 tests. Both ranks passed 332 assertions in 16 filtered tests each. The existing operator control produced 45 four-node groups. Maximum bulk versus nodal power difference on two ranks was 7.33e−15 W/m, below 5e−12 W/m. The stationary signed run with frozen phase gave 0.34251637795 J/m friction work on two ranks with zero recorded adjoint error. It checked the returned native moments, nonlinear line traction moments, signed work (1e−10 J/m absolute) and accumulated slip independently at the solved rates. These are existing frozen-phase and mature tests, separate from the manufactured experiment.

| Existing control | Corrections | True scaled linear residual or dense comparison | Final check and outcome |
|---|---:|---|---|
| Signed 16 × 8, one rank | 2, FGMRES 46 + 47 | maximum 1.28924e−13 | Mechanics 3.16072e−17, accepted |
| Signed 16 × 8, two ranks | 2, FGMRES 46 + 47 | maximum 1.07162e−13 | Mechanics 3.13684e−17, accepted |
| Picard full, two ranks | 6 | max increment error 9.88e−15 m/s | Free residual 1.23e−17, prescribed reaction −.06731899405 to +.00618973794 Pa m, accepted |
| Picard damped, two ranks | 5 | max increment error 9.55e−15 m/s | First fraction .757431876752, free residual 6.63e−18, same final reaction, accepted |
| Picard blocked, both layouts | 0 | First dense free correction (−.19405043, −.00763191) m/s | Zero admissible fraction, prescribed reaction −.466931272805 Pa m, expected refusal |

The signed tolerances were 8e−13 for the scaled true linear residual and 1e−9 for mechanics. Projected phase residual was zero and there were no backtracks. The Picard oracle uses a dense absolute budget of 3e−12 in the corresponding units and the section stop at 64 machine epsilons. One-rank full and damped controls took the same correction counts with maximum increment defects 1.30e−14 and 1.11e−14 m/s. The accepted Picard step reached 0.025 s on both layouts.

**Historical controls.** The [strip transfer study](../cohesive-slip/README.md) separated a ridge power difference due to Q1 versus strip means (+.00053151 W/m) from normalized $H$ versus normalized $F$ (−.00335057 W/m). The [frozen strip study](../frozen-cohesive/README.md) showed that erasing incoming strain changed the second midpoint excess by −.05905421 Pa. These motivated the affine and perturbed-history controls. The present nodal law obtains rates from the point equations and mass balance. Neither historical strip normalization is imposed on its local rates.

The [existing translation and pressure baselines](../phase-handoff-and-history/README.md) were left intact and were not rerun. The sharp 6 m/s signed translation still has recorded stage and recovered errors 680.831 and 752.692 Pa against 600 Pa, knot-force failures and two rank discrepancies. Translated mature Picard reached its speed floor. The unrelated `pressure_constraint` comparison had pressure differences 2.5e−6 and 2.0e−6 Pa. No change in these classifications follows from a stationary section.

## Final checks

~~~bash
/opt/astyle/2.04/bin/astyle --options=contrib/utilities/astyle.rc --suffix=none "$g/probe.cc"
python3 -B "$g/check.py" "$g/raw" > "$w/rechecked.log"
cmp "$w/measured.log" "$w/rechecked.log"
git diff --check 63b1d58d3
~~~

A second fresh replay on the same machine reproduced the probe hash, exact table, figure, ten measured CSV files and maxima log byte for byte. All existing controls above returned their expected outcomes again. No production tolerance, parameter, benchmark reference or checkpoint was edited.
