# Transport in the mature section and Stokes equations

This control takes one step of 0.0125 s from the same initial tensor with each global solver. The square is one metre wide and has two cells. A vertical fault spans it with uniform phase and χ = 1/m. Its prescribed, positive-in-compression friction pressure is 5 Pa. The velocity is (8,0) m/s. The left, right and bottom walls prescribe both components, and the top prescribes horizontal speed and vertical traction. At the top the traction has x-slope 0.8 exp(−t) sin(V₀t) Pa/m, from the difference between rotated yy and xx stress slopes. This anchors pressure and retains the rigid translation. An affine stress has constant divergence, which a linear pressure balances at this velocity. The initial stored deviatoric components are xx = 0.4 + 0.3x, yy = −0.2 + 0.3x and xy = 0.05 + 0.4x in Pa for x in metres. Incoming material has the same profile evaluated at x − 8t. The three named components select `mature fault stress`. Temperature and phase are static here.

## Independent rate and tensor

Initialization uses its 0.1 s Maxwell interval in the section balance. Physical duration is zero, so every native sample is checked against its original affine tensor and both vertices retain their initial age and zero slip. A scalar bisection with accepted age 10 s gives the initial rate 0.0547160470690764 m/s. The first physical step carries a material point 0.1 m. The initial shear averaged over the section's normal cross-section is 0.25 Pa, giving transported average shear 0.21 Pa before rotation. The difference of xx and yy is 0.6 Pa. For this orientation and rigid translation, twice the rotation angle in radians is the accepted slip rate multiplied by the physical duration and by χ. This gives incoming rotated shear

```text
Pxy = 0.3 sin(2 angle) + 0.21 cos(2 angle) Pa
```

With β = exp(−Δt G/η), the section row equates the 3.85 Pa persistent background shear minus β Pxy minus η(1−β) χV to the positive-speed RSF shear resistance plus radiation damping. Both G and η have numerical value 10 in SI units. At fixed age the scalar solve gives **0.0755989521878976 m/s** for the translated parent, against **0.0621828412259187 m/s** for the receiving-cell parent. The checker compares both returned vertex rates, time-integrated slips, exact aging updates and the translated, rotated and relaxed stress components at every native (CellId,q). Its 2e−10 absolute budget also requires each native velocity to match the imposed translation.

The separate diagonal-gradient specimen pairs the actual Q3 `FaultStressLoad` at a receiving cell with the virtual displacement (x,0). Its xx load is insensitive to the slip contribution in xy. Both solvers use the real assembled Stokes right-hand side. The uniform-rate experiment above exposes the error in the solved fault rate if the incoming tensor stays in its original cell. Reordering the four compositions by name and redistributing onto two ranks must leave that independent solution unchanged.

## Coupled Jacobian and lifecycle

The five-station dipping specimen uses resolved traction, a 0.2 m normal-traction filter, a nonuniform Gaussian phase and nonuniform RSF age and background shear. The six existing rock/section directional differences now run on the second physical interval, from the accepted nonuniform first-step stress. The probe uses the ordinary field completion notification after transport has prepared the parent. Each difference fixes that parent across perturbations, including the admissible one-sided probe at the rate floor. The [weak form for the original test](../mature-newton/VERIFY.md#what-the-directional-difference-measures) defines the signs, pressure scaling and quadratures. The field stage uses accepted rock velocity, current-stage MPI traces and one batched tensor advance. Each mechanics iteration receives the same rotated parent. Acceptance publishes the constitutive endpoint. Rejected attempts discard their transported state.

## Replay from the worktree root

Build these probes against the same Release SDK as the installed executable. The test-plugin CMake project builds the existing two transport fixtures and the original rejection fixture. Use a fresh directory for each run.

```sh
ROOT=$PWD
I=$ROOT/build-mature-transport/install
B=$ROOT/build-mature-transport/mechanics
SDK=$I/lib/cmake/Aspect
mkdir -p "$B/test-plugins"
cat > "$B/test-plugins/CMakeLists.txt" <<'CMAKE'
cmake_minimum_required(VERSION 3.13.4)
find_package(Aspect 3.1 REQUIRED HINTS ${Aspect_DIR})
DEAL_II_INITIALIZE_CACHED_VARIABLES()
project(transport_checks)
foreach(plugin fixed_fault dg_stress_transport dg_stress_spin_order)
  add_library(${plugin} SHARED "${SOURCE_ROOT}/tests/${plugin}.cc")
  ASPECT_SETUP_PLUGIN(${plugin})
endforeach()
CMAKE
for name in probe layered test-plugins; do
  case "$name" in
    probe) src="$ROOT/benchmarks/fixed_fault/coupled_newton" ;;
    layered) src="$ROOT/benchmarks/layered_moving_fault" ;;
    test-plugins) src="$B/$name" ;;
  esac
  cmake -S "$src" -B "$B/$name-build" -DAspect_DIR="$SDK" -DSOURCE_ROOT="$ROOT"
  cmake --build "$B/$name-build" -j1
done
export OMP_NUM_THREADS=1 DEAL_II_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
MPI=/opt/openmpi/5.0.6/bin/mpiexec
python3 -Bu benchmarks/fixed_fault/coupled_newton/check.py "$I" \
    "$B/probe-build/libmature_newton_probe.release.so" \
    "$B/layered-build/liblayered_moving_fault.release.so" \
    "$B/test-plugins-build/libfixed_fault.release.so" "$B/verified" --mpiexec "$MPI"
python3 -Bu benchmarks/fixed_fault/check_transport.py "$I/bin/aspect-release" \
    "$B/test-plugins-build" "$B/face" --mpiexec "$MPI"
python3 refactoring/phase-field-fault/results/mature-stress-transport/plot_mechanics.py \
    "$B/verified" refactoring/phase-field-fault/results/mature-stress-transport/transported-shear.png
```

## Measured results

| Measurement | Installed result | Independent comparison |
|---|---:|---:|
| Initialization rate, both IDs | 0.0547160470691 m/s | 0.0547160470691 m/s |
| 12.5 ms rate, both solvers and both IDs | 0.0755989521879 m/s | 0.0755989521879 m/s |
| Rate from the historical stationary-stress solver | 0.0621828412259 m/s | 0.0621828412259 m/s |
| 12.5 ms accumulated slip | 0.000944986902349 m | 0.0125 s × 0.0755989521879 m/s |
| 12.5 ms accepted age | 8.89765423294 s | 8.89765423294 s |
| Receiving-cell Stokes action, Picard | −0.29364437004440325 Pa m² | −0.29364437004440386 Pa m² |
| Receiving-cell Stokes action, Newton | −0.2936443700444038 Pa m² | −0.29364437004440386 Pa m² |
| Receiving-cell action with old stress | −0.3084580370518121 Pa m² | misses the action by 0.0148136670 Pa m² |

The first initialization retained all three prescribed DG components to 1.11e−16 Pa. At the first physical endpoint the maximum error over 18 native samples and all three components was 1.64e−14 Pa with Picard, 3.11e−15 Pa with Newton, and 2.89e−15 Pa with two-rank Newton after permuting the fields to phase, xy, xx, yy. Both material vertices returned raw and filtered normal traction of 5.000000000000 Pa and shear traction of 3.633015021429 Pa, agreeing with the independent RSF-plus-damping resistance. The permuted two-rank run emitted all three named nodal DGQ2 field notifications and the generic phase completion in their actual input order. The high-drift case took three SSPRK3 substeps for a 0.1 m displacement. Starting Newton from the identical Picard time-zero checkpoint (generation 01) gave maximum differences from the first Picard endpoint of 1.24e−15 m/s, 1.55e−17 m of slip, 1.78e−14 s of age, 1.79e−14 Pa of stress and 5.55e−17 J/m of internal shear work.

On the dipping case the first-step accepted shear ranged from −0.01646915594 to +0.02419057119 Pa. Transported-parent Jacobian differences passed on one and two ranks for velocity-only, pressure-only, slip-only, mixed and recovered corrections, and the admissible one-sided rate-floor direction. The two-rank mixed errors at h = 0.0001 were 1.48e−13 Pa m in momentum, 2.85e−13 Pa m in scaled continuity and 3.65e−12 Pa m in section force. A maximum filter change of 0.0696759 Pa and at least 466 active Q8 points per rank were observed. The prescribed-compression pressure-only section derivative was exactly zero.

The dipping comparison from generation 02 (12.5 to 25 ms) passed all five material IDs and 144 native points at the established tolerances, 1e−10 absolute plus 1e−8 relative. Maximum differences were 5.88e−15 m/s in rate, 7.38e−17 m in slip, 6.67e−14 s in age, 6.67e−15 Pa in traction, 9.53e−15 Pa in stress and 4.25e−15 Pa in pressure. The retry log showed zero tensor advances at initialization, one on the rejected 25 ms attempt, one at retried 12.5 ms, and one more to 25 ms. The field and tensor announcements preceded the Newton corrections. Both static- and heated-field retries reproduced every accepted material and native sample exactly. The heated endpoints also reproduced 293.0125 and 293.025 K. A static yy, stress transport assigned to the generic phase, explicitly disabled transport, legacy no-advection schedules, conflicting solver selections and interior Newton all stopped during admission.

The separate receiving-cell suite passed the signed face-transfer oracle, the deliberate nonfinite-output mutations, collective nonfinite inflow and finite-overflow checks, serial and two-rank spin-order discrimination and the exact clean/retried history. At the receiver the nonuniform spin case gave 0.0556310437510 Pa in xy, against 0.0556310437510 Pa with rotation after transport and 0.0548833567199 Pa with the operations reversed. The moving Picard case with bounded phase crossed the cell face: material ID 9 moved from x = −0.01516854229 m to +0.01004415406 m; its rates were 0.162394328437 and 0.156010926698 m/s. All 20 accepted ages, slip increments, Maxwell shear histories and the frozen crossing rates passed the existing checker.

![Accepted stress and slip rate on the affine shear ramp](transported-shear.png)

**Figure.** At 12.5 ms, Picard and Newton are compared with the translated and receiving-cell predictions for native xy shear and both material slip rates. The old-stress error in rate is 0.013416110962 m/s, or 17.75% of the transported rate.

## Two initialization controls

The first analytic shear-ramp design prescribed both wall velocities on every face and used a volume pressure gauge. Picard reproduced the analytic trajectory. Newton stalled during the zero-duration initialization, with bulk residual 0.000475188 at correction 59 against a goal of 4.26924e−10 and scaled section residual 1.11323e−6 against 1e−12. The previous installed Newton executable gave the same initialization failure before any spatial transport, with its historical transport switch off. The experiment now anchors the pressure on the top with the exact normal traction for the same velocity and shear stress. The scientific tolerances and independent rate and stress predictions were retained. The all-velocity Dirichlet Newton setup remains unqualified.

In the diagonal-gradient Stokes-load control, the trial velocity with the 8 m/s wall lift against a zero interior predictor opened the resolved-traction fault with the default initial pressure guess before the first Newton correction. For this fixture the adiabatic initial pressure guess is 100 Pa. Friction still consumes the Stokes-resolved normal traction. The free normal traction determines the solved pressure and the independent mechanical prediction stayed the same.

The archived, pre-migration executable was build-newton-scheme/install/bin/aspect-release. On that core the initial affine shear-ramp control with all wall velocities fixed and old transport disabled gave vertex rates 0.06218284122589 and 0.06218284122595 m/s. Old transport enabled instead gave 0.07559895218787 and 0.07559895218793 m/s, establishing the rate discrepancy on the original formulation as well.

The moving Picard replay used the same installed material, geometry table and observer.

```sh
mkdir "$B/moving"
printf 'include %s\nset Additional shared libraries = %s\nset Output directory = %s\n' \
    "$I/benchmarks/layered_moving_fault/layered.prm" \
    "$B/layered-build/liblayered_moving_fault.release.so" \
    "$B/moving/output-layered_moving_fault" > "$B/moving/case.prm"
(cd "$B/moving" && ASPECT_SOURCE_DIR="$I" "$I/bin/aspect-release" case.prm && python3 "$ROOT/tests/layered_moving_fault.sh")
```

## Historical field schedule and resistance checkpoints

The historical comparison writes `no Advection, iterated Stokes`, four static compositions and `Advect physical stress = true` for the old writer. Its material transports the tensor. The installed executable reads the field-stage methods. The current-executable viscosity-alias tests continue using the current schedule under both spellings.

The homogeneous dashpot oracle prescribes zero incoming stress at the top during the first interval and the 12.5 ms accepted uniform shear of 0.0325 Pa on the incoming bottom during the second. At 25 ms the two-vertex balance gives (3.85 − 0.045) Pa / (20 Pa s/m) = 0.19025 m/s. All four variants passed at the original absolute tolerance of 2e−12 m/s. With the default zero exterior stress the measured rates at that clock were 0.1902517252306874 and 0.19024827476931264 m/s. These are the measured boundary-inflow effect. The zero-stress initial parent is common to the two experiments.

The pre-signature writer (SHA-256 `13b77da9c2beda96f4c24441956919579c9d5eb3eb3e933c37c3d22846183901`) accepted the historical deck and wrote generations 01–03. The current executable read generation 02 and accepted 25 ms. Against the old uninterrupted trajectory, the three published physical stress components and both ages at 25 ms were identical; the largest changes were 8.67e−19 m in accumulated slip and 2.78e−17 m/s in rate. A change to the unrecorded slip distance altered the resulting first vertex rate from 0.166801715919 to 0.171877116137 m/s. The optional strict cross-build byte comparison remains open. It first distinguishes the fresh runs at zero time, on ID 1 (old 0.16679088063620232, new 0.16679088063620229 m/s). The maximum absolute age, slip and rate differences across all three clocks were 8.88e−16 s, 1.31e−18 m and 8.33e−17 m/s. The largest difference across all three visualized physical stress components and clocks was 2.59e−18 Pa. The original byte criterion was retained.

The current settings suite and the optional pre-signature lane run in separate fresh destinations, with one rank and one numerical thread. Build the external dashpot against the installed SDK.

```sh
H=$ROOT/build-mature-transport/historical
mkdir -p "$H/dashpot"
cat > "$H/dashpot/CMakeLists.txt" <<'CMAKE'
cmake_minimum_required(VERSION 3.13.4)
find_package(Aspect 3.1 REQUIRED HINTS ${Aspect_DIR})
DEAL_II_INITIALIZE_CACHED_VARIABLES()
project(dashpot)
add_library(dashpot SHARED "${SOURCE_ROOT}/benchmarks/growing_fault/linear_resistance.cc")
ASPECT_SETUP_PLUGIN(dashpot)
CMAKE
cmake -S "$H/dashpot" -B "$H/dashpot-build" -DAspect_DIR="$SDK" -DSOURCE_ROOT="$ROOT"
cmake --build "$H/dashpot-build" -j1
OLD=$ROOT/build-interface-c2/qualified-sdk/bin/aspect-release
sha256sum "$OLD"
python3 -Bu benchmarks/fixed_fault/check_mature_settings.py "$I/bin/aspect-release" \
    "$B/test-plugins-build/libfixed_fault.release.so" "$H/dashpot-build/libdashpot.release.so" "$H/current"
python3 -Bu benchmarks/fixed_fault/check_mature_settings.py "$I/bin/aspect-release" \
    "$B/test-plugins-build/libfixed_fault.release.so" "$H/dashpot-build/libdashpot.release.so" "$H/reader" \
    --legacy-writer "$OLD"
```

The mature one-rank pair of the cost benchmark also completed all three clocks on both binaries. Both reported 28, 12 and 13 nonlinear assemblies and printed the same RMS and maximum velocity at each clock. Whole statistics files differ. The field stage adds five zero-valued solver-iteration columns, and the Stokes iteration counts also differ at zero and 12.5 ms. This pair does not qualify a matched five-pair wall-clock comparison.

```sh
PYTHONPATH=benchmarks python3 - "$OLD" "$I/bin/aspect-release" "$H" "$MPI" <<'PY'
import sys
from pathlib import Path
from measure_fault_cost import historical_transport_input, run
old, current, dest, mpi = sys.argv[1:]
deck = Path('benchmarks/fixed_fault/fixed_fault.prm').read_text() + """
set Output directory = output
subsection Postprocess
  set List of postprocessors = fixed fault statistics, velocity statistics
end
"""
for label, binary, prm in [('baseline', old, historical_transport_input(deck)), ('current', current, deck)]:
    print(label, run(Path(binary), Path(dest)/f'cost-{label}', prm, 1, mpi, False))
PY
diff -u "$H/cost-baseline/output/statistics" "$H/cost-current/output/statistics"
```
