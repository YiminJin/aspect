# Verification record · Stage 15D

The reviewed and actual starting HEAD was `2da73b3103acfd5acd61ebcb6e6818830020c308`, origin YiminJin/aspect, branch `experiment/nodal-cohesive-friction`. No tracked changes. The 151 pre-existing untracked entries in `git status --short -uall` had SHA-256 `1e4cc60c2d2dd9e0dad5bd861bbee6ffdf69d702735dce727497afa32224a4f2`. The assignment and optional check had SHA-256 `65d4f5052cf724a92df6fc8fe00dfeb5e9b68a0bb2dd1ca6254818fe5ae71a78` and `b4c403051239e8480124fbda04f16281867bc7cc70752ad0b5b78da3333361dc`.

## Run from the worktree root

Use Python 3 with NumPy, SciPy, Matplotlib and gmpy2. The measured system used 3.14.7, 2.5.3, 1.18.1, 3.11.2 and 2.3.2 respectively, on Linux with extended-precision long double. Use normal Python execution with assertions enabled. The shell script creates a fresh scratch directory, prints its path and runs all checks serially. It also executes the optional companion when present. The calculations are independent of its output.

~~~sh
d=refactoring/phase-field-fault
t=$d/results/phase-equilibrium-handoff
bash "$t/verify.sh"
git diff --check 2da73b310
~~~

The following smaller commands reproduce the failed transfer from the committed uniform native state and regenerate the figure. The example loads one 64 cells/ℓ state, assembles a single displacement matrix and checks the first and worst negative rows. The figure reads measured data. No new section solve is needed for either command.

~~~sh
python3 "$t/transfer.py" example
python3 "$t/figure.py"
~~~

For the measured three-worker loading sweep the equivalent commands in a fresh directory are below. The main runs were partitioned across three single-threaded processes. The six extra meshes with shifted outer edges were also run serially. The complete one-worker replay reproduced all physical table values, both saved states array by array and the figure byte for byte. Compare timings and process memory separately. Binary long-double archives can have different padding.

~~~sh
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH
w=$(mktemp -d /tmp/rf15d-XXXXXXXX)
export MPLCONFIGDIR=$w/mpl
mkdir "$w/data"
if test -f "$d/at1_profile_check.py"
then
  python3 "$d/at1_profile_check.py" > "$w/data/companion.txt"
fi
python3 "$t/checks.py" "$w/data"
for i in 0 1 2; do
  python3 -u "$t/loading.py" "$w/sections" "$i" 3 > "$w/load$i.log" 2>&1 &
done
wait
python3 "$t/loading.py" "$w" collect
python3 "$t/transfer.py" "$w"
python3 "$t/transfer.py" example "$w" > "$w/data/example.txt"
python3 "$t/figure.py" "$w/data"
~~~

## Operator ownership and fixed-compliance audit

This is an independent invariant FE calculation. The ASPECT source was inspected. No ASPECT executable or distributed checkpoint was tested. The normal production caller is Simulator::solve_coupled_fault_newton → GrowingFault::advance_step. The material constructs the stationary layout and accepted fields. The solver caches shear shapes and gathers compliance, inventory and shear increments before the signed return. Endpoint checks and publication consume the same geometry. A spatially varying fraction would need to reach all those uses, including storage, guards and restart. The current production interface still describes a sharp band.

* The input specifies AT1, Gc, ℓ, G and cohesion. CrackGeometry supplies α′(0)=1 and c₀=8/3. CohesiveCurveHistory computes Kf and m, CohesiveDegradation supplies H and F. FractureRows includes both interface fluxes and the penalty based on the smaller adjacent normal height. The phase penalty inherits 10. The input's angle, prestress, band phase and fixed width are excluded from the solved invariant section.
* Stage 9B supplies Section, the original obstacle solver and bordered step, energy including faces and the polynomial peak. The present Profile supplies the physical calibration, wall distance and fixed-U residual. Its SIPG action uses differences. An independent loop evaluates test gradients and face terms on both traces. The old assembled stiffness supplies the Newton block. Stage 9D's shared Slab operators supply the two shear moments and their derivative. The stationary cut instead solves the global displacement problem. This checks the actual moment reduction against a different elimination.
* In Stage 15C, mechanics defines c=k w F₀, checks Band.c against it and uses the band's own c for the locked block. The reduced transient imports that constant for the diagonal solve and force equation. The native ledger integrates its own c but the inverse comparison uses the shared constant. The old tangent and inverse-norm diagnostics also use the common c. Those assumptions held for the equal-integral controls only. The present cut reuses the Q2 derivative, profile controls, signed law, exponential age and MPFR velocity solve. Each cut computes c from W and F and supplies S explicitly to both returns. The only sharp c import is the deliberate negative control. The archives are unchanged.

~~~text
benchmarks/growing_fault/stationary_cuts/stationary.prm
source/phase_field/crack_geometry.cc
source/phase_field/degradation.cc
source/phase_field/fracture_rows.cc
source/simulator/parameters.cc
source/simulator/solver_schemes.cc
source/material_model/phase_field_fault/cohesive_curve_history.cc
include/aspect/material_model/phase_field_fault/stationary_cut_history.h
source/simulator/solver/stationary_cut_assembly.cc
refactoring/phase-field-fault/results/cohesive-section/equilibrium.py
refactoring/phase-field-fault/results/cohesive-section/newton.py
refactoring/phase-field-fault/results/midpoint-history/slip_control.py
refactoring/phase-field-fault/results/endpoint-equilibrium/endpoint.py
refactoring/phase-field-fault/results/stationary-transverse-profile/mechanics.py
refactoring/phase-field-fault/results/stationary-transverse-profile/transient.py
refactoring/phase-field-fault/results/stationary-transverse-profile/native.py
~~~

## Checks and exceptions

**Independent references.** The supplied P1 result at 256 cells/ℓ has midpoint error 1.91×10⁻⁶ and half-width 1.25ℓ. Its analytical and shooting controls pass. Separately inverting the first integral at the prescribed slips gives the 0.25 and 0.35 peaks within 4×10⁻¹². Increasing the angular rule from 48 to 96 changes no reported scalar by 10⁻⁹ in the table units. The companion fixes peak to compute slip, whereas continuation receives only slip. The higher state uses U=73.08197783 µm.

**Convergence.** Forty paths give 1,456 accepted positive steps through the first target, with 3,526 active-set corrections. The largest projected residual is 1.88×10⁻¹¹ or less, free-row residual ≤9.965×10⁻¹¹ J/m² and wrong lower reaction zero. The independent row difference is ≤1.16×10⁻¹¹ J/m². The largest accumulated absolute phase reaction work is 2.69×10⁻⁹ J/m² or less. At most 5.41 s and 98 MiB per main loading path on this machine. These costs include first-guess generation and per-step checks, excluding the separate cycle, higher branch and stationary replay.

**Tangent.** At fixed U, test smooth and discontinuous directions by centered differences, and an intact coefficient by a forward second-order difference. Use the analytic linear surface increment to separate subtraction noise. For a loaded smooth direction at 10⁻⁵ the scale is 160.18 J/m². The maximum direct error over the two spaces is 1.22×10⁻⁷, stable error 1.90×10⁻⁸ and fixed-T error about 218.4 J/m². The step sweep passes 10⁻¹⁰ + 10⁻⁹ times the action scale. The intact test uses the finite right derivative even where the recoverable shear is zero.

**Work.** At 64 cells/ℓ the uniform trapezoidal defects for 8, 16, 32, 64 and 128 steps are 1.120976, .280366, .070099, .017526 and .004382 J/m². At 256 cells/ℓ the target surface and spring energies are 1989.714036 and 1381.235057 J/m². The first Q2 unload check failed when applying the uniform spring identity. At 64 cells per ℓ, on the first unload to 90% of the peak slip, the omitted change is −1.68626×10⁻⁸ J/m². Full unloading gives −8.87507×10⁻⁸. Independently integrating the stress variance explains it and the wall-work defect falls below 7×10⁻¹³ J/m² through the old maximum. The original spring-only discrepancy is preserved.

**Starts and retries.** On the 128 cells/ℓ mesh the direct unloaded and first positive guesses hit 60 iterations. Their last unreplaced negative rows were 1064 (−79.04 J/m²) and 905 (−37.46 J/m²) respectively. No such iterate was accepted. Interpolating the first solved 16 cells/ℓ iterate avoids the failures with the physical obstacle unchanged. Subsequent steps extrapolate the last two accepted fields. A separate same-load correction of the projected state hit the cap at 192 and 256. Rows 2784 and 3654 still had −7.32×10⁻⁹ and −4.30×10⁻⁹ J/m². Restarting from the last trial with the original immutable obstacle required 24 and 51 further corrections. No convergence criterion changed.

**Native checks.** Across transfer states, the original scaled interior force peaks below 2.80×10⁻²¹, slip error below 1.49×10⁻²² m and elastic storage error below 5.02×10⁻¹³ J/m². The signed holds use four or 32 steps over one second. The largest stress drift is below 1.97×10⁻⁸ Pa. The MPFR check of the near-rest signed balance agrees to 7.83×10⁻²⁷ Pa. The line/area gate is 10⁻¹¹ max(10⁻¹²,|work|) J/m². Nonzero virtual work separately exercises the adjoint. The flat and tapered controls have the same local c but fixed-wall compliances 1.08656 and 1.22242 µm/MPa. Their phases are prescribed controls only.

## Reading the evidence

All tables are in the study data directory. Energies and phase rows use J/m², stresses Pa, lengths m and ages s unless indicated. Indexing starts at zero with cells ordered from the negative wall. Each triple is left endpoint, middle Bernstein coefficient and right endpoint. The signed x column is r/ℓ. The label `contact` denotes the x=½ probe of the unloaded solution, also sampled on loaded sections for comparison. N counts cells per ℓ. The path name gives space, N, positive load count, normal order, wall distance in ℓ and numerical starting radius in ℓ.

* `unloaded`, `unloaded_faces`, `continuum`, `companion` and `profiles` cover the exact and discrete references. `support_mm` is the outer boundary of a positive cell. `edge12_mm`, `edge8_mm` and `edge5_mm` are outermost polynomial crossings at 10⁻¹², 10⁻⁸ and 10⁻⁵. `face` in an energy table is the complete signed face contribution.
* `loaded` summarizes each history. `loading` and `cycle` give steps of the two 64 cells/ℓ histories. `higher` continues the increasing paths. `faces` records traces and their original rows. `initial_actions`, `actions`, `starts` and `retries` preserve perturbations and convergence diagnostics.
* `incoming` compares raw transferred fields to the source. `projection` imposes Q2 compatibility on each stated input. `corrected` retains the old phase as an obstacle while solving again. `elastic` and `holds` separate frictionless increments and signed resistance. `compliance` includes the deliberately wrong sharp value. `onset` brackets raw zero and the wrong-sign limit by bisection. `brackets` tests finite load spacing including the freely solved endpoint. `center` gives the signed center row. `example` is the one-state reproducer.
* Two compressed NumPy states save the 64 cells/ℓ input histories. `D` and `lower` are the reflected half-vectors, with full indexing given by min(i,3·cells−1−i). `phase_rows` uses both traces on the whole domain. `edges`, `r` and `weights` specify the physical cells and Q8 rule. `T`, `t`, `A`, `U`, `absolute` and `travel` are the common reaction, local stress, local recoverable shear, prescribed slip, accumulated absolute local shear and cut travel. The displacement reconstruction is described in the equations. The signed hold clock starts at transfer.

~~~text
refactoring/phase-field-fault/results/phase-equilibrium-handoff/data/uniform.npz
refactoring/phase-field-fault/results/phase-equilibrium-handoff/data/Q2.npz
~~~
