# Shared friction and the response to an evolving AT1 seed

The accepted phase, stored cohesive strain and native strip work identify two distinct effects. Changing phase alters the mechanical response even while the phase-supported tip stays at the seed. Admitting another strip then gives rock that was intact at the preceding accepted endpoint a signed slip increment and recoverable cohesive energy.

## Signed resistance and its time level

Let `u=|V|` in m/s, `θ` be age in s and `σ` be positive physical compression in Pa. Both routes evaluate

```text
z     = u/(2 V0) exp[(f0 + b log(θ V0 / Dc))/a]
f     = σ a asinh(z) + ηr u                    [Pa]
k     = σ a z/sqrt(1+z²)                      [Pa]
∂f/∂u at fixed θ = k/u + ηr                   [Pa s/m]
∂f/∂σ at fixed θ,u = a asinh(z)
```

`RateAndStateFriction::resistance` calls the shared `evaluate_fixed_age` and supplies this traction and the two partials to the mature solve. BP3 asks the same routine for the local station-dependent coefficients at its quadrature point and interpolates the accepted log age. Each generic resistance plugin retains its own interpolation rule.

For the growing stage `h=Δt/2`, `x=h u/Dc` and `θh=θn exp(−x) + h(1−exp(−x))/x`. The limit at zero speed is `θn+h`. The growing root calls the same fixed-age evaluation at `θh(u)`, imposes the sign of the free rate, and solves `V + M f_signed = Vfree`. With accepted age, mobility, pressure and bulk predictor held fixed, the extra contribution to the positive-speed slope is `k b θ'h/(a θh)`. The condensed derivative of signed resistance with respect to signed free rate is `f'/(1+M f')` on both sides of zero. At sufficiently small `u`, evaluating `u f'` and dividing by `u+M u f'` avoids overflow. At zero rate the analytic compliance supplies this slope directly. The existing monotonicity bound `ηr >= σ h b/Dc` applies. Only acceptance advances age over the full physical duration.

The unit check compares both signs with independently centered differences of the stage law and also requires the stage slope to differ from the fixed-age one. At 0.025 m/s, 200 Pa and a half duration of 0.01 s, θh = 9.76297515547 s and the traction magnitude is 154.560675845 Pa. The fixed-age slope is 1120 Pa s/m; the independently differenced stage slope is 1116.00203165 Pa s/m. Dropping the age chain rule fails the test for both signs. The change retains the previous signed root, mobility, age update, zero-speed limit and rejection threshold. The pressure input and resistance plugin interface are unchanged.

### Bitwise check at identical arguments

The transport-on executable supplied the six law parameters and five signed-root arguments at entry to `RateAndStateFriction::solve_strip`. The 251 seed calls (through the 250th distinct argument tuple) and all 572 granite calls in the one-step startup included 465 locked calls. The capture contains 359 distinct eleven-double tuples. We replayed each at both signs, plus six evaluations from the established extreme-creep unit fixture (including zero mobility). For each nonzero returned rate the plugin also evaluates the positive law at that rate magnitude and the computed stage age. The response records contain signed rate, resistance, condensed slope, fixed-age traction, both fixed-age partial derivatives, and stage age, each written in hexadecimal floating point. At zero rate the mature law is outside its positive-speed contract; those three fields have no value.

The files of 1,652 results matched **bit for bit** between the two installed executables. SHA-256 was `a570840a0e1e54e9f4ab1d854ff94cef6b382176476225975f23cfa67a86e76e`. In the extreme case the uncondensed speed slope overflows on both builds, while the signed section tangent is finite at 3333.33333333 Pa s/m. The fixed-age disassemblies have different register allocation but retain the same rounding of radiation damping times speed followed by the fused addition of the asinh term. This isolates the friction extraction from changes in the inputs delivered to it elsewhere in the assembly.

A small diagnostic plugin calls each installation's own methods. The compressed input contains binary64 values in hexadecimal; normal comparison leaves it untouched. Run these commands from the worktree root with fresh destinations.

```bash
F=refactoring/phase-field-fault/results/formed-mechanics/friction
bash "$F/run.sh" build-fault-parcel/install /tmp/reference-friction
bash "$F/run.sh" build-formed-mechanics/install /tmp/candidate-friction
cmp /tmp/{reference,candidate}-friction/responses.hex
sha256sum /tmp/{reference,candidate}-friction/responses.hex
```

To repeat the capture on the original Linux x86-64 release, use the transport-on seed Krylov input and the transport-on granite direct input on a single rank. The replay plugin itself uses declared C++ methods and requires no debugger.

```bash
F="$PWD/refactoring/phase-field-fault/results/formed-mechanics/friction"
A="$PWD/build-fault-parcel/install/bin/aspect-release"
P=$(mktemp -d)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DEAL_II_NUM_THREADS=1
for which in seed granite; do
  case "$which" in
    seed) input=build-fault-parcel/seed-krylov/output/original.prm ;;
    granite) input=build-formed-mechanics/transport-baseline-granite-direct/output/original.prm ;;
  esac
  cp "$input" "$P/$which.prm"
  printf '\nset Output directory = %s\n' "$P/$which-output" >> "$P/$which.prm"
  RSF_PROBE_CAPTURE="$P/$which.hex" gdb -q -batch -x "$F/capture.gdb" --args "$A" "$P/$which.prm"
done
cat "$P/seed.hex" "$P/granite.hex" | cmp - <(gzip -dc "$F/seed-granite.hex.gz")
```

## Phase changes before the tracked tip moves

We used the installed growing-seed input, 8 × 4 cells and nine physical strips. The two-rank computation used the distributed Krylov solver. `check_history.py --active-phase` rebuilds the six-component SSPRK3 parcel independently from the preceding history and accepted old velocity. At the returned midpoint displacement it integrates the free rates and mobilities with native physical areas and current strip lengths. Separate scalar bracketing solves recover all nine signed, stage-aged RSF roots. The checker then projects the reconstructed endpoint stress onto each cell's DGQ2 basis. It repeats this evaluation with the phase held at its preceding accepted value, using the **same** transported tensors, returned displacement, strip directions, pressure and accepted ages. The difference measures the conditional phase feedback at that iterate. A fully recoupled frozen experiment would additionally change the velocity.

| Endpoint (ms) | Largest native phase increase | Largest absolute rate change (m/s) | Largest absolute resistance change (Pa) | Largest absolute published stress change (Pa) |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 0.125111857 | 1.53013875e−13 | 52.1995223 | 6.21689e−7 |
| 10 | 0.114278572 | 8.37666492e−5 | 0.129524353 | 8.23253312 |
| 15 | 0.0741305264 | 5.00267087e−4 | 0.578597108 | 12.0837961 |

Re-evaluating the evolved stage reproduced all accepted strip rates to 2.43e−16 m/s, resistances to 3.34e−13 Pa and projected native-point stresses to 3.77e−12 Pa over all three intervals. At 5 ms strip 8 turned to −0.147868087563 rad, within 1.91e−8 rad of the independent first-turn peak, and its width divided by cos(β) reproduced 0.250741886253 m. All FE coefficients, native-point values, accepted strip values and reported energies matched the transport-on two-rank Krylov seed exactly at all clocks.

The connected, phase-supported graph tip stayed at (1.433012702, 0.75) m through 15 ms. All nine strips had formed by 5 ms. Strip 8 retained its accepted direction through 15 ms. The area samples and the accepted FE field agreed to 1e−11 on each cell. At 10 ms the 0.05 phase contour advanced 0.01042 m on the sampling lattice (pixel diagonal 0.01473 m); that subpixel-scale change is distinct from motion of the 0.05-supported station on the material graph. The mature path has no evolving fracture rows.

As a sign control, reversing the returned bulk slip source at 10 ms changes the independent Maxwell rate defect from roundoff to 0.01205 /s. At the same clock the measured friction work is 0.00510280654 J/m and the recoverable cohesive energy is 0.000138848978 J/m. The independent fracture energy includes the SIPG faces. Its error is below 1e−12 J/m at all clocks.

## New formation after a physical parent

A separate 16 × 8 uniform compact-seed calculation starts with 15 material strips. Strip 11 at station 1.533333333 m has zero phase, native cohesive strain, integrated signed shear and formation flag at 2.5 ms. At 5 ms the strip is formed. Its signed slip and resistance are both negative, giving **positive** frictional work. The checker independently integrates tensor energy and slip from the native cells, recovers the arclength by dividing the undeformed transverse strip separation by the cosine of the accepted turn, checks whole-cell phase bounds by Bernstein subdivision, and checks phase-supported tip coordinates separately.

| Strip 11 at 5 ms | Measured result |
|---|---:|
| Peak phase in this strip | 0.00318067309 |
| Turn, arclength | +1.87932923e−5 rad, 0.133333333357 m |
| Rate, resistance | −5.72483420e−8 m/s, −10.6996171 Pa |
| Slip, age | −1.43120855e−10 m, 10.0049998568 s |
| Recoverable energy, interval friction work | 5.48615520e−8 J/m, 2.04178447e−10 J/m |

Over the whole specimen, stored cohesive energy was 0.000448785784 J/m and signed frictional dissipation was 0.000272322442 J/m. After accounting for stress transport and DG projection, the difference between external work and changes of energy plus dissipation was 3.74318143e−6 J/m. The compliance remainder was 3.74317172e−6 J/m. Including the returned phase-row work left a defect of −6.12e−14 J/m. The accepted strip turn exactly matched the transport-on control; the original per-field thresholds passed for native values, FE coefficients, strip records and ledger entries at all three clocks.

The 0.05-connected station moved from x = 1.25 to 1.26666667 m at 2.5 ms and stayed there at 5 ms. At that clock the 0.01 and 0.05 phase contours on the uniform observation lattice were at x = 1.44010417 and 1.37239583 m (pixel diagonal 0.00737 m), while the last formed station was at x = 1.53333333 m. This measured gap between formation and the traced damage contours distinguishes a mechanical history flag from a physical front.

## Assembled cross derivatives

The `growing fault samples` plugin enters the production `MidpointSystem::assemble_stage` with a fixed incoming parcel, orientation and age. It perturbs the Q2 displacement increment alone, then the DGQ2 Bernstein phase alone, at an interior stage with phase coefficients near 0.22. No coefficient crosses an obstacle. Each residual evaluation solves the nonlinear signed strip balance again. Each Jacobian action eliminates the strip resistance border. The phase row uses the native drive with a minus sign and the AT1 volume/face fracture row scaled by Kf; the momentum row uses tension-positive stress against the plane-strain deviator and the pressure term, scaled by G. Physical volume is `JxW` per unit strike length. On two ranks the direct and distributed corrections also test a nonzero return on one owner produced by a perturbation on the other owner. This check of the stage operator precedes the solve; the history and energy measurements above use accepted states from ordinary unperturbed solves.

Both direct and distributed Krylov passed on one and two MPI ranks during the baseline and final runs. At a centered perturbation of 1e−4, the final two-rank norms and errors were

| Input direction → residual block | Norm of assembled action | Relative error |
|---|---:|---:|
| Displacement → phase (rows divided by Kf) | 1.52060995e−4 m² | 2.89e−8 |
| Phase → momentum (rows divided by G) | 1.19001455e−6 m | 1.94e−9 |
| Displacement → momentum | 0.00349190442 m | 6.45e−11 |

The probe uses the existing 2e−5 relative tolerance. A separate distributed section-border test measured a 6.01886976e−10 scaled-row response at a remote owner with a centered-difference defect of 1.37e−16. The uncondensed force on the test displacement `v=(x,0)`, after adding back pressure work, was −72.84665978747611 J/m. Integrating the physical stage stress gave −72.84665978747589 J/m; reversing its sign gives a 145.693319575 J/m defect. These are integrated deviatoric quantities for the deliberately perturbed stage, separate from the physical wall work of the accepted runs.

## Replay

Run from the repository root with the matching Release plugins installed as in `requalify.sh plugins`. Use fresh destinations for the solver runs. The `growth` group in the main requalification script runs the 8 × 4 seed and the transport-on baseline comparison. The compact input and independent operator probe need the same source revision as the executable.

```bash
export WORK="$PWD/build-formed-mechanics/final"
export PREFIX="$PWD/build-formed-mechanics/install"
export PATH=/opt/openmpi/5.0.6/bin:$PATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DEAL_II_NUM_THREADS=1
A="$PREFIX/bin/aspect-release"
P="$WORK/plugins/growing/libgrowing_fault_checks.release.so"
R=refactoring/phase-field-fault/results/formed-mechanics
G=benchmarks/growing_fault
F=benchmarks/granite_fault_growth/amr
B="$PWD/build-fault-parcel"
"$A" --test 'Mature and signed strip RSF use the same traction at the same age'
python3 -Bu "$G/check_midpoint_correction.py" "$A" "$P" "$WORK/active-tangent" --mpiexec "$(command -v mpiexec)"
python3 -Bu "$G/check_history.py" "$WORK/seed/output" --active-phase
python3 -Bu "$F/trajectory.py" "$WORK/seed/output" --samples 24
python3 -Bu "$F/run_advancing.py" "$A" "$WORK/active-compact" uniform --case compact --ranks 1
python3 -Bu "$R/check_formation.py" "$WORK/active-compact/output" "$B/mesh-repeat-clean/output"
python3 -Bu "$F/trajectory.py" "$WORK/active-compact/output" --compare "$B/mesh-repeat-clean/output" --samples 24
```

The candidate Release executable reported source `6e30a69b1` and SHA-256 `e92dab6733622d8ab99d1dded3c198358679d38e5a56816268fd9c37a151ddc4`. The compact two-interval replay took 67.12 s elapsed and 316364 KiB peak RSS (one rank, one thread). The signed-root test passed all seven assertions. Cold-creep publication in the final 8 × 4 executable satisfied the signed law to 2.13e−14 Pa. The largest error of the rate reconstructed from signed native increments was 2.99e−27 m/s against a 1.35e−24 m/s budget; frictional work was positive at 8.45e−23 J/m. The independent stateless dashpot checks also passed under reversed loading and the mature positive-sense control.

The transport-on reference executable at `c9b57c8cb` can produce fresh matching controls by supplying `$B/install/bin/aspect-release` and `$B/plugins/growing/libgrowing_fault_checks.release.so` in the same commands. For the seed use `python3 -Bu "$G/check_midpoint_solvers.py" run "$B/install/bin/aspect-release" NEW-SEED --ranks 2 --solver 'distributed Krylov' --mpiexec "$(command -v mpiexec)"`. The reference checkers read the existing baseline outputs without regenerating them.
