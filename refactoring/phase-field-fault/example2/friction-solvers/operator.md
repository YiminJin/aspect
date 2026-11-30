# Strip friction operator and local verification

At each mechanical trial, the native cell quadrature is integrated by strip to obtain the signed free speed and mobility. Each MPI rank receives the same reduced values. `MidpointSystem::assemble_stage` calls `MidpointSystem::solve_strip` on this pair and the strip's compression. Prospective-plane scoring uses the same operation with the geometry of each candidate. The local solve returns signed rate in m/s, signed frictional resistance in Pa and the derivative of resistance with respect to signed free rate in Pa s/m. The mobility, compression, strip measure, material constants, accepted age, and half-duration stay fixed in the derivative. No further MPI reduction or Stokes assembly is needed for a lagged-age refresh.

With `h=dt/2`, parent age θₙ, and positive speed v, the returned resistance uses the exact aged state θₕ(v) and the regularized asinh law with radiation damping. The scalar residual is v + Mf(v,θₕ(v)) − |Vfree|. At a root, d(v)/d|Vfree| = 1/(1+Ms), where s is the full speed derivative including the variation in θₕ. Consequently df/dVfree = s/(1+Ms) under either slip sign. Each native residual and its condensed rank-one strip coupling use this result. Only post-accept publication advances constitutive age, using the accepted signed speed, the same incoming age, and the full duration.

Both methods bracket speed in [0,min(|Vfree|, εDc/dt)] when a slip cap is active. They require a change of sign across that interval to within the residual tolerance 32 eps |Vfree|. If a+bv d(log θₕ)/dv stays positive by the budget bound, the root in the interval is unique. Otherwise damping must cover the whole-interval bound p h b / Dc. Near zero, both solvers work in asinh(v/creep scale) with limiting arithmetic for the tangent. Lagged state starts from the zero-speed stage age, solves each fixed-age equation in the bracket, recomputes age from the parent, and tests the original residual. A stagnant iteration or 32 age refreshes selects the safeguarded full solve and increments the fallback counter. The frozen slope used inside a lagged solve never enters the mechanics Jacobian.

## Three-root discriminator

Granite data are 70 MPa compression, 1 µm slip distance, 1 µm/s reference speed, 1 s incoming age, μ₀=0.75, a=0.0137, b=0.0156, and damping 4.2031734×10⁶ Pa s/m. With dt=1.25 ms, ε=0.1, mobility 5×10⁻⁹ m/(Pa s), and |Vfree|=0.28 m/s, the independent extended-precision direct asinh law and scalar bisections give:

| Unrestricted root | Speed (mm/s) | Fits the 0.080 mm/s cap |
|---|---:|---|
| First | 0.039191559600 | yes |
| Second | 11.7570913143 | no |
| Third | 23.6513798664 | no |

Both production algorithms passed at both loading signs (rate error below 1×10⁻¹¹ relative and signed resistance checked at 1×10⁻¹³ relative). Three centered perturbation sizes, 10⁻⁶, 3×10⁻⁷ and 10⁻⁷ m/s, independently re-solve the nonlinear constitutive equation. Both returned slopes agree at the 10⁻⁸ relative test tolerance, with the largest relative error printed as 1×10⁻¹⁰. The condensed slope using fixed age instead differs by 2.3245×10⁻⁴ relative. Hence the test distinguishes a wrong chain rule even when the root itself is correct. The stage-aged slope is about 1.98333×10⁸ Pa s/m.

At 57 MPa applied shear with the same mobility, the maximum admissible speed has a negative residual. Each method rejects; repeating at one quarter the original duration gives an admissible 0.108680 mm/s. Tests also cover reversed extreme creep, exact zero and zero-mobility limits, a root at the cap, a different positive budget, insufficient and absent budget certificates, and the separate conservative damping route.

From the worktree root:

```sh
A=build-growing-friction/install/bin/aspect-release
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 DEAL_II_NUM_THREADS=1
"$A" --test 'Growing granite friction*' -s > build-growing-friction/scalar.log 2>&1
"$A" --test > build-growing-friction/all-unit.log 2>&1
```

Installed Release passed 92 assertions in the named test and 3,403 assertions in the 79-test full suite. The independent root and finite difference are in the final test in `unit_tests/material_sections.cc`.

## Remeshing and the compact-seed input

A fresh start of the existing compact miss fixture on 8×4 root cells fails during the **initial** mesh refinement with both the previous installation and the changed installation. The failure precedes the first call to strip friction. Native history packing evaluates the initial Bernstein FE phase. The compact seed cuts off at y=0.125 m inside an initial cell spanning [0,0.25] m. At x<1 m, the Q2 interpolation samples are 0, 0 and 4/9. Their quadratic reaches −1/18 at y=0.0625 m. The checkpoint at the end of the earlier initial refinement and a fresh, transversely resolved mesh give separate ways to test the physical mesh retry.

```sh
D=benchmarks/granite_fault_growth/amr
W=build-growing-friction
A=$W/install/bin/aspect-release
python3 "$D/run_advancing.py" "$A" "$W/amr-miss" miss --case compact --ranks 1
python3 "$D/run_advancing.py" build-prescribed-slip/install/bin/aspect-release \
  "$W/amr-old-miss" miss --case compact --ranks 1
```

### Original 92-cell parent and 128-cell uniform control

Generation 01 of the previously qualified four-field, transported-v3 run contains the accepted zero-duration physical history. The checkpoint metadata already points the driver at its **next** attempt, t=0.0025. The matching time-zero tables were emitted by its writer. The fresh resume below produces the 2.5 and 5 ms tables. The uniform control initializes its own 128-cell mesh and all physical fields. The replay archive SHA-256 is `66fc293416ac8054260491c1e0459fe0767a22fa53e1c6b8b689eab01eb6e75c`. Its `resume.z` has digest `f2082ae6610e980ba74cc2fbb817cd451dc35a01c4e9f887eb35acffde47d6a2`. Source files came from `build-fault-parcel/mesh-repeat/output`, whose solver log identifies the one-rank Release writer as `e5c3326ca` with the transported-stress changes. The input hashes (SHA-256) for `run.prm`, `compact.prm` and `growing_seed.prm` there are `2475b3a1424f83137a4d235a4a9c53b978946c35d27a571d162c1ce0f512dadb`, `bba14c9a59898b5691f2258501dfe631e830a4ae2b05f9d848ce295d09e40929` and `d1d78d6d9fe107cc45eccabb693a996c7dd779af9c513985038196c4677659f3`, respectively.

```sh
F=refactoring/phase-field-fault/example2/friction-solvers
mkdir "$W/original-parent"
tar -C "$W/original-parent" -xf "$F/compact-parent-v3.tar.gz"
python3 "$D/run_advancing.py" "$A" "$W/amr-original-resumed" miss --case compact \
  --ranks 1 --restart "$W/original-parent/restart/01"
python3 "$D/run_advancing.py" "$A" "$W/amr-original-clean" uniform --case compact --ranks 1
cp "$W/original-parent/"*0000*.csv "$W/amr-original-resumed/output/"
python3 "$D/check_recovery.py" "$W/amr-original-resumed" "$W/amr-original-clean" \
  --compact --ranks 1 --steps 2
```

Four newly exposed, seed-connected coarse cells triggered one mesh repeat at 2.5 ms. Twelve intact coarse parents and their 48 fine children had zero stored slip, phase and tensor history. The 128-cell accepted solve published at 2.5 and 5 ms with no slip-budget cut. At each clock, 8,640 native point records, all FE coefficients, 15 strip rows, pressures and the work balance passed the original checker. All ten files across the two accepted frames were byte-identical to the uniform control. The program took 103.8 seconds for the resumed trajectory and 76.0 seconds for uniform on one MPI rank, one numerical thread.

### Independent fresh starts with transverse seed cutoffs resolved

These inputs preserve the compact seed, 15 material strips, horizontal mesh spacing, 2.5 ms timestep, loading and the existing mesh policies. Eight transverse root cells place the y-cutoffs on faces. The missed trajectory starts at 154 cells. Its 2.5 ms trial exposes 16 underresolved seed-connected cells and repeats on 256 cells at the same duration. The uniform run starts on those 256 cells. Their initial strip tables and the native/FE data on all 120 common fine cells agree exactly. Of the 34 changed parents and 136 fine children, 10 parents and 40 children lie beside the seed (y<0.125 or y>0.875 m); the rest are forward of x=1.25 m. The largest absolute initial phase on these points is 2.083×10⁻¹⁶ and each slip and tensor history component is zero. The original fixture's geometry check assumes all modified cells lie *ahead* of the seed, so the fresh run uses the same strict trajectory comparison at the two accepted endpoints, including physical history updates.

Use a new pair of output directories and the generated inputs above:

```sh
for kind in miss clean; do
  base=$W/amr-miss
  if [ "$kind" = clean ]; then base=$W/amr-original-clean; fi
  dst=$W/amr-aligned-$kind
  mkdir "$dst"
  cp "$base/compact.prm" "$base/growing_seed.prm" "$dst/"
  sed 's/set Y repetitions = 4/set Y repetitions = 8/' "$base/run.prm" > "$dst/run.prm"
  python3 benchmarks/granite_fault_growth/run.py "$A" "$dst/run.prm" timing --ranks 1
done
python3 "$D/trajectory.py" "$W/amr-aligned-miss/output" \
  --compare "$W/amr-aligned-clean/output" --steps 1 2 --strict
```

Both fresh trajectories completed, taking 552.0 and 593.4 s for miss and clean. At 2.5 ms every accepted quantity passed the strict continuation comparison. The largest native xy stress and strip speed differences were 8.24×10⁻¹³ Pa and 3.28×10⁻²¹ m/s. At 5 ms that comparison fails first on native phase (maximum absolute difference 1.88×10⁻¹⁰); native xy stress differs by up to 0.00286338 Pa, signed strip rates by up to 4.28×10⁻¹⁰ m/s, and transport energy by +1.21791523424 J/m. Each trajectory's age and slip advance separately pass `check_interval` at both steps. The supplied strict command exits nonzero at the second endpoint. These two trajectories do **not** have identical parents for step two.

At time zero, coarse cell `58_0:` has a positive interpolation residual between 2.17×10⁻¹⁸ and 1.72×10⁻¹⁶ in nominally intact phase. Its upper right child `58_1:3` in the independently initialized uniform mesh has exactly zero phase. At 2.5 ms all 72 native points of this formed cell in the remeshed calculation have phase between 6.32×10⁻¹⁸ and 2.09×10⁻¹⁷, versus zero in the uniform run. This is the only formed cell that has a different positive-phase classification. `StripMaterialHistory::prepare_transported_parent` admits arriving cohesive strain on a formed strip when `phase[q] > 0`. That branch is present at line 752 of `source/material_model/phase_field_fault/strip_material_history.cc` in the starting revision, `674d7eb3e`. The supplemental physical trajectory itself has only been run on the changed executable.

The following independent energy reconstruction quantifies what this cell contributes. Its two strips are horizontal at both endpoints. Writing E=2Axy for engineering crack shear, the midpoint identities give E₂=2Es−Ein and Δγ=2(Es/B−Ein) from the signed local slip increment. Thus Ein=(E₂−BΔγ)/(2B−1). At the 72 points this gives incoming shear between −1.694×10⁻⁹ and +3.844×10⁻⁹ on the remeshed trajectory. The energy density weights its squared norm by G(1−φ)²/[mφ(1+φ)]. The integrated change in cohesive transport energy in this cell is +1.21791523424614 J/m, compared with zero in the uniform case's intact energy domain. This accounts for the difference in the entire transport ledger to 8.42×10⁻¹² J/m. The extra test exposes sensitivity of the existing cohesive parcel projection near zero phase. It does not isolate a friction-algorithm difference. The same-parent AMR control above has zero observed discrepancy. The intact-limit transport and initialization deserve separate review.

```sh
OPENBLAS_NUM_THREADS=1 python3 "$F/diagnose_aligned.py" \
  "$W/amr-aligned-miss/output" "$W/amr-aligned-clean/output"
```
