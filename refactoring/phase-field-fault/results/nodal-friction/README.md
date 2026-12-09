# Nodal friction on a prescribed material curve

The inclined transfer passes its whole-band reference on one and two MPI ranks. The static loaded growing solve also passes. **The moving, loaded solve fails at the first 10 ms step.** The curve and its material IDs move correctly, but the bulk midpoint momentum equation receives phase, stress and strain prepared for an endpoint receiver. Halving the cell width reduces the worst nodal rate error from 0.01917 to 0.01689 m/s. The independently predicted error from the time mismatch alone is 0.01601 m/s. Keep the pilot experimental and review how parcel histories enter the stage before advancing to nonlinear friction.

## Interior transfer

The fixed Cartesian box is 2 by 1 m. The curve starts at (0.613, 0.197) m, has length 0.8 m and carries four material nodes at arclengths 0, 0.2, 0.5, 0.8 m. End planes cut the rectangular support at the two terminal nodes. Only the interval between them and within 0.105 m normal distance participates. Projection there is unique, the two adjacent weights sum to one, and the whole rectangle stays inside the domain. Disabled extrapolation outside the rectangle gives zero transmitted resistance. Native material there still evaluates its own shear response.

Stage A directly injects the quartic normal density in the assignment, signed nodal speeds (0, 0.02, −0.01, 0) m/s and a 30000 Pa s/m impedance. Integration in independent Cartesian fault coordinates gives the four moments (0.000666666667, 0.002833333333, −0.001, −0.0005) m²/s, physical area 0.168 m² and power 2 W/m. The horizontal and 45° cases each use the same 8 by 4 mesh, unshifted, translated 0.033 m along the tangent, and translated 0.047 m along the normal. Both ranks contribute physical areas. The line mass is assembled once per replicated curve from the consistent element matrix. Each owned bulk area contributes once to the global moments.

| Inclined unshifted rule | Evaluations | Area (m²) | Power (W/m) |
|---|---:|---:|---:|
| Cartesian, 1 subdivision per axis | 800 | 0.155458 | 1.994118 |
| Cartesian, 2 | 3200 | 0.167193 | 2.001978 |
| Cartesian, 4 | 12800 | 0.168540 | 2.000753 |
| Split on the curve's knots and edges, 1 | 2361 | 0.168000 | 2.000000 |
| Split, 4 | 16694 | 0.168000 | 2.000000 |

The coarse split takes 108 µs on one rank, compared with 28 µs unsplit. With four subdivisions the corresponding times are 651 and 430 µs. Timings include geometry, quadrature, reductions, four-node recovery and the two probes. See the per-run measurements in the CSV. Across all split geometries the checks require 2e−12 m²/s per moment, 2e−11 m/s per speed, 2e−10 W/m power and 2e−13 m² area. The two-point test at signed offsets ±0.025 m gives weights (½, ½) and 150 Pa on both sides. Substituting the vertical projection on the *same* physical band gives 75 and 225 Pa. At four subdivisions the first node then receives 0.000734285 m²/s, recovers +0.00175563 m/s and the power falls to 1.88957 W/m. Adjoint work still balances for that wrong projection.

## Loaded midpoint through Simulator

The fixture derives from the growing material and prescribes the interior curve and its translation. The regular Simulator advances the growing problem, with frozen parcel damage, Krylov corrections and the native constitutive evaluator. A new opt-in contract supplies the material curve, impedance and a callback for the converged candidate. The signed nodal slip accumulates once on acceptance. The regular material history owns the bulk tensors. The underlying Cartesian material storage rule is retained. A single storage section spans the box. No vertical cut chooses an experimental resistance, frame or pressure. Only the signed linear dashpot is implemented. Pressure is constant here, so assembly exports the actual midpoint stations before acceptance as a coordinate probe.

For engineering shear rate r in s⁻¹, point area w in m², and linear shape vector N, the solver builds b = Σ w N r_free and K = Σ w μ N Nᵀ. Here μ = F/(GBh) for native cohesive fraction F. The line solve is (M + ηK)V = b and f = ηV. The same shape gives the local resistance Nᵀf in Pa and the same native returned stress enters Stokes. Differentiation at fixed incoming history includes changes to the free rate and mobility. All four nodes are free. The original weak resistance reactions Mf − ηMV should be zero. The maximum measured magnitude is below 6e−14 Pa m. Physical recovery checks MV against the native signed increments, and the two work evaluations agree to 1.7e−16 J/m over the step. These internal balances pass even in the failing moving solve.

The Cartesian material-frame loads are two tensor-product linear tents H₊ and H₋, each with halfwidth 1/16 m, centred at (0.8125, 0.375) and (1.0625, 0.625) m. Their entire support fits inside the correct material band. Set φ = 0.04(H₊ + H₋), and use r* = 4(H₊ − 0.65 H₋) s⁻¹ to manufacture initial histories only. Independent Cartesian integration splits both tents at their kinks and every projected knot. Orders four and six agree to 1e−17 m²/s absolute plus 1e−13 relative. Solve MV* = ∫ N r* dA, f* = ηV*. With P = diag(−½,½), G = 1 MPa, h = 0.005 s, B = 1/(1+hG/η_bulk), η_bulk = 10⁸ Pa s, τ* = 2500 Pa and dimensionless excess compliance C, initialize

    T_n = 2(τ*/B + G h r*) P
    A_n = [C(τ* − Nᵀf*)/(G B) − h r*] P.

The 45° frame comes directly from the prescribed tangent. Boundaries supply the rigid velocity and intact incoming histories. In the material frame, the bulk stage stress is the constant 2τ*P. The two terms in the knot-cell momentum load cancel even though each is nonzero. The endpoint stress is 4τ*P − T_n and the endpoint engineering recoverable shear is (2B−1)a_n + 2Bh r*. On the native fixed trial, the checker independently recomputes r, both returned histories and a Q2 x-velocity bubble row. Centered difference actions use two perturbations at fixed incoming history; the maximum relative tangent error in the loaded runs is 1.1e−11. The actual nonlinear solver receives neither r* nor prescribed nodal rates.

| Node ID | Reference V (m/s) | Static V (m/s) | Moving V (m/s) | Exact endpoint fields with midpoint curve (m/s) |
|---:|---:|---:|---:|---:|
| 0 | −0.04528471 | −0.04528454 | −0.03809603 | −0.03985229 |
| 1 | +0.09059270 | +0.09059258 | +0.07621270 | +0.07970458 |
| 2 | −0.02903339 | −0.02903333 | −0.00985993 | −0.01302329 |
| 3 | −0.02627290 | −0.02627294 | −0.03531470 | −0.04151550 |

The attached nodal forces are η times these signed values. The independent step work is 0.38457824 J/m. The stationary solve gives 0.38457740 J/m and the translating solve gives 0.29252631 J/m. Raising the static Cartesian integration order from six to ten changes the maximum rate error from 1.71e−7 to 3.11e−7 m/s. Both meet 1e−5 m/s, 1 Pa stress, 0.01 Pa m knot-momentum and 1e−5 J/m work budgets. Unaligned knot integration need not converge monotonically. Both one- and two-rank static and loaded moving cases use one full correction per attempt. The rigid control uses zero, and the rejection control uses two in total. On the 32 by 16 moving input, one rank takes 1.94 s and 519 FGMRES iterations. Two ranks take 1.24 s and 512 iterations. The fine moving solve takes 8.34 s and 1400 iterations on two ranks. Peak RSS per rank is 310672 KiB for the coarse two-rank solve and 555112 KiB for the fine solve. Timings include the observer and CSV output.

## First failure and isolation

The assembled material node 0 is at x = 0.643 m at 5 ms and x = 0.673 m at 10 ms. Its original x is 0.613 m. All four midpoint/endpoint positions, persistent node indices and accepted point attachment coordinates pass independent Cartesian projection. The first discrepant input is already visible before the first mechanical correction. At (0.83629315, 0.37288967) m the incoming φ is 0.0101081, versus 0.0348111 at the material midpoint; incoming resolved stress is 11187.8 Pa versus 19905.7 Pa. The damage centroid moves from 0.9375 to 0.9974981 m while the midpoint equation needs 0.9675 m. At this mesh size the spatial discretization also smooths the tents.

The first audited physical momentum row is the free x bubble in cell `114_0:`, global row 1016 on both rank layouts. At the exact rigid trial it is −4.80336547 Pa m; continuum equilibrium requires zero. Its independently integrated slip contribution is −19.5456 Pa m versus the reference −147.2104 Pa m. Reassembling the row directly from exported native histories reproduces its residual to 2e−11 Pa m. Substituting the analytic midpoint histories on the *identical* native quadrature yields +1.5012e−5 Pa m and a maximum rate error of 5.85e−8 m/s. This substitution is diagnostic only.

As a separate continuum control, shifting exact bulk histories by 0.06 m and shifting only the curve by 0.03 m gives the last column above. This misalignment alone puts 4.33186e−5 m²/s of absolute manufactured shear outside the midpoint band. The exact correctly paired support loses zero. The native solve has 6.42637e−4 m²/s of absolute rate outside on 32 by 16 cells and 1.14148e−4 on 64 by 32. The centroid on the fine grid remains 0.0297191 m ahead of the stage. Peak returned/published stress errors fall from 2561/2085 Pa to 920/890 Pa. The converged Stokes residual is small in each case; the error is present in the physical equation evaluated at the reference state.

| Material arclength (m) | Max native rate error (s⁻¹) | RMS native rate error (s⁻¹) | Max published resolved stress error (Pa) |
|---|---:|---:|---:|
| 0–0.2 | 0.2771 | 0.02060 | 1251 |
| 0.2–0.5 | 0.5220 | 0.08630 | 2085 |
| 0.5–0.8 | 0.4351 | 0.06992 | 1796 |

The separate rigid-translation control has variable damage and recoverable shear but zero manufactured slip. Its peak native slip production is 7.8e−14 s⁻¹, nodal speed is below 1.1e−16 m/s, phase production work is zero, and friction work is 5.6e−31 J/m. Its centroid exposes the same stage mismatch. A discarded and cleanly retried loaded attempt reproduces every accepted CSV byte for byte on two ranks. The unmodified strip mode on the 5 ms growing seed reproduces all eight reference CSV files byte for byte. The full unit suite passes 3,525 assertions in 86 cases. The historical strip failure remains documented in the preceding cohesive history transport report, cell `1_0:`, q0, which received material 0 under mechanics label 1.

**Next review decision.** Define one parcel location for the midpoint quadrature, native phase, incoming tensors and conjugate nodal weights. A candidate is to prepare histories at the midpoint receiver, solve there and transport the recovered endpoint fields over the remaining half-step to their acceptance receivers. This changes the time discretization and needs a separate check of irreversibility, storage, incoming flux, publication and retry. The same input and the exact-midpoint row above discriminate it. Stage C is pending that review.

## Reproduction

Run from the repository root with an existing configured ASPECT release build. The reviewed parent SHA is `97289808cc33cb50ce4b842f1c77ea0132a4277f`. Use a fresh run directory. The replay uses one thread per rank and writes all comparisons before returning a failure for the moving physical reference. The figure plots signed speeds by material arclength and depth-integrated damage used in the moving midpoint rows.

```sh
source build-pressure-velocity/env-bulk.sh
b="$PWD/build-maxwell-curve/release"
p=benchmarks/growing_fault/nodal_friction
d=/tmp/nodal-pilot
cmake -S "$p" -B "$d/plugin" -DAspect_DIR="$b" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=/opt/gcc/12.4.0/bin/g++
cmake --build "$b" -j3
cmake --build "$d/plugin" -j2
"$b/aspect-release" --test
bash "$p/replay.sh" "$b/aspect-release" "$d/plugin/libnodal_pilot.release.so" "$mpi" "$d/final"
python3 -B "$p/plot.py" "$d/final" refactoring/phase-field-fault/results/nodal-friction/comparison.png
```

The baseline and candidate executable SHA-256 values for this replay are `f1d7aa63094874fb2b73c1da587ca12cadb48822143b0ae15b7b77842f651b7d` and `1f7a4f1e80ebc9e33523a8cae2cc42996f4fe4abf53a3fedb2d63c3f34f57b88`. To reproduce the default comparison, point `baseline` at the executable built from the reviewed SHA and use two fresh output directories.

```sh
baseline="$d/baseline"
for variant in default-baseline default-candidate; do
  dir="$d/$variant"
  mkdir "$dir"
  cp benchmarks/growing_fault/growing_seed.prm "$dir/input.prm"
  echo "set Output directory = $dir/output" >> "$dir/input.prm"
  if [ "$variant" = default-baseline ]; then exe="$baseline"; else exe="$b/aspect-release"; fi
  "$exe" "$dir/input.prm" >"$dir/log" 2>&1
done
for f in "$d/default-baseline/output/"*.csv; do cmp "$f" "$d/default-candidate/output/${f##*/}"; done
```

The operator CSV retains all nodes, offsets, subdivisions, timings and rank checks. The coupled CSV contains the as-assembled and exact-midpoint knot row, production and costs. The nodes CSV contains the four signed forces, rates, moments and original reactions per run. The profiles CSV gives each element's area-weighted RMS and maximum errors for native shear rate, recoverable shear, returned and published resolved stress. Coordinates are metres, stress is Pa, and work and power are per out-of-plane metre.

```text
benchmarks/growing_fault/nodal_friction/run.py
benchmarks/growing_fault/nodal_friction/loaded.cc
benchmarks/growing_fault/nodal_friction/check.py
include/aspect/reconstructed_fault/nodal_cohesive_transfer.h
include/aspect/material_model/phase_field_fault/prescribed_cohesive_curve.h
source/simulator/solver/phase_field_fault_assembly.cc
source/material_model/phase_field_fault/strip_material_history.cc
refactoring/phase-field-fault/results/nodal-friction/comparison.png
refactoring/phase-field-fault/results/cohesive-history-transport/README.md
```
