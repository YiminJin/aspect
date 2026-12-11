# Where the translating stress and knot-force differences enter

**MPI stress.** The first over-budget differences are in full-tensor constitutive recovery on upstream rock. With identical recovered inputs, the production outgoing DG operator returns identical coefficients on both partitions. The original endpoint still fails the MPI gate.

**Knot force.** Exact translation of the initial discrete histories gives −12.601478 Pa m. Production arrival gives −12.868004 Pa m. The change between those evaluations accounts for 99.33% of the signed slip-force error. The 2% gate still fails.

## A. Full Cartesian stress, 5 ms to 10 ms

One thread per MPI rank, one instrumented 128 × 64 step per layout, and one additional whole-mesh outgoing operator call inside each step. The instrumented ordinary endpoint reproduces the archived point values on each layout. The original comparison uses $10^{-8}$ Pa absolute plus $3\times10^{-11}$ relative tolerance. All differences below are **two ranks minus one**. Comparison keys are owned cell, local quadrature or basis index and component. The checker verifies the physical coordinates and rejects duplicate keys.

| Stage at the maximum-difference receivers | xy, cell 4 q23, one / two (Pa) | Δxy (nPa) | zz, cell 4 q12, one / two (Pa) | Δzz (nPa) |
|---|---:|---:|---:|---:|
| Incoming to mechanics | 0 / 0 | 0 | 0 / 0 | 0 |
| Constitutive recovery | 6.61662253e−5 / 6.61675047e−5 | +1.279 | 2.00837998e−5 / 2.00873239e−5 | +3.524 |
| Recovered DG evaluated at q | 6.61651247e−5 / 6.61680697e−5 | +2.945 | 2.00836603e−5 / 2.00867680e−5 | +3.108 |
| Ordinary published sample | 3.95186499e−5 / 3.95639771e−5 | **+45.327** | 4.28085477e−5 / 4.28277554e−5 | **+19.208** |
| Common-input outgoing replay | 3.95186499e−5 / 3.95186499e−5 | 0 | 4.28085477e−5 / 4.28085477e−5 | 0 |

At cell 1 q24 xy and q30 zz, the first violations in archived ordering, the corresponding recovery / projected / endpoint differences are −0.837 / +0.346 / **−10.933** and +1.228 / +3.613 / **+10.707** nPa. All four tracked receivers cross the allowance at publication. Their donors tell a different part of the story. In cell 0 at q23 xy and q12 zz the native recovery already differs by **+59.358** and **+28.340** nPa. Evaluating the recovered DG polynomial at the exact departures of the cell 4 receivers gives +60.300 and +28.362 nPa. This explains how a larger discrepancy reaches a receiver where the local recovery difference was small. The cell 1 q24 characteristic crosses the inlet; its prescribed xy difference is zero, while the numerical update uses interior traces as well.

| Owned samples over tolerance | Incoming | Native recovery | Recovered DG at q | Ordinary publication | Common-input publication samples |
|---|---:|---:|---:|---:|---:|
| xy | 0 | 62 | 66 | **63** | 0 |
| zz | 0 | 28 | 23 | **19** | 0 |

All xx and yy sample comparisons pass their component-relative budgets. The coarse archived endpoint independently gives 30 xy and 6 zz violations, with maxima of 25.946 and 11.418 nPa.

**Actual path.** The mature observer connects to `FaultStokesCoupling::post_stress_recovery`. On this cohesive path, `FaultStageSystem::assemble_stage(candidate_recovery)` constructs the native endpoint. `LoadedNodalFault::stage_curve_endpoint` caches it, and its acceptance observer writes the scalar $(yy-xx)/2$. The diagnostic observes the Cartesian tensor at construction. `PhaseFieldFault::stage_transported_endpoint` calls `CohesiveCurveHistory::transport_history_leg`, which projects xx, yy and xy to DGQ2. `Transport::advect_stress` packs these with the three projected mobile-strain coefficients per basis function and calls `advance`. It exchanges owned traces at every SSPRK3 stage. The returned stress map supplies both `transported_native_history` and `write_fault_stress_fields`. The stored endpoint stress coefficients agree exactly with this map. Native sampling restores $zz=-(xx+yy)$. `GrowingFaultHistory` exports the accepted coefficients and points.

**Replay control.** Both partitions reloaded the one-rank map by physical cell and local basis index. All six packed inputs agreed exactly, as did mesh coordinates and the complete old Q2 velocity field. The outgoing operator uses accepted velocity $(6,0)$ m/s, with zero polynomial gradient, and the divergence term in its volume action. This branch applies no outgoing spin rotation. The normal boundary callbacks used the original stage times from 5 to 10 ms over 20 SSPRK3 substeps. Every inlet query agreed by boundary, coordinates, stage time and value, with stress $(−2500.125,2500.125,0)$ Pa and zero mobile strain. The one-rank replay reproduced its ordinary output exactly. The common one- and two-rank results then agreed on **every stress and companion coefficient**.

**Recovery attribution.** Incoming Cartesian stress is identical on the whole mesh. At 45°, the slip plane has zero xy and zz components to working precision. With $E=h\,\mathrm{dev}\,\mathrm{sym}\nabla u$ as actually accumulated by mechanics, the Maxwell endpoint difference in those components is $(2B-1)\Delta\tau_{in}+4BG\Delta E$. This predicts the observed native differences to **4.96e−15 Pa in xy and 8.84e−15 Pa in zz** over the whole mesh. The converged Q2 velocity DoFs differ by at most 2.05e−14 m/s per component. Independently differentiating those published velocity differences predicts the native stress differences to 7.04 nPa in xy and 7.70 nPa in zz. That last comparison includes rounding from storing $u=(hu)/h$ and evaluating gradients of a field with a 6 m/s rigid part.

**Recommended action.** Replay mechanics recovery on the saved stage displacements with the rigid translation removed before gradient accumulation. Compare with the original accumulation on each layout to separate sensitivity to the solved velocity from floating-point evaluation of its gradient. The outgoing replay already isolates the discrepancy upstream of DG advection.

## B. Slip force before the first Newton correction

The 5 ms test is the physical x-momentum Q2 bubble in cell `1830_0:`, row 15032 on both layouts. The analytic force uses a cell integral split at spline breaks. Each receiver calculation independently solves all four signed nodal friction equations across the entire support, using the same incoming interpolated ages, 3,000 Pa compression, translated geometry, quadrature areas and physical test gradient. P uses measured arrivals, D exactly translates the discrete parent, and A uses the continuum departure fields.

| Contribution (Pa m) | P | D | A | Analytic target | P−D | D−A | A−target | P−target |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Slip | −12.868004 | −12.601478 | −12.599682 | −12.599679 | **−0.266526** | −0.00179548 | −0.000003728 | −0.268325 |
| Maxwell | +12.816914 | +12.599679 | +12.599679 | +12.599679 | **+0.217235** | +3.6e−15 | +1.4e−13 | +0.217235 |
| Sum | −0.051090 | −0.00179921 | −0.000003728 | 0 | −0.04929093 | −0.00179548 | −0.000003728 | −0.051090 |

The three signed differences close to within 2e−14 Pa m, and both layouts give identical tables. D and A are inside the 0.251993573 Pa m allowance. In P only slip exceeds it. On the coarse archive the same P/A checks give slip −17.653733 / −17.036217 Pa m against −17.036185 Pa m on both ranks.

**Discrete translation.** ASPECT interpolates the initial functions on the selected FE components. Stress uses nodal DGQ2. Damage converts its generalized support values to Bernstein coefficients. The pilot initializes recoverable strain at native points using the actual initial phase. At incoming-leg entry the captured stress and phase coefficients match the accepted field coefficients exactly. The entry limiter made zero change. `project_mobile_strain` projects $A/F(\phi)$ to DGQ2, where $F=C/(1+C)$, and retains a native six-by-six Gauss remainder. D evaluates the nodal stress and mobile strain, Bernstein damage and tensor-product Gauss remainder in the physical donor cell at $(x-0.030,y)$. It multiplies the translated mobile strain plus remainder by $F$ of the translated damage. Outside the domain the crossing clock is $0.005-x/6$ s and the prescribed histories are constant. The half-open Cartesian lookup assigns an interior face tie to the higher-index cell. No departure is tied.

At zero shift, maximum discrepancies against the actual native parent were 4.86e−17 in damage, 2.73e−11 Pa in resolved stress and 3.65e−17 in engineering strain. Reversing the shift raised stress RMS against P from 1.169 to 781.805 Pa and damage RMS from 4.07e−6 to 1.85e−3. Applying the secondary receiving conjugate limiter to D changes its slip force by only −1.15e−12 Pa m. P−D includes receiving-space approximation, integration, limiting and reconstruction. This comparison alone does not distinguish those operations.

| Physical point in the knot cell | P−D stress (Pa) | P−D damage | P−D strain | Local force observation (Pa m) |
|---|---:|---:|---:|---|
| q27 | +6.547 | +1.306e−5 | −2.071e−5 | Largest absolute P contributions, −12.9761 slip and +17.0757 Maxwell |
| q9 | −17.036 | −3.398e−5 | +2.480e−5 | Largest slip P−D, −0.0344830 |
| q3 | −25.578 | −5.102e−5 | +2.838e−5 | Largest Maxwell P−D, +0.0281729 |
| q26 | +4.759 | +9.500e−6 | −1.015e−5 | Largest slip D−A, +0.0028364. Local D−A strain is +3.360e−6 |

**Recommended action.** Project the exactly translated discrete parent onto the receiving FE spaces and compare its coefficients with production immediately before and after the receiving limiter and native reconstruction. This would separate receiving projection error from evolution and reconstruction error at the quadrature points that dominate the slip load.

## Reproducibility

Solver `35485d77cdcdc47643a2fa0cc943e299a0de0260`, checker `6bee928a9bd80b66c1b3497af4fdb1965b48877f`, archived run report `2b54ea6f62f210e069bfe8512d30439745ceca41`. The tested checkout was `991bf753766095e1e0dab0be9c2b44df95b1f0d1` and the diagnostic revision is `1b06a49d5c9ec115cca759837bb35e1679073964`. The script builds separate instrumented translation units against the local Release build. The traced executable SHA-256 is `c221f7f849dab1ff8410b9b517c516e7a38f7be0ad6117f639ac15c6d707716e`. Both fine layouts accepted the original single 10 ms interval with 137 / 110 Krylov iterations. The stationary signed-RSF baseline is retained from the existing verification.

Run from the worktree root with the matched pilot, a fresh output directory, and the tested Release SDK. Replay checks A before B.

```bash
source /tmp/rsf128-build/env
export SDK=$PWD/build-maxwell-curve/release
export OUT=$PWD/build-maxwell-curve/trace-mpi-stress-repeat
bash refactoring/phase-field-fault/results/trace-mpi-stress-and-knot-force/replay.sh
```

The figure shows the original two-minus-one xy stresses at recovery and publication near the inlet, with cell 4 q23 circled. The right panel shows each native quadrature point’s signed P−D slip contribution in the knot cell. The CSV tables give both absolute entries and signed differences, including sub-tolerance values. Raw binary and round-trip-safe CSV inputs from this execution are retained locally.

```text
refactoring/phase-field-fault/results/trace-mpi-stress-and-knot-force/trace.png
refactoring/phase-field-fault/results/trace-mpi-stress-and-knot-force/receivers.csv
refactoring/phase-field-fault/results/trace-mpi-stress-and-knot-force/coefficients.csv
refactoring/phase-field-fault/results/trace-mpi-stress-and-knot-force/kinematics.csv
refactoring/phase-field-fault/results/trace-mpi-stress-and-knot-force/upstream.csv
refactoring/phase-field-fault/results/trace-mpi-stress-and-knot-force/fine1-forces.csv
refactoring/phase-field-fault/results/trace-mpi-stress-and-knot-force/fine1-knot-points.csv
build-maxwell-curve/trace-mpi-stress
```
