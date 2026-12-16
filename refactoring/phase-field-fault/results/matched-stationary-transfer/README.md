# Stage 15E · Transferring a solved section to stationary cuts

**Accept the matched invariant Q2 transfer for frozen mechanics.** It preserves both phase states and the native history through initialization, a signed hold, slip-controlled unload and reload, and repartitioned restart. The same conclusion holds on the coarse grid when the donor and receiver use the same rule. Reject the absolute Q2 conversion of the uniform-stress donor. It satisfies mechanical equilibrium and violates the original phase equations.

The next experiment can use this reference and the shared point and station operations to test spatially nonuniform frozen sliding. **The first unverified link is embedding this reference in the two-dimensional fitted cut assembly.** That requires consistent native stresses, a balanced bulk load, physical station measures and displacement compatibility along strike. The ordinary ASPECT provider still supplies an interior sharp band with uniform prestress. The invariant section has no ends. Substituting that rectangle and its walls would change the equations. There is no new geometry selection, input reader, damage advance or weakening policy.

![Matched phase and fraction, original phase rows, sensitivity to conversion and signed perturbation](transfer.png)

**Figure 1.** At 64 cells per ℓ, A shows the Q8 reference over the full half-metre slab. B shows the original free rows after enforcing absolute Q2 compatibility on the uniform donor. Both face traces are plotted at the same physical position. C compares the magnitude of the most negative interior row with the 10⁻¹⁰ J/m² threshold. The Q4 point uses the Q8 phase with mechanics rebalanced. D separates cumulative travel and signed slip as the wall motion reverses. Markers are endpoints, lines connect them.

~~~sh
python3 refactoring/phase-field-fault/results/matched-stationary-transfer/figure.py
~~~

## 1. What was transferred

The native loading path starts from virgin rock and ends at U = 48.44761593 µm. The two fine Q8 inputs come from the 15D archives. We regenerated the 8 cells/ℓ Q8 states and both Q4 paths with the 15D obstacle solve from the first of 32 load increments. Rebalancing mechanics at fixed D was reserved for the controls. The previous phase is the actual penultimate obstacle. The coefficient and sample order, weak forms, units, signs and update are in the discrete contract.

For the fine Q8 donor there are 512 cells, 1,536 independent Bernstein entries and 4,096 native points, including 2,144 intact points. The transfer retains t, A, signed and absolute shear, both traces, the previous obstacle and the rule. It evaluates the mobile fraction at native phase. At intact points A and both shear increments are zero, storage is zero and the phase drive remains finite. The elastic history carries no friction clock. Assign θ=1 s, zero resistance and zero prior rate, with signed slip and travel initialized to U and ∑|δU|. Displacements and mechanical energy changes start at zero relative to the incoming section.

| Fine Q8 quantity | Measured value |
|---|---:|
| Reaction T | 57.019729698 MPa |
| Virgin wall offset Δ = U + LT/G | 1.117567548 mm |
| Bulk and spring energy | 30480.46476431 and 1381.23498234 J/m² |
| Stress variance contribution ∫(t−T)²/(2G) dr | 8.87507 × 10⁻⁸ J/m² |
| Spring + variance − TU/2 | −4.97 × 10⁻¹⁴ J/m² |
| Bulk + spring − TΔ/2 | −8.81 × 10⁻¹³ J/m² |
| Maximum affine strain residual | 7.75 × 10⁻²⁰ |
| Normal compliance c, fixed-wall S, upper bound ∫H/G dr | 0.727622226, 0.812830330, 0.849664076 µm/MPa |
| Weakening demand σb∫H/G dr / Dc | 0.594764853 |

The independent calculation assembled the global Q2 displacement matrix on shared nodes. Its fine Q8 initial maximum stress and shear differences from the donor were 1.12 × 10⁻⁸ Pa and 6.05 × 10⁻²⁰. Both wall and spring work checks need the intact flanks and the variance. Doubling prescribed compression failed the sufficient bound as expected. Failure of this bound alone does not prove nonuniqueness.

## 2. Which phase rows decide admission

Each row is evaluated **before** imposing equal bounds. Only the first and last entries are prescribed. The table uses the actual binary128 C++ representation. The scaling denominator is 1250/N J/m². The last column counts interior rows below −10⁻¹⁰ with current phase as lower obstacle. The previous-obstacle check also requires the free rows to vanish.

| History or perturbation | N | min R, J/m² | min scaled R | Below threshold |
|---|---:|---:|---:|---:|
| Matched Q8 | 64 | −2.359 × 10⁻¹² | −1.208 × 10⁻¹³ | 0 |
| Matched Q4 | 64 | −2.361 × 10⁻¹² | −1.209 × 10⁻¹³ | 0 |
| Matched Q8 | 8 | −1.570 × 10⁻¹¹ | −1.005 × 10⁻¹³ | 0 |
| Matched Q4 | 8 | −1.567 × 10⁻¹¹ | −1.003 × 10⁻¹³ | 0 |
| Uniform → absolute Q2, Q8 | 64 | −9.475836 × 10⁻⁵ | −4.852 × 10⁻⁶ | 310 |
| Uniform → absolute Q2, Q8 | 8 | −0.047803 | −3.059 × 10⁻⁴ | 38 |
| Round phase alone to double | 64 | −1.132 × 10⁻⁹ | −5.796 × 10⁻¹¹ | 124 |
| Q8 phase, Q4 mechanics | 64 | −2.331 × 10⁻¹² | −1.194 × 10⁻¹³ | 0 |
| Q8 phase, Q4 mechanics | 8 | −1.860 × 10⁻⁸ | −1.191 × 10⁻¹⁰ | 44 |

**Incompatible conversion.** The original uniform-stress state has a 3.058 × 10⁻⁸ non-affine strain remainder. Rebalancing at the same U, D changes T by just +0.004314 Pa. The new free momentum defect divided by G is 9.81 × 10⁻²² and integrated inventory is −1.15 × 10⁻²⁵ m. With the actual previous obstacle the first failed row is **404**, a free right trace at +4.041 × 10⁻⁶ J/m². With D as the obstacle the first negative violation is **406**, a middle coefficient at −8.728 × 10⁻⁶ J/m². The two center rows 767 and 768 give −9.475836 × 10⁻⁵. This explains the first diagnostic run, which expected 406 for both tests. Only that expectation changed. Both mechanical rebalancing and the raw non-affine input are rejected by the matched transfer. No phase repair was made.

**Precision.** In the original extended-precision assembly the minimum on the Q8 archive was −5.162 × 10⁻¹² J/m². Decoding the same coefficients at 113 bits and integrating the gradient product from endpoint derivatives in 192-bit MPFR agreed with C++ to 8.2 × 10⁻³⁰ J/m² across all cases. The C++ pre-transfer and checkpoint rows agree exactly in the recorded comparison. The original and C++ physical minima need not coincide bitwise.

Rounding only D to double changes a face jump by up to 2.66036 × 10⁻¹⁷. Multiplication by 2Kfℓ²·90/δ = 43,200,000 J/m² predicts a peak of 1.14928 × 10⁻⁹ J/m². The observed maximum change is 1.14126 × 10⁻⁹. Removing that prediction leaves at most 2.43 × 10⁻¹¹. The original diagnostic counted 125 violations with minimum −1.13464 × 10⁻⁹. Row 954 alone changes classification, from −1.00224 × 10⁻¹⁰ to −9.90454 × 10⁻¹¹. Its surface component shifts by +1.18006 × 10⁻¹² and drive by +1.52 × 10⁻¹⁵ J/m². The 15D difference-form surface operator agrees with the C++ unloaded rows within 5.43 × 10⁻¹⁵ for this control. Treat the count as 124–125. Both representations reject rounded phase even though the projected tolerance alone would pass.

**Quadrature.** Reintegrating fixed Q8 phase with Q4 and rebalancing mechanics produces a detectable defect on the coarse grid. The fine-grid defect lies inside the research thresholds. The checkpoint identity rejects the changed rule even there. The matched Q4 runs use their own previous obstacle and native samples.

## 3. What happens after freezing

For proportional frictionless reload the independent prediction uses the first interior crossing of R(0)−λ²[R(0)−R(1)] at zero and at −10⁻¹⁰ J/m². Positive advances in the data mean earlier onset. For the converted Q8 state at N=64, onset advances **0.06296165 nm in U**, or 1.45237 nm of wall offset. At N=8 it advances 3.97561 nm in U. For matched Q8 at 64 the apparent raw sign crossing is only 2.16–3.79 × 10⁻⁹ nm early across the two assemblies. The threshold crossing lies 6.32–6.51 × 10⁻⁸ nm above the maximum. These are arithmetic sensitivity estimates. A physical onset shift that small is unresolved.

With U prescribed and the top wall free, the fine Q8 minimum row at 0.9, 1 and 1.000001 times U is respectively +1.670108, −2.359 × 10⁻¹² and −7.29145 × 10⁻⁵ J/m². At the last point 728 rows favor further damage. Freezing suppresses that growth. The actual continuation from below reproduces the old state at the prior maximum. The direct mechanical test brackets a resolvable sign violation between U and U + 0.0484476 nm.

**Signed hold and reversal.** Four quarter-second steps at the original walls aged θ from 1 to 2 s. Across both grids and orders the largest hold stress change was 3.98 × 10⁻⁹ Pa, integrated absolute shear difference 6.02 × 10⁻²¹ m and energy change 5.24 × 10⁻²⁰ J/m². Cumulative dissipation stayed below 2.2 × 10⁻⁶⁵ J/m². The separate signed control then applies full top motions +1.93 and −5.79 mm, with positive compression fixed. This is a frozen response test with a large reversal. It sets no criterion for accepting a growing fault.

| Time, s | V at midpoint, µm/s | f at midpoint, MPa | Endpoint age, s | Slip, µm | Travel, µm | Total friction work, J/m² |
|---|---:|---:|---:|---:|---:|---:|
| 1.00 | ≈0 | ≈0 | 2 | 48.447616 | 48.447616 | ≈0 |
| 1.25 | 0.08317336 | 51.453876 | 2.206261 | 48.468409 | 48.468409 | 1.069898 |
| 1.50 | −0.07819257 | −51.480223 | 2.411124 | 48.448861 | 48.487957 | 2.076241 |

The independent global solve eliminates free Q2 nodes and bisects velocity in MPFR. On both grids and rules, the largest absolute differences were 1.43 × 10⁻⁷ Pa for native stress, 4.33 × 10⁻¹⁹ for recoverable shear, 7.69 × 10⁻⁹ Pa for resistance and 9.53 × 10⁻²² m/s for rate. Maximum normalized midpoint and endpoint momentum defects were 6.83 × 10⁻²² and 3.15 × 10⁻²¹. The largest wall-work defect was 2.09 × 10⁻¹¹ J/m². Wide area minus line work stayed below 8.1 × 10⁻³⁰ J/m². An independent reconstruction from printed endpoints gave 1.85 × 10⁻¹⁷ or less.

For the positive fine Q8 step, centered force derivative errors fell from 1.70 × 10⁻⁶ to 1.70 × 10⁻¹⁰ to 1.70 × 10⁻¹⁴ at displacement perturbations 10⁻⁸, 10⁻¹⁰, 10⁻¹² m. The final relative mechanical row error was 8.01 × 10⁻¹⁶. Replacing only c with 0.9256402345 µm/MPa at the converged drive changed the two signed forces by −10.996 and +11.002 MPa. This control detects an error that a zero-rate hold cannot.

**Restart.** One and two ranks contributed owned points. Serial archives were rebound on alternating cell owners after initialization, forward sliding and elastic unloading. Every restored archive reserialized identically before continuing. The largest two-rank continuation difference from serial in native stress was 1.56 × 10⁻²⁵ Pa. Altering the accepted center trace by 10⁻²², the previous trace, the origin or the integration identity rejected the checkpoint. A discarded finite trial and a rejected conversion preserved the parent bytes. These tests cover same-architecture binary128 archives.

## 4. Production regression and code map

The ordinary sharp 30° example retained 352 cuts and 5,184 fitted native points. ASPECT Release passed 3,592 assertions in 89 test cases. Both binaries validated the ordinary input and the separate output control. The accepted step table, two-rank continuation table and seven first-interval exports matched byte for byte. The candidate also read the original sharp checkpoint and reproduced its two-rank suffix exactly. The sharp input still rejects zero band phase, an exterior band, a weakening band failing the width bound and zero direct effect.

| Sharp run | Accepted / repeated | Accepted corrections / factorizations | Max midpoint / endpoint residual, m | Final work, J/m | Wall time, s |
|---|---:|---:|---:|---:|---:|
| Reviewed, one rank | 16 / 1 | 26 / 45 | 7.48 × 10⁻¹⁴ / 1.09 × 10⁻¹³ | 3.141040751320339 | 22.05 |
| Candidate, one rank | 16 / 1 | 26 / 45 | same | same | 21.64 |
| Reviewed, one → two | 8 / 1 | 13 / 24 | 7.48 × 10⁻¹⁴ / 1.09 × 10⁻¹³ | 3.141040751320378 | 12.76 |
| Candidate, one → two | 8 / 1 | 13 / 24 | same | same | 12.22 |
| Original checkpoint → candidate on two | 8 / 1 | 13 / 24 | same | same | 12.04 |

The continuation begins before the repeated step, so the suffix includes the same repeat. Factoring counts include attempts. Full-run maximum energy and work defects were 1.53 × 10⁻⁷ and 6.41 × 10⁻³¹ J/m. One run per configuration is a regression cost check. The linked series including host startup, file diagnostics and repeated archive operations took 1.65 s on one rank and 2.62 s on two. It is too small to measure parallel scaling.

**Start here.** StationarySection::initialize checks an in-memory, straight invariant section and hands back only owned StationaryState cells. The immutable reference contains physical coordinates through the origin, width and rule. Its signature stores those data, both phase states, initial stresses, native history and material parameters. Rebinding requires the original reference. The driver is currently the sole caller of this specialized initialization. It needs wide phase differences on a normal interval with two traces. The general ASPECT fracture rows act on distributed double fields and the ordinary cartesian stationary provider supplies a sharp scalar phase. Neither interface alone can reconstruct these data.

~~~text
include/aspect/material_model/phase_field_fault/stationary_section.h
source/material_model/phase_field_fault/stationary_section.cc
refactoring/phase-field-fault/results/matched-stationary-transfer/probe.cc
~~~

**Shared path.** The ordinary route starts at Simulator::solve_coupled_fault_newton and GrowingFault::advance_step. CohesiveCurveHistory::initialize_native_history builds StationaryLayout from StationaryBand. The sharp provider retains its existing uniform bulk load, conservative cell means, geometry checks and exact width bound. The solver caches mapped test gradients and dr. CohesiveFaultSystem::assemble_stationary integrates native contributions, assembles the bordered residual and tangent, then recovers endpoint equilibrium. ASPECT still owns retries, staging and acceptance. No released ASPECT core, transported formulation or mature solver was changed.

The common state, point reference, station endpoint, moment accumulation and reduction, signed solve, local return, intact storage, spring check and archive are exercised by both routes. The signed solve still uses the same age law at the physical midpoint. The linked driver supplies its own Q2 displacement equations and elastic slip control. It does not run the 2D stationary Newton system with a varying profile. In ASPECT the phase and stress means are for inspection. Point output reads phase from the native reference. The old sharp archive signature and four-component native records retain their layout.

~~~text
include/aspect/material_model/phase_field_fault/stationary_cut_history.h
source/material_model/phase_field_fault/stationary_cut_history.cc
source/material_model/phase_field_fault/cohesive_curve_history.cc
source/material_model/rheology/rate_and_state_friction.cc
source/simulator/solver_schemes.cc
source/simulator/solver/growing_fault_step.cc
source/simulator/solver/phase_field_fault_assembly.cc
source/simulator/solver/stationary_cut_assembly.cc
source/postprocess/growing_fault_history.cc
benchmarks/growing_fault/stationary_cuts/stationary.prm
~~~

**Reproduce and inspect.** Use the full command below or the shorter replay in the verification record. A fresh replay reproduced all ten CSV tables and the figure byte for byte.

~~~sh
bash refactoring/phase-field-fault/results/matched-stationary-transfer/verify.sh
~~~

~~~text
refactoring/phase-field-fault/results/matched-stationary-transfer/CONTRACT.md
refactoring/phase-field-fault/results/matched-stationary-transfer/REPRODUCE.md
refactoring/phase-field-fault/results/matched-stationary-transfer/fixtures.py
refactoring/phase-field-fault/results/matched-stationary-transfer/wall_solution.py
refactoring/phase-field-fault/results/matched-stationary-transfer/rows.py
refactoring/phase-field-fault/results/matched-stationary-transfer/check.py
refactoring/phase-field-fault/results/matched-stationary-transfer/compare_sharp.py
~~~
