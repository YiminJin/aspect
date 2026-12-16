# Stage 15B · Velocity weakening on stationary elastic cuts

**The ordinary N=16 solver passes at a = 0.0137, 0.010 and 0.009 with b = 0.010.** All 154 trials in five runs, including 15 vetoes and 25 repeated restart trials, satisfy both the original raw screens and the signed residual replay. The long edges dominate the central mesh error. **Physical resolution remains open.** The extra work caused by reducing a from 0.0137 to 0.009 falls from 20.113 to 18.989 to 17.982 J/m on grids 16, 32 and 64 at D/32.

![Locked traction, mesh alignment, final slip and additional work](comparison.png)

**Figure 1.** A and C subtract the uniform 64 solution at the same 41 positions. Both local spaces refine 40 parents of the 32 grid. B averages those locations with equal weights. In D each difference uses two fresh 13D histories on the same mesh and clock, Q8 at 16 and 32, Q4 at 64. Lines connect finite-grid samples. The horizontal axes in B and D count cells per side. Regenerate from the committed tables with

~~~sh
python3 refactoring/phase-field-fault/results/stationary-cut-weakening/figure.py
~~~

## What changed

The public example, inputs, default transported formulation, mechanical solver and tolerances are unchanged. In a fresh copy of the 30° example change only `Direct effect`. The original a>b route retains its domain. The new stationary admission rule for 0<a≤b is **c σ b < (1−F) Dc**, with c = Fw/G from the actual full width, constant sharp fraction and elastic shear modulus. For this example F = 0.197469917, c = 0.9256402345 µm/MPa and 0.64794816 < 0.80253008. The weighted compliance eigenvalue maxima at 16 and 32 are 1.082891 and 1.108845 µm/MPa, below 1.153403. Q8/Q4 and Q10/Q6 shear energies agree within 5.34×10⁻¹⁵ relative in the independent test.

The proof covers a complete straight interior band, fixed Cartesian product grid, plane strain, homogeneous walls, pinned Q2/Q1, uniform elasticity, fixed phase and labels, constant positive compression, signed aging, nonnegative damping and positive representable scales. The uniqueness guarantee concerns the discrete return. The three cases above are the numerical qualification. Other coefficients, transient stability and arbitrary extreme inputs require separate evidence. Transported signed curves still require a>b. Mature R0 retains its own law. No extension to changing b, granite, growth, relaxation, transport or production refinement.

`Simulator::solve_coupled_fault_newton` uses the existing cohesive system. During configuration the formulation selects a resistance route. `read_curve_rsf` keeps the transported restriction. Once `StationaryLayout` has checked geometry and computed F, the history owner checks the strict inequality before stepping or restoring. The stationary assembly integrates the accepted inventory and trial strain and calls `solve_signed_cut` once per cut. The bracket, binary128 return and positive h+cρ guard remain. At fixed parent, Newton uses the total derivative including age. Only acceptance publishes endpoint fields, age, travel, slip and work. ASPECT retains the next proposal and handles retry. See the derivation and exact commands below.

~~~text
refactoring/phase-field-fault/results/stationary-cut-weakening/CONTRACT.md
refactoring/phase-field-fault/results/stationary-cut-weakening/REPRODUCE.md
include/aspect/material_model/rheology/fault_resistance.h
source/material_model/phase_field_fault/cohesive_curve_history.cc
source/material_model/rheology/rate_and_state_friction.cc
source/simulator/solver/stationary_cut_assembly.cc
unit_tests/stationary_cuts.cc
~~~

## Where the spatial error enters

At 4D impose zero slip and eliminate f = BU/c. The positive reaction PB/c in K + PB/c leaves the intact form minus F times the transverse shear variance. The intact solve omits the entire correction. Both use the same body load. On a common 2N integration grid we constrain Q2 and Q1 separately, test polynomial traces, walls and pressure pin, and project the forms. Edge parents cross |r| = 0.0625 m within |s_center| < 0.24 m, excluding corner contact. Interior pairs lie wholly within the band, closest to |r| = 0.0625/3 m in the same window. The tips stay coarse in both local spaces.

| N | Parents each | Free rows, coarse / interior / edges / uniform | Locked RMS gap, MPa | Closed by interior / edges | Locked seconds in row order |
|---:|---:|---|---:|---:|---|
| 32 | 40 | 9026 / 9986 / 9886 / 36482 | .060062 | 0.52% / 95.45% | 1.24 / 1.31 / 1.28 / 8.47 |
| 40 | 50 | 14162 / 15312 / 15242 / 57122 | .048666 | 0.36% / 96.40% | 1.82 / 2.12 / 2.01 / 18.04 |
| 48 | 60 | 20450 / 21750 / 21750 / 82370 | .041270 | 0.10% / 97.43% | 4.55 / 4.73 / 4.91 / 35.84 |

Gap = RMS(coarse − uniform) on |s| ≤ 0.10 m at 5 mm spacing. Closure = 1 − RMS(local − uniform)/gap. The intact gaps are .00880, .00389 and .00161 MPa. The locked difference already appears before rapid slip. Edge refinement also improves intact interpolation. These data localize sensitivity to the interface region without attributing every error to the stiffness jump. Shared fine-grid setup adds 0.52, 0.95 and 1.03 s respectively. Peak process memory reaches 1255 MiB. This diagnostic cannot establish production savings.

The largest Q5 mixed row defect is 4.71×10⁻⁹ µm. At 32 → 64 the independently condensed reaction and variance solves agree within 1.27×10⁻¹⁰ MPa across the probes at Q4 and Q5. The companion's 12 row and mark counts match exactly. Central locked and intact means and +25 mm readings agree within 10⁻⁹ MPa of its printed values. Available uniform Stage 15A profiles and work also pass.

**Aligning faces changes the answer.** A separate Q2/Q1 solve rotates a rigid core, preserving the unit square and placing faces on all four interfaces. A first linear transition inverted a cell at 48 (minimum scaled determinant −0.0693) and was discarded. A cubic transition over radii 0.381–0.5 m keeps the minimum above 0.14. Locked means at 32, 48, 64, 96 are 51.223437, 51.231569, 51.232764, 51.233303 MPa. At 64 increasing the volume order from 8 to 10 changes every probe by ≤4.1×10⁻¹² MPa. The 64 → 96 fitted spread is 0.00368 MPa RMS, 0.00901 maximum, despite only 0.00054 change in mean. At 96 the Cartesian mean is still 0.04139 MPa higher, RMS difference 0.04185. These spreads indicate remaining uncertainty. Neither sequence supplies a continuum error bound.

## Fresh reduced histories

The 1 m square, width 0.125 m, phase 0.25, 95 MPa shear, 70 MPa compression, age profile and load match the public input. D = 0.9765625 ms. The load reaches 90% at 4D and 100% at 8D, holds to 9D and returns to zero at 13D. Each history starts from initial conditions. In the following table Q8 uses 416 intervals of D/32. Final slip and age are at **+25 mm**.

| a | Work at 16 / 32, J/m | Slip at 16 / 32, µm | Age at 16 / 32, s |
|---:|---:|---:|---:|
| .0137 | 3.340542 / 3.134849 | .588863 / .551636 | .371863 / .385790 |
| .0100 | 15.082750 / 14.145137 | 2.797430 / 2.639516 | .044801 / .051712 |
| .0090 | 23.453427 / 22.123754 | 4.191870 / 3.994417 | .014398 / .016589 |

All twelve rounded targets match. Both inversion and the Newton coordinate use the selected a. Direct dense Newton and the cheaper diagonal corrections avoid division by ρ. Across all six trajectories their largest work and reconstructed peak speed differences are 1.47×10⁻⁹ J/m and 8.98×10⁻⁷ µm/s. The largest observed coordinate is 91.46 or less. ±105 evaluates normally. A coordinate of 800 and an underflowing reference scale fail explicitly in the binary64 comparison.

| 32 → 64, Q4 | Coarse | Interior | Edges | Uniform |
|---|---:|---:|---:|---:|
| Strengthening work, J/m | 3.134849 | 3.133858 | 2.940715 | 2.940090 |
| Weakening work, J/m | 22.123754 | 22.118024 | 20.925467 | 20.921938 |
| Weakening slip at −25 mm, µm | 2.56490 | 2.56499 | 2.43459 | 2.43233 |
| Weakening slip at +25 mm, µm | 3.99442 | 3.99234 | 3.83517 | 3.83610 |
| Weakening age at −25 mm, s | .10867 | .10866 | .12318 | .12345 |
| Weakening age at +25 mm, s | .01659 | .01661 | .01870 | .01868 |

At Q5 the strengthening work changes by at most 3.33×10⁻¹¹ J/m, common slip by 1.58×10⁻¹¹ µm and age by 1.75×10⁻¹¹ s. The supplied 40 → 80 control gives 3.059007, 3.058651, 2.900039 and 2.900155 J/m including the archived uniform result. The independent local histories here use 32 → 64. Edges recover 99.68% of the strengthening and 99.71% of the weakening work changes. Interior refinement recovers 0.51% and 0.48%. Across all 41 positions the largest edge versus uniform weakening differences are 0.01258 µm slip, 0.00315 s age and 0.708 J/m² work density.

| N=16, a=.009 | Total J/m | Unloading J/m | Final max slip µm | Midpoint peak µm/s at t/D | Endpoint peak µm/s at t/D |
|---|---:|---:|---:|---:|---:|
| D/16 | 23.428639 | .356249 | 4.188648 | 3171.26 at 7.96875 | 3263.95 at 8 |
| D/32 | 23.453427 | .379291 | 4.192067 | 3217.29 at 7.984375 | 3262.96 at 8 |
| D/64 | 23.459938 | .385366 | 4.192965 | 3240.05 at 7.9921875 | 3262.71 at 8 |

The endpoint rate inverts the instantaneous law at endpoint traction and age. It is a diagnostic. The midpoint rate advances slip. The last work change is 0.006512 J/m (observed order 1.93), with 0.006075 from unloading, about 1.58% of that phase. At coincident times the last maximum common-position changes are 0.000900 µm and 0.000168 s. These fixed-clock results describe resolution separately from the adaptive runs below.

## Ordinary N=16 verification

Each run uses 352 Q8 cuts, 5,184 Q4 native samples, the existing proposal and travel policy and its own observed attempt times. The two-rank cases stop at 9D. Independent dense elimination replays every proposed endpoint, including vetoes, from the accepted parent. No comparison uses a different fixed clock.

| Case | Accepted / vetoed | Work J/m | Corrections / linear calls | Polishes / FGMRES iterations | Wall s | Peak MiB/rank |
|---|---:|---:|---:|---:|---:|---:|
| .0137 direct | 16 / 1 | 3.141041 | 28 / 45 | 21 / 0 | 31.6 | 328 |
| .010 direct | 30 / 5 | 14.880122 | 65 / 100 | 41 / 0 | 62.7 | 311 |
| .009 direct | 43 / 3 | 23.373402 | 83 / 129 | 54 / 0 | 82.5 | 310 |
| .009 two ranks | 28 / 3 | 22.993177 | 59 / 59 | 0 / 3030 | 189.0 | 258 |
| .009 two ranks from 6D | 22 / 3 | 22.993177 | 51 / 51 | 0 / 2606 | 43.1 | 273 |

At most three corrections per trial and zero backtracks. The extra direct calls include continuity projection. Final linear residuals are ≤7.72×10⁻¹³ against 8×10⁻¹³. All vetoes exceeded Δt max|V|/Dc = 0.25. The first weakening veto reached 1.281. Parent hashes, publication and the full restart suffix agree, including the three retries. The first parallel run overlapped serial work. An isolated repeat took 49.8 s with identical 160 physical and diagnostic files and nearly identical total CPU (48.43 versus 48.40 s). Timings include observation and checkpoint I/O.

**Rows and conservation.** Maximum measured midpoint / endpoint norms were 7.48×10⁻¹⁴ / 1.09×10⁻¹³ m with limits 10⁻¹³ / 2×10⁻¹². Reassembled midpoint rows differed by ≤1.65×10⁻¹⁸ m. Section residuals stayed below 8×10⁻¹² µm in independent elimination. Native local rates agreed within 8.32×10⁻³² s⁻¹. Area versus line work used ≤2.33×10⁻⁸ of the unchanged gate. Dropping a segment breaks the gate in every run. The maximum energy imbalance was 1.53×10⁻⁷ J/m against 10⁻⁵, leaving ≤9.47×10⁻¹¹ after pairing with the signed rows.

**Two distinct screens.** The raw trajectory solves the ideal mixed equations. Separately the Stage 13B replay applies the signed free residual through the independent K inverse, including old continuity in the absolute midpoint. The endpoint shift is twice the midpoint shift minus the old shift. This predicts storage without using measured storage as input.

| Max absolute error over all trials | Raw | Signed replay | Limit |
|---|---:|---:|---:|
| Midpoint / endpoint pressure, Pa | .0103 / .0152 | .000320 / .000321 | 1 |
| Midpoint / endpoint traction, Pa | .0112 / .0227 | .0000250 / .0000251 | 1 |
| Slip, m | 2.34e−15 | 4.96e−17 | 1e−12 |
| Age, s | 9.96e−10 | 2.01e−12 | 1e−7 |
| Slip rate, m/s | 7.24e−12 | 8.90e−14 | 1e−6 |
| Work, J/m | 4.57e−9 | 7.94e−11 | 1e−6 |
| Storage, J/m | 5.62e−7 | 2.80e−10 | 1e−6 |

**Tangent and controls.** At the first step out of 8D the two-rank centered sweep from 10⁻² to 10⁻⁷ reached relative errors 2.15×10⁻¹¹ full and 3.43×10⁻⁹ cross-rank. Suppressing age differentiation bottoms out at 7.75×10⁻⁶ and 2.78×10⁻³. There were 96 split cuts. On 1,065 receiving rows the bulk action vanishes and the full action norm is 1.68×10⁻⁶ m. The independent action agrees within 3.32×10⁻¹⁵ relative. Scalar tests use 100-digit bisection and independent differentiation at rest, tiny speeds, both signs, age 10⁸ s and beyond the travel budget, including negative aged slopes. An unrepresentable scale fails explicitly.

All 3,592 assertions in 89 cases pass. The original executable rejects weakening. The new one rejects 86,700,000.867 Pa (10⁻⁸ relative above threshold), 0.16 m full width, a=0 and both a≤b transported cases before stepping. The 87 strengthening audit files and all 8 mature R0 pressure and 12 transported control CSVs match the original executable byte for byte.

**Failure accounting.** No new solver or comparison failure. The invalid preliminary fitted mesh was caught before use. The two Stage 15A raw storage failures at cap 0.10 remain recorded across 17 accepted endpoints. The signed propagation there left ≤4.08×10⁻¹⁰ J/m. Those clocks and the older Stage 14 regression failures were outside this rerun. Retain all thresholds. The next scientific decision is how to qualify spatial accuracy through the transient, including the sharp interface and unloading.
