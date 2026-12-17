# 16D · Damage feedback during a fixed-force hold

| Elapsed (µs) | Coupled V (mm/s) | Frozen V (mm/s) | Coupled Δd | Frozen Δd | Coupled interval mean (mm/s) | Frozen interval mean (mm/s) |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 33.51501 | 33.51501 | 0 | 0 | — | — |
| 3.81470 | 36.56298 | 31.46461 | .00047833 | 0 | 35.01097 | 32.47652 |
| 7.62939 | 40.10038 | 29.63107 | .00099671 | 0 | 38.29768 | 30.53641 |
| 11.44409 | 44.24394 | 27.98330 | .00156170 | 0 | 42.13048 | 28.79730 |
| 15.25879 | 49.14795 | 26.49570 | .00218146 | 0 | 46.64425 | 27.23091 |

**The reversal of acceleration is reproducible for velocity weakening over D/64.** The table uses the private C++ replay on 16 × 64 with four equal steps. Speeds are positive, so the signed rate and magnitude coincide. The initial leader, station 64 at $x=.50124094198$ m, remains a speed maximum on both paths. Δd is sampled at the first positive normal point $r=.00054243628$ m. Interval means come from signed midpoint slip increments divided by duration. They confirm the endpoint inverse throughout the hold. Neither path turns over at the sampled times. Slip direction never reverses there.

| Law, grid, incoming history | Hold steps | Coupled ΔV | Frozen ΔV | Difference | Coupled first → last quarter mean | Frozen first → last quarter mean |
|---|---:|---:|---:|---:|---|---|
| Weak 8 × 32 R1 | 4 | +18.17601 | −7.14834 | 25.32435 | 34.720 → 48.437 | 32.237 → 26.897 |
| Weak 8 × 32 R1 | 16 | +18.17341 | −7.14725 | 25.32066 | 34.770 → 48.414 | 32.230 → 26.894 |
| Weak 8 × 32 R1 | 32 | +18.17311 | −7.14720 | 25.32030 | 34.772 → 48.412 | 32.230 → 26.894 |
| Weak 8 × 32 R4 | 16 | +18.14609 | −7.13926 | 25.28535 | 34.746 → 48.369 | 32.209 → 26.879 |
| Weak 16 × 64 R1 | 4 | +15.63294 | −7.01931 | 22.65224 | 35.011 → 46.644 | 32.477 → 27.231 |
| Weak 16 × 64 R1 | 8 | +15.62725 | −7.01861 | 22.64586 | 35.004 → 46.625 | 32.472 → 27.229 |
| Strong 8 × 32 R1 | 16 | +.22166 | −.12459 | .34625 | 4.568 → 4.734 | 4.525 → 4.432 |

The second table is the independent mixed reference in mm/s at each fork's original leader. At four fine steps the maximum C++ versus reference rate difference is $5.07\times10^{-9}$ mm/s across all stations and stages, $2.45\times10^{-9}$ mm/s at the listed leader endpoints. Both methods use their own 16C states. Only the clock passes from the reference to C++.

## The fork and uncertainty

A new ASPECT process read the native 16C checkpoint at $q_*=3.9446131996908713$. Both C++ branches load the **same** endpoint at 1.0000004607 Dc. The independent branches share their corresponding mixed endpoint. The earlier phase-frozen control from 3.5D has no role here. The Q8 body force vector is held at $\beta=.88753796993$ of peak for both stages through $q=3.9602381996908713$. The wall increments remain zero. The clock in the first table is shifted for display only. Phase is fixed by equality on one branch. The other enforces $d_n\le d_m\le d_e$ with every admissible coefficient eligible. Both retain signed A, aging, local L, endpoint M and the same original time origin.

| Sensitivity in ΔV (mm/s), absolute differences | Coupled | Frozen |
|---|---:|---:|
| Fine reference, 4 → 8 steps | .00569 | .00070 |
| Coarse reference, 16 → 32 steps | .00030 | .000055 |
| Coarse incoming R1 → R4, 16 steps | .02731 | .00799 |
| Coarse 32 → fine 8, R1 at each leader | 2.546 | .129 |
| Same comparison at x = .51270834516 m | 1.406 | .170 |
| Fine 8, linear versus degree-seven station interpolation at that x | .00295 | .04572 |

Refining the coarse incoming history moves the switch from 3.95250917D to 3.95247527D and changes the initial rate from 33.30433 to 33.28184 mm/s. The fine switch is based on R1. Its R4 ramp time is 39.13 ns earlier, with initial speed lower by .02661 mm/s. There is no fine R4 hold. Comparisons between grids combine spatial resolution, different incoming histories, event times and hence slightly different fixed forces. At the common x, ΔV is +13.6873 and −5.8378 mm/s on coarse versus +12.2817 and −6.0074 on fine. The fine quarter means there go from 30.981 to 40.115 and from 28.921 to 24.432 mm/s. These spreads test the signs independently. They are empirical sensitivities, without a continuum error bound.

The coarse weakening pilot used a different switch at 3.953125D and about 1.016 Dc. Its approximate 53 and 27 mm/s agree in direction with the observed coarse 51.48 and 26.16 mm/s. The accepted event and clocks differ. The optional fixed-time pilot remains separate. Coarse strengthening also shows opposing signs, from 4.54125 to 4.76291 or 4.41666 mm/s. This smaller effect has one grid and resolution only and remains exploratory.

## Why the signs differ

Fine weakening, eight reference steps, cut 64. Both frictional reactions fall from 58.50803 MPa. The coupled endpoint has 58.38220 MPa versus 58.01269 MPa frozen. The corresponding cohesive tractions $t-f$ go from 59.13937 to 59.15582 and 59.57837 MPa. The accumulated station travels are 1.618113 and 1.454056 µm and integrated local variations are 14.9190 and 14.7550 µm. Age falls from .369313 s to .199056 and .234544 s. The coupled phase increment is .00218080 locally, .00220392 at the largest Bernstein coefficient and .00194986 at the common physical probe. All frozen coefficients are unchanged.

| Change in ln V | Traction | Radiation correction | Age | Sum |
|---|---:|---:|---:|---:|
| Coupled, first quarter | −.04100 | −.02033 | +.14835 | +.08702 |
| Frozen, first quarter | −.21442 | +.01368 | +.13762 | −.06312 |
| Coupled, whole hold | −.19974 | −.10426 | +.68673 | +.38273 |
| Frozen, whole hold | −.78626 | +.04683 | +.50445 | −.23498 |

The exact signed-law decomposition closes within $1.27\times10^{-14}$. On the coupled path the effect of falling age exceeds the loss from traction and damping. With phase fixed the larger traction drop dominates. At the end the coupled reaction exceeds the frozen one by .369505 MPa. The cut identity gives +.035187 MPa from elastic redistribution, +.532417 MPa from changing compliance and −.198099 MPa from extra signed slip. The first-quarter difference was already +.109255 MPa. The maximum residual over all archived hold comparisons is $3.24\times10^{-17}$ m. The intervention changes the evolution of both traction and age. The logarithmic split alone cannot assign independent causal fractions.

### Work and acceptance

The fixed force does work on internal displacement. The eight-step fine reference gives the following totals in J/m relative to the fork.

| Branch | Applied | Δ bulk | Δ spring | Δ fracture | Friction | Applied less all four terms |
|---|---:|---:|---:|---:|---:|---:|
| Coupled | 2.496369 | −2.392986 | .926342 | 1.501117 | 2.461897 | +5.91 × 10⁻⁸ |
| Frozen | 1.668997 | −1.858865 | 1.624247 | 0 | 1.903615 | +2.55 × 10⁻¹¹ |

The coupled finite-step defect decreases from $2.36\times10^{-7}$ to $5.91\times10^{-8}$ J/m on halving the step. The independent product-rule check includes the mixed spring and fracture term. Its maximum per-step discrepancy on both implementations is $1.00\times10^{-10}$ J/m against $10^{-9}$. The four-step C++ replay took 277.1 s for the pair with 23 Newton corrections, 26 direct solves, no rejection and 779,416 KiB peak resident memory. All 16 native and 384 reference stages were checked. The C++ coupled moving row reaches $1.741\times10^{-12}$ J/m against $2.0833\times10^{-12}$. The minimum coupled lower reaction is positive and no intact coefficient activated. A frozen raw reaction reaches −.10118 J/m. This is a drive opposed by the equality constraint.

## Review boundary

**Completed** are the accepted native restart, matched fine C++ hold, independent time refinement on both grids, coarse incoming refinement, spatial and interpolation comparisons, quarter integrals, work and mechanism checks, and the coarse strengthening pair. A fresh rejection and retry was tested on the incoming ramp. No additional rejection was injected during the hold.

**Deferred** are further subdivisions, a fine hold on the refined incoming clock, a second hold restart and rejection experiment, other controls and switch points, strengthening qualification, the extended hold and all further loading and unloading. The comparison stopped after D/64. No physical acceptance limit was relaxed. The station speeds are sufficient to determine the sampled signs here. Long-time behavior, runaway, stability with a free phase, mesh convergence of acceleration magnitude and changes in geometry remain open.

The figure shows signed speed and local phase increment at the initial leader. Solid lines show the eight-step fine reference, dashed lines the 16-step coarse reference and circles the four-step fine C++ velocities. Elapsed time uses each case's own fork. The common verification record includes the exact commands and failures.

~~~text
refactoring/phase-field-fault/results/fixed-load-damage-feedback/data/hold.png
refactoring/phase-field-fault/results/fixed-load-damage-feedback/data/native_speeds.csv
refactoring/phase-field-fault/results/fixed-load-damage-feedback/data/refinement.csv
refactoring/phase-field-fault/results/fixed-load-damage-feedback/data/windows.csv
refactoring/phase-field-fault/results/fixed-load-damage-feedback/data/energy.csv
refactoring/phase-field-fault/results/fixed-load-damage-feedback/data/native_work.csv
refactoring/phase-field-fault/results/first-state-distance/CONTRACT.md
refactoring/phase-field-fault/results/first-state-distance/VERIFICATION.md
~~~

## Straight-strip regression retained for curved-section work

Keep this stationary, finite-width, feedback experiment as the straight baseline. The inexpensive command below checks the archived records. Passing a freshly postprocessed directory instead checks a candidate against this baseline. The complete 16D verification script now runs the comparison after the original unrounded equation checks. Running the archive check alone exercises the table invariants only.

~~~bash
h=refactoring/phase-field-fault/results/fixed-load-damage-feedback
python3 "$h/regression.py"
~~~

Require both signed trends at all four native quarter endpoints and in the mean rates, the station travel and age recurrences, phase freezing, positive applied work, the product rule, and both signs across reference grids, history and time refinements. The comparison budget for a future replay on the same clocks is $10^{-7}$ relative for the selected exported observables, with frozen zeros exact. This follows the rate comparison scale of 16B. It is far below the change under step refinement. The separate physical checks retain their original limits. Stage 17A reprocessed the original local records without an ASPECT run. Changing the last frozen speed in a scratch copy from 26.496 to 30.496 mm/s failed the last-quarter trend test.
