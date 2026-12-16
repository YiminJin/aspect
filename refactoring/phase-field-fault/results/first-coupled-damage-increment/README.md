# Stage 16A · First coupled damage increment

**The transferred strip can accept the increment. The friction laws are effectively locked on this interval.** Both laws and the static control release the same coefficients. Local shear redistributes by about 0.2 µm in absolute integral while net motion is below 1.1 × 10⁻³⁴ m. This verifies the mechanical and damage coupling near rest. Significant sliding with evolving damage remains open.

The experiment starts from the Stage 15E Q4 donor in the stationary 15F strip. The final time is D/16 = 61.03515625 µs, the final load factor 0.9/64. Pressure is pinned at the lower left, all walls have zero incremental displacement, and only the outer normal phase traces are prescribed. The two grids refine the aligned strip and its material stations together. These two levels measure sensitivity, without establishing an asymptotic spatial order.

## Locked control

| Quantity at the common final load | 8 × 32 | 16 × 64 |
|---|---:|---:|
| Minimum frozen row divided by Kf ∫N dS | −0.0108491 | −0.0110742 |
| Frozen rows below −10⁻⁶ on that scale | 336 | 1,264 |
| Coefficient increases above 10⁻¹² | 432 | 1,824 |
| Initially zero admissible coefficients increased | 0 of 1,200 | 0 of 4,800 |
| Largest coefficient increase | 0.000602739 | 0.000597346 |
| Peak reaction (MPa) | 0.917830 | 0.919677 |
| Potential change from frozen equilibrium (J/m) | −0.00323780 | −0.00318997 |
| Peak ∫\|Aₑ−A₀\| dr (µm) | 0.205600 | 0.203545 |

The independent assembly reproduces all five supplied predictions. Screening on the incoming residual would miss 96 and 560 releases. Suppressing the intact limit H′(0) = m would change a raw phase row by as much as 5.80 and 1.45 J/m respectively, despite zero release on the intact flanks. At the fine station x = 0.501241 m, the contributions of opposite sign are +0.101773 and −0.101773 µm.

## Restoring signed friction

At each station the signed return uses the age advanced through half a step at the trial speed. Endpoint age advances through the full step from the same parent. Endpoint equilibrium prescribes the integrated slip implied by the midpoint speed. Its friction inversion is a diagnostic. Only the complete endpoint can become the next parent.

| Grid | Direct effect | Peak Vₘ (m/s) | Peak diagnostic Vₑ (m/s) | Peak added slip (m) | Friction work (J/m) |
|---|---:|---:|---:|---:|---:|
| 8 × 32 | .0137 | 1.668 × 10⁻³⁰ | 3.725 × 10⁻³⁰ | 1.018 × 10⁻³⁴ | 2.304 × 10⁻²⁹ |
| 8 × 32 | .009 | 1.023 × 10⁻⁴² | 2.614 × 10⁻⁴² | 6.244 × 10⁻⁴⁷ | 1.394 × 10⁻⁴¹ |
| 16 × 64 | .0137 | 1.671 × 10⁻³⁰ | 3.734 × 10⁻³⁰ | 1.020 × 10⁻³⁴ | 2.309 × 10⁻²⁹ |
| 16 × 64 | .009 | 1.025 × 10⁻⁴² | 2.622 × 10⁻⁴² | 6.259 × 10⁻⁴⁷ | 1.397 × 10⁻⁴¹ |

These are single-step results. On the loaded path slip and travel agree station by station. The inherited slip is about 48.45 µm. Subtracting totals cannot resolve the added slip. Even the residual of a native quadrature sum is larger, so the meaningful comparisons are direct Δt Vₘ, friction inversion, and ∫fₘ ΔU ds. The clocks end at 1.00006103515625 s to export precision. The slip correction to ageing is unresolved at that precision. Both unloaded holds take zero corrections and leave the damage fixed. The tiny negative hold reaction is predicted by the delivered donor data.

The changing fraction is essential. Removing (Fᵢ−Fₙ)(Zₙ−fₙ/G) at the computed endpoint loses up to 0.0889 µm in a coarse cut integral. Reflecting the midpoint would introduce errors of 84.3 Pa in f, 5.19 Pa in t and 2.50 × 10⁻⁹ in A on that grid. Use the staged equations only as a verified candidate for this loading range.

## Work and refinement

| Cumulative W − ΔE − ∫ fₘ ΔU ds (J/m), locked | 1 | 2 | 4 | 8 |
|---|---:|---:|---:|---:|
| 8 × 32 | −1.7013 × 10⁻⁶ | −4.2532 × 10⁻⁷ | −1.0633 × 10⁻⁷ | −2.6583 × 10⁻⁸ |
| 16 × 64 | −1.6709 × 10⁻⁶ | −4.1772 × 10⁻⁷ | −1.0443 × 10⁻⁷ | −2.6107 × 10⁻⁸ |

At the coarse single-step load, bulk storage grows by 1.996658 J/m, spring storage falls by 1.883341 J/m, and Γ increases by 1.894759 J/m. The small negative imbalance comes from the mixed endpoint stress product paired with ΔH minus ΔΓ. The force quadrature term is much smaller. Neither the finite-step imbalance nor the same-load potential decrease measures frictional dissipation.

**Figure.** Panel A shows cell means on the fine grid. The dashed line marks the fine cut in B, which resolves redistribution on either side of the centerline. C compares reactions at native stations. The ends of the strip remain spatially sensitive. D compares the work imbalance to quadratic decay.

~~~text
refactoring/phase-field-fault/results/first-coupled-damage-increment/first-increment.png
~~~

~~~bash
OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg python3 refactoring/phase-field-fault/results/first-coupled-damage-increment/figure.py
~~~

## Decision and limits

All 28 histories passed the independent checks, covering 158 stage states and 94 work intervals. The maximum absolute identity error was 5.96 × 10⁻¹³ J/m under load and 1.80 × 10⁻¹² J/m including the holds. The work imbalance fell about fourfold on each halving for both laws and both grids. At matching loads the staged coefficients differ from the eight-part locked history by at most 1.50 × 10⁻¹⁶, and the reactions by at most 5.26 × 10⁻⁸ Pa. The two-obstacle rule introduces no measurable path dependence here. On the fine grid, peak added slip still rises from 1.020 × 10⁻³⁴ to 1.059 × 10⁻³⁴ m for strengthening and from 6.259 × 10⁻⁴⁷ to 6.820 × 10⁻⁴⁷ m for weakening as the step is subdivided. The rates are too small for this to affect the resolved mechanics.

| Maximum over the two grids | Observed |
|---|---:|
| Independent coefficient discrepancy | 8.74 × 10⁻¹⁵ |
| Station reaction discrepancy (Pa) | 5.90 × 10⁻⁷ |
| Relative discrepancy in loaded rate, added slip or travel | 3.36 × 10⁻¹² |
| Free phase residual from independent assembly (J/m) | 6.11 × 10⁻¹⁴ |
| Negative part of a lower reaction including holds (J/m) | 1.32 × 10⁻¹² |
| Projected defect | 1.04 × 10⁻¹³ |
| Condensed directional derivative relative error | 4.73 × 10⁻⁸ |

A deliberately saturated cell triggered rejection. Two half steps from the unmodified parent then matched clean replay exactly on both grids. The first unscaled linear correction and a reference pressure comparison failed during development. The verification record explains their resolution and the recovery of an interrupted fine-grid run. The production solver and acceptance tolerances were unchanged. The serial direct experiment is expensive, taking four corrections per coupled stage on the coarse grid and seven on the fine grid.

**Proposed next test.** Regenerate the accepted eight-part endpoint from transfer for each law. Continue that evolving state with the same geometry and continuous 15F load, through first measurable motion. Stop at the first station with additional travel 0.01 Dc (10 nm), or at 8D if that comes first. The frozen D/16 runs first exceeded 1 µm/s near 5.3D, which gives a planning scale only. Keep the frictional and locked histories separate. Refine time at common loads, compare both clocks and work again, and stop on loss of admissibility or stability. Keep the timestep warnings diagnostic. This result makes no claim about nucleation, advancing tips, earthquake cycles or stability at finite slip.

### Review and replay

~~~text
refactoring/phase-field-fault/results/first-coupled-damage-increment/CONTRACT.md
refactoring/phase-field-fault/results/first-coupled-damage-increment/VERIFICATION.md
refactoring/phase-field-fault/results/first-coupled-damage-increment/verify.sh
refactoring/phase-field-fault/results/first-coupled-damage-increment/data/paths.csv
refactoring/phase-field-fault/results/first-coupled-damage-increment/data/work.csv
refactoring/phase-field-fault/results/first-coupled-damage-increment/data/refinement.csv
refactoring/phase-field-fault/results/overnight-matched-sliding/data/intervals.csv
~~~
