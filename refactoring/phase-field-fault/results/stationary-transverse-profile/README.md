# Stage 15C · What sets the stationary transverse response?

**Recommend implementing a prescribed, frozen, partially damaged profile as the next bounded step.** Keep the sharp example as a verification case. The reduction and original mixed equations agree, including native energy, work and endpoint equilibrium. A different transverse profile changes the physical model even after matching width and integrated compliance. There is no evidence here to choose a preferred damage profile, enable growth or change a production guard.

![Transverse fractions, response to broader loading, along-fault slip and work](profiles.png)

**Figure 1.** All three fractions integrate to the same value. B shows 41 central sites at 4D, sampled first on one intact field and then after each locked solve. C and D use the original load, a=.009, b=.010, N=96, D/128. C uses 5 mm sites, D integrates the active cuts. D = 0.9765625 ms. The load reaches 90% at 4D, peaks at 8D, holds until 9D and ends at 13D.

~~~sh
python3 refactoring/phase-field-fault/results/stationary-transverse-profile/figure.py
~~~

## Matching the local compliance misses the dominant effect

All three have c = ∫F/G dr = 0.9256402345 µm/MPa. These calculations use a 30° band in the fixed square, N=96 face-aligned Q2/Q1, Q8 bulk, Q4 panels and fresh histories at D/128 with a=.009. The two traction columns are central means at 4D. The final two columns sample +25 mm at 13D.

| F | Intact MPa | Locked MPa | Work J/m | Slip µm | Age s |
|---|---:|---:|---:|---:|---:|
| Flat | 51.27611 | 51.23330 | 19.67299 | 3.63588 | .021853 |
| Taper | 57.14135 | 57.69706 | 222.42427 | 15.37260 | .004879 |
| Moment control | 51.09665 | 50.74630 | 11.52903 | 2.32445 | .069205 |

* **Sampling.** Tapering adds 5.865 MPa on the *same* intact field. The quadratic Legendre projection contributes 5.810 and the remaining modes 0.056 MPa. The smooth-field Taylor correction −w²g″/42 gives 6.45 or 7.39 MPa from centered spacings w/4 or w/8. This curvature estimate is sensitive to the piecewise FE gradient. The exact modal decomposition avoids a derivative at a face. The control matches the flat second moment. Its −0.179 MPa sampling shift arises entirely from higher modes.
* **Elastic redistribution.** Re-equilibration adds another +0.599 MPa for the taper and −0.308 for the control relative to flat. The taper's total locked change is +6.586 MPa at both shoulders and +2.919 MPa near the tips. Sliding is concentrated centrally. At ±25 mm the taper gives 15.366 and 15.373 µm, versus 2.267 and 3.636 for flat. Mean taper work density falls from 772 J/m² in the patch to less than 2×10⁻¹⁰ at the tips.
* **Feedback.** The line-weighted RMS changes in 4D driving response Jβ are 5.184 and 0.387 MPa. The weighted inverse compliance changes by 9.68% and 5.28% in operator norm. The crossed histories below isolate these effects. Only the diagonal has a physical energy interpretation.

| Work J/m by driving J ↓ and feedback S⁻¹ → | Flat | Taper | Control |
|---|---:|---:|---:|
| Flat | 19.673 | 21.213 | 21.106 |
| Taper | 200.450 | 222.424 | 213.844 |
| Control | 11.004 | 11.549 | 11.529 |

At +25 mm the taper's first endpoint already differs from flat by +0.01286 MPa. The first reconstructed speed ≥1 µm/s occurs at 3.570D, versus 4.195D flat and 4.547D control. Taper slip first differs from flat by 0.01 µm at 3.805D and age by 0.01 s at 3.828D. At 4D its rate is 15,346 µm/s and age 0.304 s, versus 0.646 µm/s and 0.657 s flat. Earlier slip lowers age, reducing resistance at a given speed. Exchanging feedback alone while retaining flat J delays the 0.01 µm separation until after 7.4D.

**Broader loads.** The common factors 1, 0.758527 and 0.644655 at normal scales 80, 100 and 120 mm preserve the N=64 flat locked central mean across experiments. Every profile receives the identical load at each scale. At 96 and D/128 the taper's weighting shift falls from 5.865 to 4.314 to 3.468 MPa. Taper work falls from 222.42 to 185.72 to 181.21 J/m, flat from 19.67 to 18.31 to 17.17, while the control rises from 11.53 to 13.20 to 13.41. Sensitivity diminishes in absolute terms and remains substantial. The taper/flat work ratio is nonmonotone. Preliminary 160 and 320 mm runs move the peak to the ends and breach the travel screen. They are retained separately and excluded from these comparisons.

## How well is the contrast resolved?

First hold the sharp profile fixed. At 4D the aligned locked mean reproduces the earlier fitted solution to 2.54×10⁻¹¹ MPa. The table pairs aligned and archived Cartesian means and D/32 work at equal bulk row counts. Dashes denote missing Cartesian histories. The 96 comparison includes the archived locked state only.

| N | Locked MPa, aligned / Cartesian | a=.0137 work J/m | a=.009 work J/m |
|---:|---:|---:|---:|
| 32 | 51.22344 / 51.35443 | 2.717798 / 3.134849 | 19.488902 / 22.123754 |
| 48 | 51.23157 / 51.31546 | 2.737839 / 3.006522 | 19.628914 / — |
| 64 | 51.23276 / 51.29573 | 2.741605 / 2.940090 | 19.655182 / 20.921938 |
| 96 | 51.23330 / 51.27469 | 2.743092 / — | 19.665562 / — |

At 64 the Cartesian excess is 7.24% and 6.44%. Refining the long edges in Stage 15B approached that **Cartesian** pair. The fitted reference reveals the remaining bias on this mesh. A 1% Cartesian result remains unestablished.

**Resolved intervals.** N=96, D/128. The four work columns are increments in J/m between exact knots. Speeds are global absolute peaks in µm/s with time in D. Endpoint inversion uses endpoint age, while midpoint velocity advances the step.

| F | a | 0–4 | 4–8 | 8–9 | 9–13 | Endpoint speed @ time | Midpoint speed @ time |
|---|---:|---:|---:|---:|---:|---:|---:|
| Flat | .0137 | .000279 | 1.078696 | 1.565256 | .099824 | 292.33 @ 8 | 292.23 @ 8.00391 |
| Flat | .009 | .000124 | 8.459264 | 10.862268 | .351329 | 2890.37 @ 8 | 2878.29 @ 7.99609 |
| Taper | .0137 | .253112 | 139.025127 | 24.485166 | .826783 | 5771.39 @ 7.14844 | 5771.29 @ 7.15234 |
| Taper | .009 | 3.579611 | 198.556907 | 19.906855 | .380895 | 15538.47 @ 4 | 15384.44 @ 4.00391 |
| Control | .0137 | .000167 | .616113 | .908099 | .059345 | 169.02 @ 8 | 169.00 @ 8.00391 |
| Control | .009 | .000057 | 4.209687 | 7.061000 | .258283 | 1817.70 @ 8 | 1813.21 @ 8.00391 |

**Clock.** Of 172 histories, four D/32 weakening tapers exceed Δt |V|/Dc = 0.25 (0.453–0.458), as do ten of twelve preliminary broad-load histories (maximum 2.435). All remain flagged. On the original load the maxima at D/64, /128 and /256 are 0.233, 0.118 and 0.059. Flat weakening work at 96 rises from 19.671486 to 19.672986 to 19.673362. Unloading alone rises from 0.349939 to 0.351329 to 0.351678. Across all six, the final halving changes total work by ≤0.00241%, unloading by ≤0.116%, final slip by ≤0.000084 µm, final age by ≤0.000014 s and reconstructed peak by ≤3.06 µm/s at common points. The largest midpoint peak change is 73.15 µm/s as the nearest sample approaches the 4D corner.

**Space.** The following are maximum absolute changes over the six original cases, D/128. Percentages use the finer value. Slip, age and endpoint peak differences compare 167 fixed sites. These are successive differences, without a continuum error guarantee.

| N | Work % | Unloading % | Slip µm | Age s | Peak speed µm/s |
|---|---:|---:|---:|---:|---:|
| 32→48 | 15.195 | 13.239 | .57755 | .09689 | 1606.0 |
| 48→64 | 1.125 | .914 | .22466 | .02863 | 911.1 |
| 64→96 | .530 | .429 | .08396 | .01326 | 693.1 |
| 96→128 | .132 | .116 | .06259 | .00242 | 313.7 |

At 128 the weakening works are 19.67480, 222.43365 and 11.51386 J/m. The control reverses direction with refinement. For the two controlled broader scales, the largest total-work changes are 0.458% in space and 0.00250% in time. The 1% reporting target is plausible for total work on these fitted meshes. The 314 µm/s change near −135 mm is 2% of the taper's global peak. Local histories need further resolution.

* At 23 common faces the maximum jump in G times the F-weighted shear strain is 0.1773, 0.0630 and 0.0267 MPa for the weakening taper at 64, 96 and 128. It occurs at −156.25 mm at 13D. At 96 the largest slip jump is 0.05712 µm and age jump 0.000961 s. Evolving the mean trace changes slip by up to 0.000256 µm relative to averaging the two solutions. The +25 mm probe is off-face on all five meshes.
* At 64 raising radial or bulk order independently changes work by ≤3.05×10⁻¹⁰ J/m. Q4→Q8 along the band changes work by ≤0.000106 J/m and fixed-site peak speeds by ≤1.20 µm/s, yet sampling the moving maximum changes it by up to 36.15 µm/s.
* The strengthening taper is particularly sensitive to which point wins. At 96 and 128 the Q12 peak occurs at 72.82 and 78.05 mm, at 7.172D and 7.344D respectively. Q8 gives the same times. Even among fixed sites the winner moves from 75 to 70 mm while each site's peak time changes by at most D/128 on Q4. The global peak time remains unresolved.

## What can be carried forward?

The independent mixed solve, native energy and tangent tests pass. No pilot disagreement survived comparison at full precision. For flat, taper and control, the sufficient demand (σb/Dc)∫H/G dr is 0.80738, 0.91538 and 0.86353, below one. The respective initial cohesive energies are 3903.55, 4425.68 and 4174.99 J/m. Matching c leaves these differences intact.

As a phase example take φ=.25(1−ξ²)² for |r|≤62.5 mm and zero elsewhere. The calibrated degradation gives mean F=.093402 and normalized F moments ⟨ξ²⟩=.122431, ⟨ξ⁴⟩=.037306. Then c=.437820 and ∫H/G dr=.514146 µm/MPa, demand=.359902. A₀=Hτ₀/G peaks at 876.586 microstrain for 95 MPa. This example checks admissibility and moments only.

For the next implementation keep the geometry explicit, supply a fixed partial φ, evaluate H and F at native points and initialize compatible stress and shear there. Resolve the weighted shear field and tip geometry, use the same profile throughout the mechanical and history updates, and check the actual discrete bound and projection order. Compare against these fitted controls before drawing physical conclusions from Cartesian runs. A physical match also requires the phase law, calibration, surface energy, support, boundary conditions and loading. The sharp band alone cannot determine them. A fully damaged core falls outside the proof.

The derivation gives the equations and ownership. The reproduction record includes commands, checks, exceptions and costs.

~~~text
refactoring/phase-field-fault/results/stationary-transverse-profile/DERIVATION.md
refactoring/phase-field-fault/results/stationary-transverse-profile/REPRODUCE.md
~~~
