# Stage 15D · Can a solved section be frozen?

**Yes, when the section and cut use the same discrete strain space and the same native state.** Implement the smallest frozen transfer for the straight invariant case, beginning with the matched Q2 state. Verify incoming equilibrium before imposing equal phase bounds. A uniform-stress state is a valid incremental reference if its full native strain is retained. Converting it to an absolute Q2 displacement and rebalancing stress alone violates the phase inequality.

![Unloaded and loaded AT1 sections, reaction, phase defect and growth onset](comparison.png)

**Figure 1.** A shows independent unloaded and loaded calculations at 64 cells per ℓ. The three markers indicate the outer edges of the initial obstacle, its minimum and the loaded support. B shows the one-sided virgin strength and the retained-phase return line. C compares the magnitude of the most negative original phase row after imposing the Q2 moments, against the existing 10⁻¹⁰ J/m² row test. D follows the same center test at fixed phase. Negative values favor growth. The colors in C also apply to D.

~~~sh
python3 refactoring/phase-field-fault/results/phase-equilibrium-handoff/figure.py
~~~

## 1. Section equilibrium

With zero shear the initial quartic **phase** violates the obstacle on 1/√2 < |r|/ℓ < 1. Minimization retains its center through |r|/ℓ=1/2 and adds a parabolic outer interval. The surface energy drops by 43Gc/17920 = 23.9955357143 J/m². Six meshes found the 78.125 mm half-width from the 62.5 mm obstacle. The table uses the symmetric interior penalty energy including both face fluxes. Errors sample both traces and 31 interior points per cell.

| Cells per ℓ | Maximum phase error | Surface J/m² | Face part J/m² | Maximum jump |
|---:|---:|---:|---:|---:|
| 8 | 4.19×10⁻⁵ | 1547.434018 | −0.013945 | 2.48×10⁻⁶ |
| 32 | 7.14×10⁻⁷ | 1547.433039 | −0.000234 | 4.19×10⁻⁸ |
| 128 | 1.14×10⁻⁸ | 1547.433036 | −3.72×10⁻⁶ | 6.66×10⁻¹⁰ |
| 256 | 1.43×10⁻⁹ | 1547.433036 | −4.67×10⁻⁷ | 8.35×10⁻¹¹ |

At 64 the two traces at x=½ are 0.140625 and 0.140625005295. Their rows are +29.7542 and −1.40×10⁻¹³ J/m² respectively. No coefficient decreased. The pointwise undershoot against the **analytic** obstacle falls from 4.02×10⁻⁵ to 1.43×10⁻⁹ due to interpolation. At 256, thresholds 0, 10⁻⁸ and 10⁻⁵ give half-widths 78.125, 78.1125 and 77.7297 mm.

**Fresh loading from intact rock.** Prescribe only U=48.44761593 µm. At the finest uniform-stress grid both the peak and reaction agree with the independent branch. The second history solves the phase with the Q2 displacement moments at every load. There is no imported 95 MPa prestress.

| Solution | Peak φ | T (MPa) | Half-width (mm) | c (µm/MPa) | ∫H/G dr (µm/MPa) |
|---|---:|---:|---:|---:|---:|
| Continuum | .250000000 | 57.01973343 | 119.09364 | .72762178 | .84966402 |
| Uniform, 64 | .249999576 | 57.01972969 | 119.14063 | .72762223 | .84966408 |
| Uniform, 240 | .250000139 | 57.01973468 | 119.01042 | .72762163 | .84966400 |
| Uniform, 256 | .249999928 | 57.01973279 | 119.14063 | .72762185 | .84966403 |
| Q2, 256 | .249999928 | 57.01973279 | 119.14063 | .72762185 | .84966403 |

The last two uniform meshes differ by 0.130 mm in support and 1.89 Pa in reaction. Repeated 119.141 mm edges on nested grids reflect cell alignment. At 256 the 10⁻⁸ and 10⁻⁵ edges are 119.121 and 118.564 mm. At 64, moving the intact walls between 3ℓ, 4ℓ and 6ℓ changes the loaded reaction by less than 10⁻⁷ Pa. Two initial widths, independent quadrature and continuation refinement recover the same centered branch. This establishes a slip-controlled solution. It leaves global branch selection and stability under wall or traction control open.

## 2. Transfer and the first failed row

At 64, 4.599 µm of the 48.448 µm slip lies outside |r|≤ℓ. Keep the entire support. For the uniform-stress state the maximum non-affine part of t/G+A is 3.06×10⁻⁸. Preserving this physical reference keeps the hold stationary. Under a 1% elastic unload, local stress differs from the uniform-stress solution by 6.54 Pa. For the matched Q2 history all such differences stay below 10⁻⁹ Pa.

Requiring absolute Q2 compatibility at unchanged U and phase shifts T by just +0.00431 Pa, but local stress by up to 654 Pa. Momentum, slip and zero resistance inventory pass. The first lower-bound failure is row 406 in cell 135 at r/ℓ=−1.8828125, with R=−8.73×10⁻⁶ J/m². At the center R reaches −9.48×10⁻⁵ J/m². The defect persists at 256 (−1.48×10⁻⁶). Re-solving the obstacle at 64 requires a maximum phase increase of 2.96×10⁻¹⁰. That is a physical state change. A frozen importer should reject this mismatch or retain the declared native reference.

Twenty signed holds, including retained partial and zero slip and the flat and tapered controls, age from 1 to 2 s. Maximum cut travel is below 5×10⁻⁵⁹ m, integrated local motion below 5.3×10⁻²⁰ m and energy drift below 2.41×10⁻¹² J/m². A 10 MPa resistance control using the old sharp c produces a 1.980 µm slip error and 9.901 J/m² storage error.

## 3. Where freezing suppresses damage

The complete accepted phase is retained down to zero slip and back to the old maximum. With matched Q2 moments the first further damage is bracketed in **(48.447615930, 48.447664378] µm** by actual frozen and freely solved loads. At the upper point the frozen center row is −7.29×10⁻⁵ J/m². Free evolution increases peak phase by about 2.11×10⁻⁷ and reduces the reaction from 57.019787 to 57.019709 MPa. Many formerly free rows reach zero together. The most negative test at finite overload is at the center.

Bisection of the unchanged row test locates onset within 2.4×10⁻¹⁰ µm of the old maximum across the matched meshes. Q4, Q8 and Q12 at 64 agree within the bisection interval. Rebalancing stress alone advances apparent onset by 0.0630 nm at 64 and 0.00394 nm at 256. This is a discretization effect.

The sufficient weakening estimate is **0.594765** near peak .25 and **1.075828** near .35. The latter is inconclusive. No weakening hold was attempted there. Keep the existing guard. This reduced study leaves production mechanics, growth, finite tips, propagation and applications untouched.
