# Stage 8 · Which thin-fault approximations survive?

| Prediction | Measured result | Uncertainty or discrepancy | Decision and evidence |
|---|---|---|---|
| Shared first correction, smooth profile | At s=.001, (2−C)/s = .865440 L and .865372 R vs .865801 limit | Both within .05%. Companion resistance differences ≤1.25e−12 | **Verified**, continuum |
| Quadratic resistance gap | At s=.03125, FE gap 6.206164e−5 vs 6.205938e−5 | Combined change estimate 7.78e−8, actual error 2.26e−9 | **Verified**, independent mixed FE |
| Smooth gap/s² → .0676892 and RMS/s → .2601715 | At .001, continuum .0675524 and .2598922, FE .0675778 and .2598947 | FE gap sensitivity .705% there. Signed continuum shape error .1074% | **Verified**, continuum and FE |
| Physical rate and force projection | Both signs, two widths, 8–128 Q1 segments | Line residual ≤6.84e−18 m²/s, work error ≤3.25e−14 W/m | **Verified**, production C++ replay |
| Bounded gradient gives vanishing excess storage | Fourfold decrease per halving. Concentrated excess stays .02571429 J/m² | Last mesh change ≤2.75e−11 J/m² | **Verified**, wall FE solve |
| First intact drive approaches restricted storage drive | Fixed gradient gives 1.50222 → .18503 in Y/Kf. Concentrated stays 1.50222 vs .14222 for R | L point error ≤4.33e−12. Physical row error ≤3.47e−12 | **Conditional**, FE and actual phase rows |
| Uniform shear permits one prescribed evolving rate shape | At u=0, zero integrated rate difference but .0003125 m/s in absolute integral at every width | Absolute integral error ≤7.57e−15 m/s | **Refuted in general**, material-history test |
| Time-resolved growth under concentration | Negative onset and one-step activation. Reflected endpoint imbalance alternates ±1100 Pa | Midpoint force error ≤1.69e−12 Pa. Absolute slip increases under time refinement | **Onset verified, trajectory unresolved**, private coupled driver |

![Resistance, rate error, uncertainty, spring energy and transfer power](limit.png)

**Figure.** Top panels compare independent FE points with kernel curves at fixed integrated compliance I=1 m and wavenumber p=1 m⁻¹. Gap bars show summed resolution changes. Lower left shows the numerical floor, including work error before residual correction. The remaining panels compare midpoint storage excess and initial virtual redistribution power. [Commands and costs](REPRODUCE.md) include figure regeneration.

## Recommendation

* **Isostress** is a controlled approximation when the tangential stress divergence plus body force stays bounded across the narrowing section, resistance is common, and the residual margin exceeds the estimated error. The concentrated load violates that bound. A moving probe also cannot rule out activation elsewhere.
* **Prescribing q=χV** captures the limiting integrated response and first width correction for this frozen, straight, finite-compliance perturbation. Local rates differ at first order. The approximation needs separate accuracy checks at the shortest physical wavelength of interest.
* **One recoverable history** suffices for compatible fixed shapes under uniform shear and relaxation. For changing shapes, retain local history unless a justified exchange law accounts for Uχ̇ and its work. Small integrated power alone cannot validate local kinematics.

Near a tip first establish a width-independent transverse equilibrium bound over the candidate material and whether the variation scale remains large compared with ℓ. A new section also needs a defined orientation, resistance and history at entry. These tests do not establish a propagating limit or select friction initialization. Keep the production freeze.

Read [mechanics and discrepancies](MECHANICS.md), [activation, timing and exchange](SECTIONS.md), and [reproduction and operator boundaries](REPRODUCE.md). No production equations, acceptance criteria, baseline data or manuscript changed.
