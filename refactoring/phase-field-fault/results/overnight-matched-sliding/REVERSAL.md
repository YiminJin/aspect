# Why a balanced midpoint can miss most of a reversal

Freeze the matched64 phase and start the clock at the end of the 1 s hold. The initial age is 2 s, resistance is zero and slip and total variation are both 48.44761593 µm. The transfer includes the initial wall offset. Let W denote total wall movement, T the reaction stress and U the signed integrated shear. At fixed phase, integration of γ = t/G + A and the two cell stress moments gives W = LT/G + U. Eliminating the affine cell slopes at prescribed T and f gives the linear section response U = J(T−f)/G, where J is the integrated response length from the invariant section solve. Hence

\[
 f=GW/L-U/S,\qquad S=\frac{LJ}{G(L+J)}=8.1283033003225637427\,10^{-13}\ {\rm m/Pa}.
\]

This compliance includes the free mechanical response. The local normal integral c = ∫F dr/G alone would impose different mechanics. L = 0.5 m, G = 80/3 GPa. Linear wall increments of +1.93 and −5.79 mm take 0.25 s each and end at an offset of −3.86 mm relative to transfer. The reference restarts at the slope change. In SI,

\[
 \dot f=G\dot W/L-V/S,\qquad \dot\theta=1-|V|\theta/D_c,\qquad
 R(V,\theta)=\sigma a\,\mathrm{asinh}\!\left[\frac{V}{2V_0}
 e^{(\mu_0+b\ln(\theta V_0/D_c))/a}\right]+\eta V .
\]

Use a = .009, b = .010, μ₀ = .75, σ = 70 MPa, η = 4203173.4 Pa s/m, D_c = 1 µm and V₀ = 1 µm/s. At positive age, ∂R/∂V is strictly positive. Radau integrates signed displacement, physical age, variation and work using the instantaneous inversion R = f from wall balance. Changing relative tolerance from 10⁻⁸ to 10⁻¹⁰ changed travel by less than 4 × 10⁻¹⁰ µm and work by less than 3 × 10⁻⁸ J/m². At the turn U = 89.77097245 µm. At the end U = −76.60329810 µm and θ = 0.0009960079765 s.

For h = Δt/2 and constant signed trial rate V, use
θ(τ) = θₙ exp(−x) + τ(1−exp(−x))/x with x = |V|τ/D_c and the continuous limit at zero. Solve
hV + S R(V,θ(h)) = S(fₙ + GΔW/(2L)). Then fₑ = 2R − fₙ and θₑ = θ(2h). Only the midpoint V advances slip, absolute travel and work by Δt V, Δt |V| and Δt V R. The endpoint inversion is diagnostic.

| Steps per ramp | Added travel (µm) | Work (J/m²) | Max Δt \|Vₘ\| / D_c |
|---|---:|---:|---:|
| 1 | 0.04034148 | 2.07624070 | .020793 |
| 2048 | 207.970556 | 10848.39602 | .246216 |
| 4096 | 207.971179 | 10848.42881 | .123141 |
| 8192 | 207.971335 | 10848.43702 | .061575 |
| Continuous | 207.971387 | 10848.43976 | — |

The first missed excursion is already at 0.25 s. Vₘ = 0.08317336 µm/s, yet fₑ = 102.90775 MPa with θₑ = 2.20626 s gives +9.45353 m/s. The second step gives Vₘ = −0.07819257 µm/s, fₑ = −205.86820 MPa and −33.74391 m/s. These speeds describe the overshot discrete endpoints. They are unsuitable for directly scheduling the next step. The two-step results agree with the archived Stage 15E increments 5 and 6. A serial ASPECT postprocessor also replayed every step at 1, 2048 and 8192 splits using solve_signed_cut and Station::endpoint, with fixed S in place of the coupled section. Maximum discrepancies across these linked steps were 4 × 10⁻¹¹ µm in travel, 2.2 × 10⁻⁹ J/m² in work, 5.5 × 10⁻¹² s in age and 4.6 × 10⁻⁹ µm/s in rate. Neither linked test calls the ASPECT timestep manager for the wall ramp.

## Pilot controllers

Start with 0.25 s. All pilots test midpoint travel ≤ 0.25 D_c and |Δln θ| ≤ 0.2. On rejection keep the immutable complete parent and halve Δt. After acceptance advance once with the full trial and propose the minimum of 1.35 Δt, 0.225 D_c/|Vₘ| when moving, 0.25 s and the remaining leg. The endpoint variant additionally checks |fₑ| ≤ R(0.25 D_c/Δt, θₑ). The doubling variant discards two half steps from the same parent after comparing final slip, variation, ln age and work to the full trial. The experimental maximum difference limit is 0.01 in units D_c, D_c, 1 and σD_c respectively.

| Pilot | Accepted / rejected | Returns | Work (J/m²) | Travel error (µm) | Work error (J/m²) |
|---|---:|---:|---:|---:|---:|
| Midpoint | 2 / 0 | 2 | 2.07624 | −207.93105 | −10846.36 |
| Also endpoint | 975 / 46 | 1021 | 10847.49750 | −.01923 | −.94226 |
| Also doubling | 974 / 45 | 3057 | 10847.73229 | −.01484 | −.70747 |

At rest all three give zero slip and θ = 2.25 s. At +0.50 mm the continuous travel is below 4 × 10⁻²¹ µm. At +0.990 mm the endpoint ratio .16347 passes while the reference gives .001952 µm and .101818 J/m² missed by all three. At +1.000 mm the first ratio .38114 triggers halving. The .19057 ratio then passes and the two accepted steps still miss nearly all .004500 µm and .237161 J/m². The two half steps can also both undersample the same late onset. Use the endpoint warning to identify dangerous proposals. Accurate onset and a production acceptance policy need separate qualification, including absolute error criteria. No controller changed in ASPECT.

![Linear reversal. The endpoint pilot follows continuous signed slip and total variation at plot resolution. The work error panel resolves the difference at comparable return counts.](reversal.png)

The scalar tables use µm, seconds, MPa and J/m². Travel starts at zero here and counts additions. Elapsed seconds include diagnostic endpoint inversions in every pilot. The comparison uses return counts because short timings are noisy. The continuous, alias, linked and scalar tables contain the two ODE tolerances, overshot states, maximum all-step differences and control cases respectively.
