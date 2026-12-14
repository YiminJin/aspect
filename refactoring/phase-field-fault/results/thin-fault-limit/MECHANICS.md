# Frozen-profile mechanical verification

## 8A · Two independent routes to finite-width targets

Use the supplied derivation, pp. 2–3. Put p=|k|, s=pℓ, ρ=Ip, I=∫H dz=1 m, μ=F(x)dx, x=z/ℓ. In L the perturbation has q=χVw, χ=H/I and ∫w dμ=1. R imposes w=1 and balances only the mean. The multiplier is a reaction before friction closure. The almost equal quantities to compare are C=−If/(κV) at the **same imposed V**.

[Integral solver](kernel.py) integrates the two triangles of the kernel (1−u) exp(−u), u=s|x−y|. A weighted QR makes the first polynomial the constant and the others orthogonal to it. With A=Id+ρT and v the nonconstant coefficients of w, solve A₁₁v=−A₁₀. Then C_L is the constant component of Aw, C_R=A₀₀ and the positive gap is vᵀA₁₁v. It is the excess of a fixed-history quadratic form. This argument alone makes no assertion about nonlinear stability.

Integrate j−1 with expm1 and the quadratic residual j−1+2u separately. On the box, also sum 2∫₀¹ r exp(−sr) dr by its series. Independently apply T by splitting the inner integral at each observation point, and compare the two orders of the weighted product on nonsymmetric trial functions. Across both profiles, ρ=.25, 1 and 4 and all nine widths, the symmetry defect was ≤4.17e−16. The smallest eigenvalue in the degree-20 spaces was 1.16e−8. Positivity on the full space follows from the nonnegative normal Fourier multiplier in the note. Every continuum pair satisfied 1≤C_L≤C_R≤1+ρ.

[Moments and coefficients](continuum.csv) use the distance matrices, independent of the published polynomials. The computed d(x) matched those polynomials and (M₁,M₂,J) matched (1/3,1/6,1/45) and (100/231,2/7,798244/11792781) to 1e−13. For ρ=1 and s=.001 the scaled values are

| Profile | (2−C_L)/s | (2−C_R)/s | R quadratic | Gap/s² | RMS/s | Signed shape error |
|---|---:|---:|---:|---:|---:|---:|
| Box |.6664389|.6664167|.2499333|.0221868|.1489453|.0845%|
| Limit |.6666667|.6666667|.25|.0222222|.1490712|0|
| Smooth |.8654400|.8653724|.4284161|.0675524|.2598922|.1074%|
| Limit |.8658009|.8658009|.4285714|.0676892|.2601715|0|

R quadratic means (C_R−1−ρ+2ρM₁s)/(ρs²). Signed error compares (w−1)/(ρs) with 2(d−M₁) in relative L²(μ), including the change of sign. At s=.001 the smooth gap/(ρs)² for ρ=.25 and 4 was .0675588 and .0675271. Each family held p fixed and used ℓ=s/p. The bounds are for fixed p,I.

Increasing polynomial degree and integration order from 12/28 to 20/44 changed either C by at most 4.45e−14 and the stable gap by 4.02e−14 across all 54 cases. Direct subtraction differed from the quadratic gap by ≤1.14e−15. At ρ=1, s=.001 the smooth subtraction error was 1.25e−16 absolute, about 1.84e−9 relative. [Post-solve comparison](comparison.csv) to the companion's Stokes ODE gave maximum differences 4.15e−13 in L, 1.25e−12 in R, 1.88e−14 in its centered gap and 7.41e−14 in the RMS. We use 2e−12 per C as a comparison allowance. The [note's box table](note.csv) differs from the continuum at printed precision. Repeating its 1024 midpoint rule reproduces the tabulated resistances, including biases of +2.83e−7 in L and +2.70e−7 in R at s=.5. The bias nearly cancels in the gap.

## 8B · Independent mixed weak problem

[Harmonic solver](harmonic.py) takes one period, zero parent perturbations, prescribed signed V=.001 m/s and no body or remote perturbations. Use p=1 m⁻¹, h=.25 s, B=.8 and κ=GBh=200000 Pa s. Both unknown velocities are continuous Q2 in physical z, with X cos(pξ) tangential and Z sin(pξ) normal. Physical pressure π sin(pξ) is continuous Q1. Let γ=X′+pZ, e=−pX, b=Z′ and D=e+b. Test velocities use subscripts v. Dividing out the common integrated square of a Fourier factor (π/p, with π here the circle constant), assemble

~~~text
∫ κ [2(e eᵥ + b bᵥ) + (γ−q)γᵥ] − π Dᵥ dz
    + 2κp Σcuts (X Xᵥ + Z Zᵥ) = 0,      −∫ r D dz = 0 .
L   q = H/(1+H) (γ−f/κ),      ∫ q dz = V .
R   q = χV,                    f = ∫χ κ(γ−q) dz − κV/I .
~~~

The full symmetric gradient above follows the specified harmonic equations. A separate production-convention solve includes −2κ D Dᵥ/3 in the integral and the third normal stress in the contraction. This tests the effect of only weakly vanishing divergence. The [Stage 2 formulation](../stationary-sections/mechanics.py) uses that deviatoric convention. Velocities are scaled by V, pressure and traction by κV, with z in metres. L includes the force unknown in the mixed system. R solves a different stiffness matrix with the prescribed rate load and recovers f by virtual work. The [comparison driver](resolution.py) uses the independent kernel only for errors after the solves. No reference shapes, tractions or solutions enter the FE system.

**Exterior sign.** With r=z−z_top≥0, incompressibility gives X=Z′/p and decay gives Z=(a+br)exp(−pr). Substitution yields T=κ(X′+pZ)=−2κpX. Normal equilibrium N′=pT with vanishing stress at infinity gives N=−2κpZ. Reflection changes both signs below the band, where the outward normal also reverses. Both weak boundary terms are positive. This impedance is exact only for the selected harmonic outside the source.

Test the uncondensed free equations with the recovered fields. The independent normalized work sum is

~~~text
I/(κV²) [ ∫ (τ:τ/(2κ) + κq²/H − π D) dz + 2κp Σcuts (X²+Z²) ] = C .
~~~

At H=0 the rate and spring contribution vanish. The dimensional input per period is −fV times half the period. There is no heat assigned to f. Over [190 FE solves](mechanics.csv) the largest normalized momentum row was 3.48e−13, continuity 1.95e−20, rate constraint 6.67e−16, weighted spring balance 9.61e−15, pressure power 5.69e−20 and work defect 9.57e−15. The point residual is required to vanish only in L. The R point mismatch is the shape reaction.

## Resolution before inference

Use n cells on [−ℓ,ℓ] with matching intact cells to ±2ℓ. Invert the Lorentz relation at every physical sample for m=24 m/ℓ and evaluate the resulting H. The physical I is checked against one before normalizing χ by the measured I. The harmonic represents the line exactly. For each law the [change estimate](uncertainty.csv) sums the last n/2 to n change, order 8 to 12, moving the cuts to ±3ℓ at fixed spacing, the deviatoric variant, a third residual correction, independent line re-integration and 2e−12 for the continuum comparison. For L the relative projection defect also bounds the relative rescaling needed to impose the measured rate. Multiplying that defect by C instead of one changes no reported digits of the estimate. These are empirical sensitivities, without assumed cancellation or a convergence theorem.

| s | n | FE C_L | FE C_R | L error | R error | FE gap | Gap error | Summed estimate |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|.25|256|1.80550608888|1.80807415874|3.29e−10|4.44e−10|.00256806986|1.16e−10|1.16e−8|
|.125|256|1.89735591236|1.89817854498|5.52e−10|9.20e−10|.00082263262|3.68e−10|2.21e−8|
|.1|256|1.91700117657|1.91755465432|6.49e−10|1.16e−9|.00055347776|5.06e−10|2.71e−8|
|.0625|256|1.94729119769|1.94752429688|9.06e−10|1.86e−9|.00023309919|9.51e−10|4.14e−8|
|.03125|256|1.97329549229|1.97335755393|1.47e−9|3.72e−9|.00006206164|2.26e−9|7.78e−8|
|.005|512|1.99568001566|1.99568169202|3.01e−10|1.46e−9|1.67636e−6|1.15e−9|2.63e−8|
|.001|2048|1.99913456000|1.99913462758|3.04e−12|2.84e−11|6.75778e−8|2.54e−11|4.76e−10|

All [nine final gaps](pairs.csv) are positive. Maximum summed sensitivity is 1.58% of the finite-s gap and maximum measured gap error .069%. Mesh changes dominate. Across final grids, quadrature, cut, projection and trace-convention changes are ≤6.75e−15, 5.36e−14, 3.81e−13 and 2.70e−12 respectively. At .03125 the individual last-grid changes are 2.19e−8 and 5.58e−8. On 8 cells the gap there was .002727, about 44 times the continuum value. At .005, 8 cells gave C_R=2.01838. At .001 the upper bound was exceeded for both laws on 8 cells and for R on 16. The violations disappear under refinement. At fixed phase the shear rate changes rapidly across the few edge elements. Low order velocity gradients cannot match the prescribed rate exactly. The finite-space errors are much larger than the small difference of interest.

[Roundoff test](roundoff.csv) reuses the sparse factorization at 512 cells. At .001 the original R work defect was −8.79e−8, larger than the predicted gap. Large derivative blocks scale with n/ℓ. Reintegrating the weak residual from the fields with extended precision and correcting with the same double precision factors reduces the absolute defect below 1e−15 in one correction. Two corrections are used throughout, unchanged acceptance tests. Refining without checking work would be inconclusive.

[Field comparisons](mechanics.csv) use five Gauss points on each of 2048 common scaled panels. Reconstruct Q2 gradients by nodal differences and evaluate w=(γ−f/κ)I/[(1+H)V] on support. This avoids a division by vanishing density. Compare L against the polynomial solution and R shear against a split convolution. At .03125 the weighted L shape error was 2.03e−5 against a measured RMS departure of .0078624. The R shear error was 2.06e−4 in normalized stress. The FE RMS/s at .001 was .259895. The local rate error falls linearly even as the resistance gap falls quadratically.

## Actual C++ coupling

[probe.cc](probe.cc) replays the n=128 deviatoric solves at .1 and .03125, both signs. It reconstructs gradients at physical ξ and z, applies [CohesiveMaxwell](../../../../source/material_model/rheology/cohesive_maxwell.cc) to zero incoming perturbations and checks shear, all three normal components, q, aₘ=.2q and reflected a₊=.4q. Pressure stays a separate FE unknown. Each rank owns disjoint tangential intervals. On the supplied straight curve every projected foot is active. The free local response and mobility enter [NodalCohesiveTransfer](../../../../include/aspect/reconstructed_fault/nodal_cohesive_transfer.h) before the signed reaction is applied.

For the separate Q1 test use the consistent projection of the solved cosine f. On 8, 32 and 128 segments accumulate native rate moments with the interpolated f, then solve MV=b−Kf with the actual reduced mass and moments after identifying periodic endpoints. [Independent checks](line_check.py) use 14-point integrals versus six points per physical line segment in C++. The [24 replays](line.csv) give max stress error 2.67e−12 Pa, rate error 1.74e−17 s⁻¹, strain error 5.21e−18, free moment error 4.77e−18 m²/s, mobility error 1.28e−21 m²/(Pa s), reconstructed rate-row error 6.84e−18 m²/s and signed work error 3.25e−14 W/m. Both ranks contribute. At .03125 RMS resistance interpolation errors were 6.89, .403 and .0251 Pa, while V errors were 1.75e−5, 1.02e−6 and 6.35e−8 m/s. A common projection of one harmonic cancels in the reaction quotient. These are errors of the replayed fields, separate from the exact-harmonic FE solve.

[Negative controls](negative.csv) at .03125 give C_R−1=.973358 for R0, 1.01077 for missing cut impedance, a negative value for reversed reaction, and 8.97336 in the original units if m stays at its .25 m value (I=.125 m). Reversing the mobility sign breaks the C++ line balance. The test invokes production operators. It never invokes a production finite R solver or imposes a dashpot on the harmonic.
