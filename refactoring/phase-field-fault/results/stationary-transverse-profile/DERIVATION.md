# Stationary profile mechanics and what to match

## Native equations in SI

Use the Stage 13B square, a fixed interior rectangle and one cut per tangential label. The full width is w, r is signed distance along n, s is distance along t, and dA = ds dr. The shear modulus G and compression σ are positive and uniform. The fixed profile has 0 ≤ F < 1, H = F/(1−F). No finite relaxation, transport, phase change or reopening. In plane strain E is the three-dimensional deviatoric symmetric gradient, γ = 2 t·E n. The intact form K₀ uses 2E:E and both negative pressure-divergence blocks, with pressure scaled by G. Use Q2 displacement on homogeneous walls and continuous Q1 pressure pinned at the lower left.

The square has side 1 m. Relative to its center, t=(√3/2,1/2), n=(−1/2,√3/2), |s|≤0.375 m and |r|≤w/2=0.0625 m inside the band. Set G=80/3 GPa. The body force density is β r t exp[−((s/0.24 m)²+(r/L)²)/2]. The unit load l includes division by G. For L=0.08 m, β is piecewise linear through (0,0.9,1,1,0) times 2.46×10¹⁰ Pa/m² at (0,4,8,9,13)D. The scripts use MPa and µm for stress and displacement, with 1 MPa µm = 1 J/m². The unit-load check divides the archived 4D load by 22140 MPa/m² once.

Write A for recoverable engineering shear and τ for oriented stress. Native initial data are τ₀ = 95 MPa everywhere and A₀(r) = H(r)τ₀/G. The constant initial stress does zero virtual work for homogeneous walls. The driving inventory starts at zero **pointwise**. Freeze the accepted state throughout an attempt. For h = Δt/2, z = h uₘ and signed midpoint rate V, let

    dₙ = ∫[F(τₙ/G + Aₙ) − Aₙ] dr
    Bz = ∫F γ(z) dr,   c = ∫F/G dr
    hq = F[(τₙ−fₘ)/G + Aₙ + γ(z)] − Aₙ
    hV = ∫hq dr = dₙ + Bz − c fₘ.

Use the same F in all four occurrences and the same positive line and radial weights. At F=0 start with A=0, leave q=A=0 and recover only intact stress. Omit the cohesive energy term there. A wholly intact cut has V=0 and no resistance load. Eliminate inactive cuts before any inverse of c or S.

For signed A, θ in s, V in m/s, Dc = 10⁻⁶ m, V₀ = 10⁻⁶ m/s, μ₀=.75, b=.010, η=4203173.4 Pa s/m, σ=70 MPa,

    x = h|V|/Dc,  θₘ = A_h(θₙ,V) = θₙ exp(−x) + h(1−exp(−x))/x
    fₘ = R_h(V) = σ a asinh[V exp((μ₀+b log(θₘV₀/Dc))/a)/(2V₀)] + ηV.

At rest the second term in θₘ is h. At positive time θₙ>0 stays positive. The initial age is 1 + 0.4 sin[10π(s+0.375)/0.75] s. The accepted endpoint has θₑ = A_Δt(θₙ,V), slip increment Δt V and travel increment Δt |V|. Set Uₑ=Uₙ+2z, πₑ=2πₘ−πₙ, τₑ=τₙ+2G(γ(z)−hq), Aₑ=Aₙ+2hq, and add 2hq and 2|hq| to native signed and absolute shear. The reconstructed endpoint resistance fₑ=2fₘ−fₙ uses fₙ=dₙ/c. Thus

    Aₑ−A₀ = F[γ(Uₑ) − fₑ/G],   dₑ=c fₑ,   δₑ = BUₑ − c fₑ.

Here δ denotes cumulative signed slip. The absolute native increment must be taken before radial integration. Inverting R at endpoint age and fₑ gives a diagnostic rate. Midpoint samples alone advance history.

## Equilibrium and energy

The original momentum residual is K₀(Uₙ+z,πₘ) minus ∫(Aₙ−A₀+hq) γ(test) dA minus βₘl. Continuity acts on z. With W=diag(ds), let

    K = K₀ − ∫F γ⊗γ dA,  P = BᵀW/G,  S = cI + BK⁻¹P.
    K Xₑ + P fₑ = βₑ l,   Xₑ=(Uₑ,πₑ).

All profiles here have the same c at every active s. The section derivative is ρ/(h+cρ), with ρ = dR_h/dV including dθₘ/dV. The assembled tangent is K+P diag(ρ/(h+cρ))B. Evaluate shear using ∂ᵣuₜ + ∂ₛuₙ in the rigidly rotated core. Cell mean stress is the intact mean minus the mean of 2G(A−A₀) sym(t⊗n). The local phase is obtained before area averaging. A nonlinear inversion of cell mean F gives a different value.

Native elastic energy relative to the initial state is intact incremental energy G UᵀK₀U/2 (pressure slot zero) plus

    ∫[(τ²−(τ₀+Gγ(U))²)/(2G) + G(A²−A₀²)/(2H)] dA.

Substitution cancels the linear terms and leaves G UᵀK U/2 + Σ ds c fₑ²/2 including the intact term. The compatible initial cohesive part itself is τ₀² ∫ H/G dA /2. With a fixed profile any fixed surface energy also cancels. Pairing momentum with 2Gz gives

    2G βₘ lᵀ z = ΔE + Δt Σ ds fₘV,     Δt Σ ds fₘV = ∫2hq fₘ dA ≥ 0.

The ledger checks these expressions independently. Equilibrium uses the accepted displacement and pressure. No rejected proposal contributes work. This study uses prescribed clocks and reports breaches of the production travel limit without accepting such clocks for comparisons.

## Elimination and feedback

Across an interval inside a load segment, Δβ = βₘ−βₙ = (βₑ−βₙ)/2. Elimination first gives

    S Δf + h V = BK⁻¹ l Δβ,    Δf=fₘ−fₙ=J Δβ − h S⁻¹V.

Independently solve with the locked form L=K+PB/c, i.e. subtract the F-weighted shear variance from K₀, using the F-weighted mean on each cut. Eliminating Δf instead gives Lz=l Δβ+P hV/c. Consequently

    J = B L⁻¹ l / c,   Q = B L⁻¹ P / c,   S⁻¹=(I−Q)/c,
    c (R_h(V)−fₙ−J Δβ) + h (V−QV) = 0.

For a passive trace use Bₚ on the left of L⁻¹. Retain the active P on the right. Its history never contributes a column. Face traces evolve separately along with a third history driven by their mean strain. For crossed diagnostics select J from one profile and Q from another on identical active labels. The resulting work is a rate-and-state trajectory diagnostic with no single underlying elastic energy.

For γ smooth along r and an even F the stress reading g=Gγ has weighted mean

    ⟨g⟩_F = g(0) + w² g″(0) ⟨ξ²⟩_F / 8 + O(w⁴),    ξ=2r/w.

With F₀=0.19746991669237887, the three ratios F/F₀ on [−1,1] are 1, 15(1−ξ²)²/8 and

    1 − 18P₄/13 + 5P₈/13 = (15/128)(1−ξ²)²(165ξ⁴+22ξ²+5).

The factors imply positivity in the interior. The two control maxima occur at ξ²=(11+√176)/55, giving F≤0.338355 there. The taper peaks at 0.370257 or less. All vanish outside the support. Integrating the polynomials gives mean F₀, normalized second moments (1/3, 1/7, 1/3) and fourth moments (1/5, 1/21, 15/91). Thus the normalized constant, linear and quadratic tests give 1, 0 and the respective second moment.

The taper minus flat leading term is −w²g″(0)/42. The control has zero second-order difference. A piecewise FE gradient can jump. Report centered curvature estimates using both radial traces at aligned knots, with spacing w/4 and w/8. A second, exact decomposition avoids differentiating the numerical field. Expand g in Legendre modes gⱼ = (2j+1) ∫gPⱼ dξ/2. Then taper minus flat is −2g₂/7 + g₄/21, and control minus flat is −2g₄/13 + 5g₈/221. The identity holds for integrable gradients. The g₂ contribution includes higher Taylor terms.

## Compliance, admissibility and quadrature

On the constrained divergence-free displacement space, γ²=4Eₜₙ² ≤ 2E:E. Hence K[z,z] ≥ ∫band (1−F)γ² dA. With homogeneous walls and F bounded away from one, the displacement energy is positive. Each squared moment |Bᵢz|² is bounded by ∫ᵢF²/(1−F) dr times ∫ᵢ(1−F)γ² dr by weighted Cauchy–Schwarz. Apply it again in s and take the supremum of |yᵀWBz|²/K[z,z]. Since P=BᵀW/G,

    0 ≤ yᵀW BK⁻¹P y ≤ Σ ds yᵢ² ∫ᵢ F²/[G(1−F)] dr.
    cI ≤ S ≤ diag(∫ᵢ H/G dr)   in the W metric.

The upper bound uses F+F²/(1−F)=H. For x>0, −d log θₘ/d log |V| is x times a weighted mean of values in [0,1] from θₙexp(−x)+h∫₀¹exp(−sx)ds. Differentiating signed A gives ρ≥−hσb/Dc on either branch and a positive slope at rest. Thus hS⁻¹+diag(ρ) is strictly positive if maxᵢ (σb/Dc)∫ᵢ H/G dr < 1. This sufficient condition covers trial speeds as well as accepted speeds. Its failure alone would establish neither nonuniqueness nor instability. Equality F=1 invalidates this argument.

The fitted core consists of affine full band cells. In each, γ is at most quadratic separately in s and r. The locked matrix needs degree four in s, so three tangential Gauss values per column represent the exact polynomial shear and associated linear operator. Interpolate that polynomial to the independently chosen nonlinear integration labels **before** applying W. Normal degrees for Fγ² are at most 4, 8 and 12. Gauss orders 4, 6 and 8 respectively suffice. Evaluate the nonpolynomial H bound with actual weights and compare to high order. In the surrounding bilinear cells check the affine determinant at all corners, use the full inverse Jacobian at each positive integration point and compare Q8 with Q10. Their intact energies are nonnegative without assuming polynomial exactness outside the core. They have no band subtraction.

## From the phase model

The material constructs m=2G Gc α′(0)/(c₀ ℓ C²) with cohesion C=85 MPa, AT1, c₀=8/3, Gc=10,000 J/m² and ℓ=0.0625 m. The degradation owner sets H(φ)=mφ(1+φ)/(1−φ)². Thus m≈0.44291. Inverse mapping uses φ=2H/[m+2H+√(m²+8mH)]. The fourth test profile φ=.25(1−ξ²)² on the same support, zero outside, exercises a frozen partial phase. It does not impose equal ∫F. A prescribed sharp end is a mechanical test idealization. A phase-field specimen needs its own tip profile, surface energy, calibration and admissible initial state. No assertion of fracture equilibrium or propagation is made.

~~~text
source/phase_field/degradation.cc
source/material_model/phase_field_fault/cohesive_curve_history.cc
include/aspect/material_model/phase_field_fault/stationary_cut_history.h
source/simulator/solver/stationary_cut_assembly.cc
benchmarks/growing_fault/stationary_cuts/stationary.prm
~~~
