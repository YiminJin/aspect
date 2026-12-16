# Admissible stationary return before opening the guard

The Stage 13B contract and Stage 14 equations apply. Work in SI with z = h uₘ, h = Δt/2 > 0, pₘ/G, engineering shear γ = 2 t·E n, E the three-dimensional deviator of the plane-strain symmetric gradient. Hold fixed the sharp phase, all labels and the accepted parent (including age) throughout Newton, line search and each vetoed trial. The full width w, fraction F ∈ (0,1), shear modulus G, compression σ > 0 and scalar law are uniform. K₀ includes 2E:E and the negative divergence pair. Eliminate pressure with the gauge fixed, or equivalently restrict the velocity block to the discrete divergence-free subspace with zero wall values. All inverse energy arguments below refer to this subspace.

## Signed return

For positive v = |V| let x = hv/Dc and θ = θₙ exp(−x) + h ∫₀¹ exp(−sx) ds. The probability measure obtained by normalizing the two terms has an atom at 1 and density proportional to h exp(−sx). Thus p = −v θ′/θ = x times its mean s, between 0 and x. In code v θ′ = [θₙ(1−x)+h]exp(−x)−θ. With Z = v exp[(μ₀+b log(θ V₀/Dc))/a]/(2V₀), R = sign(V) σ a asinh(Z) + ηV. Differentiation on either open half-line gives the same even slope

    vρ = σ (Z / hypot(1,Z)) (a−bp) + ηv.

At zero R is odd and differentiable. Its derivative is η + σa exp[(μ₀+b log((θₙ+h)V₀/Dc))/a]/(2V₀), positive for finite representable inputs. For a>0, b≥0, η≥0 the bound ρ ≥ −hσb/Dc follows without a speed restriction. The local equation hV+cR = d+Bz has derivative h+cρ. The derivative of its returned traction with respect to free displacement is ρ/(h+cρ). The denominator must stay positive even when the numerator is negative. The positive-speed bracket is [0, |d+Bz|/h]. Only acceptance advances age by the full Δt from θₙ, with slip Δt V, travel Δt |V| and dissipation Δt Σ ds RV.

## Bulk and uniqueness

Set W = diag(ds), Bz = ∫ F γ(z) dr, c = Fw/G, P = BᵀW/G and K = K₀ − ∫band F γ⊗γ dA. The stationary assembly subtracts the inelastic shear change in momentum. The upper border is P and the lower border is −diag(ρ/(h+cρ)) B with identity on the cut block. Its condensed tangent is K + P diag(ρ/(h+cρ)) B. The known prestress and parent offset affect only the right side.

The fixed Cartesian Q2 cells have affine maps. The volume rule Q8 is exact for elastic energy. Each physical shear product has total degree at most six, hence Q4 integrates in r. Segment endpoints vary affinely within each projected panel, giving degree at most seven in s after integration. Q8 integrates that result and the products of the normal moments. The interior rectangle covers a subset of the domain once, with positive dr and ds. The physical area is ds dr, never a second width factor. With t orthogonal to n, γ² = 4 Eₜₙ² ≤ 2 E:E. Consequently for all admissible z,

    zᵀKz ≥ (1−F) zᵀK₀z,
    ‖Bz‖²_W ≤ F²w ∫band γ² dA ≤ F²w zᵀKz/(1−F).

The second bound uses Cauchy–Schwarz separately on every full cut. Homogeneous walls exclude rigid displacements. Thus W¹ᐟ² S W⁻¹ᐟ² for S = cI + B K⁻¹ P is symmetric with spectrum in [c, c + F²w/(G(1−F))] = [c, c/(1−F)]. The stage residual after elastic elimination is hV + S R(V) minus known data. Left multiplying by S⁻¹ gives a W-self-adjoint derivative with lower bound

    h S⁻¹ + diag(ρ) ≥ h [(1−F)/c − σ b/Dc] I.

If cσb/Dc < 1−F, both this bound and h+cρ are strictly positive. Strong monotonicity and coercivity of the finite-dimensional continuous residual give one return. This statement concerns the discrete equations. Newton convergence, arithmetic range, stability of a physical history and mesh resolution require their own checks. The previous a>b branch is preserved under its existing assumptions. No such proof is invoked for moving labels, varying phase, finite relaxation, damage growth or the transported mass matrix.

For the prescribed case, c = 0.9256402345 µm/MPa and 0.6479481641 < 0.8025300833. The new guard must use the actual inputs, including full width, F and G. An accepted travel bound cannot replace it. The independent weighted eigenvalue, quadrature and scalar checks are in the accompanying tables. The scalar controls use c = 10⁻¹² m/Pa and h = 0.5 ms to exercise a different compliance and both signs. The reduced solver measures velocity in µm/s and traction in MPa. Its coordinate uses 2 exp(−0.75/a) in both inversion and Newton and its Jacobian is S diag(df/dx) + h diag(dV/dx). Direct dense solves test the accelerated corrections. No division by the aged traction slope is necessary.
