# Stage 15D · Discrete contract

Use SI, energies per unit fault area. No viscosity, advection, body force or rotation. The interval is [−4ℓ,4ℓ] unless testing wall distance. Its length is L. Tangential shear is uniform along strike, the normal displacement and pressure work vanish. A is recoverable engineering shear, T the wall reaction and t the local oriented stress. G=80/3 GPa, Gc=10⁴ J/m², C=85 MPa and ℓ=0.0625 m. With AT1, α(φ)=φ, c₀=8/3, Kf=Gc/(c₀ℓ)=60 kPa, m=2GKf/C², H=mφ(1+φ)/(1−φ)², F=H/(1+H). The intact limit has zero recoverable shear and storage and finite drive m(t−f)²/(2G).

## Obstacle and verification

Use discontinuous quadratic Bernstein coefficients D with both traces on each interior face. Prescribe the exterior traces as zero. Fold reflected rows only for the solve. The last accepted coefficients are the lower obstacle, the initial loaded obstacle is zero and the singular upper value one is never reached. A positive guess, a trial and a rejected step leave the obstacle unchanged. Publish a new immutable parent only after checking every original interior row, including the two center traces. A lower row requires R≥0, an upper row R≤0 and an interior row R=0.

    EΓ/Kf = ∫(φ+ℓ²φᵣ²)dr + ℓ² Σ (90 [φ]²/hc − (φᵣ⁻+φᵣ⁺)[φ])
    R = Kf (M+KD) − ∫ N H′(φ)(t−f)²/(2G) dr

Here hc is cell width, [φ]=φ⁻−φ⁺, M=∫N dr and K is the Hessian of EΓ/Kf. Penalization is 10(2+1)². Use the Stage 9B limits 5×10⁻¹⁰ on the mass-scaled projection and 10⁻¹⁰ J/m² on free and wrong-sign physical rows. Check energy, unilateral increments, fixed-parent directional derivatives, signed row work, both traces and support sensitivity. Verify equilibrium before transferring. Keep actual quadrature for local and line data. Check the native and assembled endpoint equations and physical work, with the 9D stationary travel target 10⁻¹² m. Unfreeze only in the independent obstacle calculation.

For the stress-free test use x=|r|/ℓ. On x<1 the quartic obstacle has 1−2φ₀″=3−6x². A positive variation in (1/√2,1) lowers the energy. A free interval has φ″=1/2 and must meet zero with zero slope, giving φ=(a−x)²/4. Tangency at b gives a−b=1−b²=2b(1−b²), hence b=1/2 and a=5/4. The difference above the obstacle is nonnegative, the joined slopes are continuous and the remaining contact reactions are nonnegative. Convexity and fixed walls give uniqueness. Integrating both sides gives E₀/Gc=11/70 and EΓ/Gc=2773/17920. For the discrete obstacle interpolate at cell ends and midpoint, converting to Bernstein control values. Coefficient bounds imply a pointwise inequality against this interpolant. Check the interpolation error against the analytic obstacle separately.

## Recoverable slip

Under prescribed U=∫A dr>0, zero resistance and uniform stress, minimizing ∫GA²/(2H)dr gives I=∫H dr, T=GU/I, t=T, A=Ht/G. The drive Y=H′T²/(2G) uses H′=m(1+3φ)/(1−φ)³. With b=∫N H′dr the phase tangent is

    Kf K − T²/(2G) ∫ NNᵀ H″dr + T²/(GI) bbᵀ.

The last term comes from δT=−T bᵀδD/I. At the virgin end use T→C from positive U for work only. The slip work ∫T dU includes surface and spring storage. Wall work additionally includes bulk storage. Unloading with retained phase follows a different branch.

The first integral on a free interval meeting intact rock smoothly is φₓ²=φ−(T/C)²H/m. Symmetry gives T/C=(1−d)/√(1+d) at peak d. Use this relation only to compare with a slip-controlled calculation. Integrate in φ=d cos²α to remove endpoint singularities, then invert U(d). The reference does not specify a contact set, peak or traction to the FE solver.

## Discrete equilibrium and the transfer

The stress-free reference for the virgin section is intact rock. Its top wall is free under slip control. The wall offset Δ is an output. Under the signed hold, both walls remain at their incoming positions. There is one invariant line value per unit strike. No exterior host extension is needed because the section already contains the intact flanks.

Let ξ∈[−1,1] be the cell coordinate. The Q2 tangential displacement is continuous with an affine derivative per cell. The two stress moments are equivalent to the free Q2 momentum rows with a single common T. Use the Stage 9D solution

    ⟨p⟩=1,  ⟨ξp⟩=0,  (1+H)p affine in ξ,  J=∫Hp dr
    T=f+GU/J,   t=f+p(T−f),   A=Hp(T−f)/G,   Δ=U+LT/G.

Here f is the single resistance, zero on the elastic branch. For the uniform-stress reference p=1 and J=I. For a compatible Q2 state, differentiating the two moments gives δJ=∫H′p²δφ dr. Use b=∫N H′p² dr, J in place of I in the rank-one term, and differentiate the two local moments in the H′p² term. At load or unload the mean traction satisfies

    Ebulk + Espring = TΔ/2                   (f=0)
    Espring + ∫(t−T)²/(2G) dr = TU/2.

Indeed ∫p(1+H)p = ∫(1+H)p = L+J by the affine moments. The small stress variance matters for work. Test ΔEΓ+ΔEbulk+ΔEspring against ∫T dΔ, adding L(T²−Told²)/(2G) to the trapezoidal slip work. The first wall-work ledger includes the intact loading to the virgin threshold. Phase reaction work is R·δD on the full slab.

**Independent stationary operator.** Write Dᵤ for the physical derivative matrix on shared Q2 nodes with bottom displacement pinned. With quadrature W=diag(dr), form

    Kᵤ=Dᵤᵀ W(1−F)Dᵤ,    B=Fᵀ W Dᵤ,    P=Bᵀ/G,    c=∫F/G dr
    Kᵤ u + P f = e_top T/G,    U=B u−c f,    q=Kᵤ⁻¹ e_top.

Compute q by a sparse global solve. Then Bq=J and q_top=L+J. These identities follow by substituting Dᵤq=(1+H)p. With y the nodal distance from the bottom, Kᵤy=e_top−Bᵀ, hence u=[(T−f)q+fy]/G. At fixed walls eliminate only interior rows i. The scalar compliance is

    S=c+Bᵢ (Kᵤ)ᵢᵢ⁻¹ Pᵢ = LJ/[G(L+J)].

This S, c and I/G have different meanings. For the nonzero f check the elastic storage is G uᵀKᵤu/2 + c f²/2. The work adjoint satisfies f Bv=∫f F Dᵤv dr for any virtual displacement v. The bound (σb/Dc)I/G<1 is sufficient on the stationary geometry under the positive-measure elastic assumptions in Stage 15C. On this slab all weights are positive, the intact energy uses the same points, and the shear test is the entire deviatoric energy. Weighted Cauchy–Schwarz bounds the compliance by c+∫F²/[G(1−F)]dr=I/G. A failed estimate cannot establish loss of uniqueness.

**Reference mapping.** Retain each native r, dr, t, A, both phase traces and the current and previous Bernstein coefficients. The source also records ∑|δA| and ∑|δU|. Initial signed shear and slip on this frictionless history equal A and U. Incremental counters measured from transfer have zero initial value. With no physical clock on that history, assign θ=1 s only when testing the signed hold. Initial resistance is zero. The incoming engineering strain is Z=t/G+A. Project it to affine derivatives by its mean and first moment and integrate from the bottom to the Q2 midpoint and end nodes. Check the pointwise remainder Z−Dᵤu.

For a matched Q2 section that remainder is roundoff. With uniform stress it generally persists. Retaining the native reference and using only Q2 increments preserves incoming balance, including the non-affine reference strain. Replacing that reference by a Q2 displacement measured from virgin rock is a different calculation. A mass projection need not satisfy momentum. Solving the two moments restores momentum but changes t and therefore the unfrozen phase rows. If the incoming lower bound is physical, it cannot be discarded to make the two discretizations agree.

**Endpoint checks.** For h=Δt/2 and midpoint displacement increment z set

    g=F(tₙ/G+Aₙ)−Aₙ,    hqₐ=g+F(Dᵤ z−fₘ/G)
    (Kᵤ z+P fₘ)ᵢ=−[DᵤᵀW(tₙ/G−g)]ᵢ,    hV=∫g dr+Bz−c fₘ
    tₑ=tₙ+2G(Dᵤ z−hqₐ),   Aₑ=Aₙ+2hqₐ,   fₑ=2fₘ−∫g dr/c.

Here qₐ is the normal distribution of engineering shear rate. Integrate signed and absolute increments separately. At intact points F=A=qₐ=0 exactly. No division by H enters their storage. Eliminate z to solve hV+S Rₕ(V)=∫g dr+Bz_free. Use the Stage 15C signed law and age evolution from one parent with a=.009, b=.010, σ=70 MPa, μ₀=.75, V₀=1 µm/s, Dc=1 µm and η=4.2031734×10⁶ Pa s/m. Advance age by h for resistance and 2h for the endpoint. Test both original momentum rows, inventory, line versus area work and phase retention. The weakening hold is restricted to sections passing the sufficient test.

For the independent frictionless check hold the obstacle fixed, solve δu=q δU/J and update t,A with δA=F Dᵤδu. Compare to the section at the same U. On a matched state at fixed D, t scales like U, so every previously free row with positive drive becomes negative immediately above the previous maximum. Compute the rows directly also for a nonzero reference offset. Report bisection of the raw sign and of the original wrong-sign tolerance separately. The stepwise comparison re-solves the obstacle from the same immutable D on both sides of the observed crossing.
