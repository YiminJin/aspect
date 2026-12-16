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
