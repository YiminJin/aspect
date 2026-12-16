# Stage 16A experiment contract

Reviewed base `bfde30c46156c40541e21dcd9b5ba80be485f589`. Only a serial verification driver and independent calculations. Keep the ASPECT run frozen. All evolving states are private to the driver. Use the Stage 15F 1 × .5 m aligned slab, eight stations per column, Q4 through each normal cell, positive weights ds, dr, dS = ds dr, Q8 × Q8 whole-cell loading and intact elasticity. Match the wide AT1 donor after 32 increments with ℓ = .0625 m, G = 80/3 GPa, Kf = 60000 Pa, m = 2G Kf/(85 MPa)², arrival U = 48.44761593 µm and age 1 s. Zero incremental wall displacement, pressure datum at the bottom left. D = 1/1024 s. Run to T = D/16 with β = .9 t/(4D), also hold at β = 0 from transfer. No changes to the centerline, material labels or measures.

## Unknowns and rows

At a stage take the total Q2 displacement u relative to transfer in metres, Q1 pressure scaled by G, coefficient increments b above the original Bernstein vector and reaction f in Pa at each station. Trial coefficients d = d₀ + b must stay below 1. Prescribe intact top and bottom traces only. All other rows, including zeros, start in the obstacle problem. Use natural side fluxes. In plane strain let γ(u) = ∂ᵧuₓ + ∂ₓuᵧ. K₀ is the intact stiffness divided by G using 2 ε:ε − 2 div²/3, C is negative weak divergence and l is peak body load divided by G. Retain the prestress term. At the native points,

\[
 Z=t_n/G + A_n + \gamma(u-u_n),\quad y=Z-f/G,\quad
 H=m d(1+d)/(1-d)^2,\quad F=H/(1+H),\quad A=Fy,\quad
 t=G(Z-A),\quad \tau=t-f.
\]

Equivalently Z = t₀/G + A₀ + γ(u). The local increment includes (F−Fₙ)(Zₙ−fₙ/G), even if the station is locked. The mechanical rows are K₀u + Cᵀp − βl + γᵀ diag(dS)(t₀/G − A + A₀) = 0 and Cu = 0. Each reaction imposes ∫(A−Aₙ)dr = δU. First solve that static control with δU = 0 at each endpoint and lower obstacle dₙ. It has no frictional interpretation.

For signed A use σ = 70 MPa, a = .0137 or .009, b_RSF = .010, μ₀ = .75, Dc = 1 µm, V₀ = 1 µm/s and damping 4203173.4 Pa s/m. For h = Δt/2 set δUₘ = h Vₘ and δUₑ = 2h Vₘ. With x = |Vₘ|s/Dc compute θ(s) = θₙ exp(−x) + s(1−exp(−x))/x from the same parent, with the continuous rest limit. At the midpoint impose
\[
 f_m=\sigma a\,\mathrm{asinh}\!\left(\frac{V_m}{2V_0}
 e^{[\mu_0+b_{\rm RSF}\ln(\theta(h)V_0/D_c)]/a}\right)+\eta V_m.
\]
At the endpoint solve compatibility again. Invert instantaneous friction at fₑ and θ(2h) for diagnostics only. Integrate slip and variation directly from Vₘ, with additional counters kept separate from the inherited totals. Report native signed redistribution and the variation over both substeps separately from net station travel. For the static control count endpoint changes.

At each trial recompute c = ∫F dr/G and g = ∫(FZ−Aₙ)dr. Solve h V + c f = g at midpoint and c f = g − δU at a prescribed endpoint. At constant parent,
\[
 \delta f=k\int [F\gamma(\delta u)+F' y\,\delta d]\,dr,\qquad
 k=R'_m/(h+cR'_m)\ \text{or}\ 1/c.
\]
The derivative of the aged resistance includes θ(h). The second column includes the variation of c. Check positive c, the signed local denominator and the fixed-phase weakening bound σ b_RSF ∫H dr/(G Dc) < 1 on each trial. This bound alone says nothing about stability after adding free damage rows.

## Irreversible rows and work

Use the full DG surface energy in J/m out of plane
\[
 \Gamma=K_f\{\int [d+\ell^2|\nabla d|^2]\,dS+
 \ell^2\sum_F \int_F [90[d]^2/h_F-2\{\partial_n d\}[d]]\,ds_F\}.
\]
Here h_F is the cell extent normal to the face. Include both orientations, all consistency terms and both traces. At a free test N,
R = Γ′ − ∫N H′τ²/(2G) dS = Γ′ − G∫N F′ y²/2 dS vanishes. At a lower test R ≥ 0, including H′(0) = m. The Jacobian uses δA = F δy + F′ y δd, δR/G = Γ″δd/G − ∫N(F′ y δy + F″ y²δd/2) dS. Use dₘ ≥ dₙ and dₑ ≥ dₘ as the proposed staged obstacle. A later solve may use the previous active rows as a guess only. No clipping, phase repair or preselection of a damage region.

This is the fixed-frame elastic restriction of 9D M with stage-wise irreversibility. Its nonlinear F invalidates the fixed-phase reflection of t, A and f used by the frozen solver. Phase has no assigned time derivative. Check whether two solves per step change the static endpoint sequence under refinement. A retry starts from the unchanged complete parent. Publish the new endpoint once only after both stages and checks succeed.

For bulk storage use G uᵀK₀u/2 plus ∫[t₀ γ(u) + (t² − (t₀+Gγ(u))²)/(2G)] dS. Add spring ∫Hτ²/(2G) dS and Γ, measuring changes from transfer. The average of the endpoint force vectors gives W = G(βₙ+βₑ)lᵀ(uₑ−uₙ)/2. From ΔA = Hₑτₑ/G − Hₙτₙ/G the product rule gives
\[
 W-\Delta E-\int f_m\Delta U\,ds
 = \int (\bar f-f_m)\Delta U\,ds
   +\int\tau_n\tau_e \Delta H/(2G)\,dS-\Delta\Gamma .
\]
Verify each term. The finite-step defect on the left need not vanish. Compare against subdivision and isolate errors in the identity. Check raw moving rows and wrong lower signs below 10⁻¹⁰ Δx/3 J/m, mass-scaled projection below 5 × 10⁻¹⁰, physical free norm below 10⁻¹³, integrated compatibility within 10⁻¹⁵ m and identity within 10⁻⁹ J/m. The tiny directly integrated slip requires a separate relative check. Preserve scientific failures and distinguish work accuracy from these algebraic checks.
