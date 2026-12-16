# Scope and independent checks of the frozen strip

## Entry, measures and immutable data

The verification plugin extends the ordinary PhaseFieldFault material and supplies a PrescribedCohesiveCurve. It reads the matched AT1 normal section in decimal directly into binary128. ASPECT needs no Python for evaluation or restart. The field generator continues the 15E Q2 donor for 32 increments at four or eight cells per ℓ, ending at U₀ = 48.44761593 µm. Current and previous Bernstein coefficients, the ordered Q4 coordinates and physical weights, t₀, signed shear A₀ and its accumulated variation all come from this donor. The incoming signed native history is A₀ by the zero-resistance loading contract. Initial station travel and absolute native shear are distinct quantities. The old wall offset W₀ = U₀ + 0.5 T₀/G is already present at t = 0. All new displacements are relative to this state.

Use s = x − 0.5 m and r = y − 0.25 m on [0,1] × [0,0.5] m. The horizontal trace has tangent +x and normal +y. The verification branch of CohesiveCurveHistory::curve_at requires two exact centered wall contacts with this orientation. Only a stationary provider supplying a solved section selects this branch. Interior checks remain for the existing routes. StationaryCuts extrudes the full ordered rule including the intact flanks. Along-strike index k = 8i + p in column i identifies a material station. The stationary point index is (k n_y + j)4 + q in row j from below. Each station uses normal weights dr, and ds dr measures physical area. The ASPECT native mapping must reproduce those weights. There is no clipping at the side contacts.

StationaryLayout checks the grid, normal interval, ordered rule and AT1 calibration. StationarySection::initialize checks previous ≤ phase < 1, zero exterior normal traces, native consistency, affine absolute strain, stress moments, integrated slip, upper compliance and the free and constrained phase rows before freezing. The previous obstacle must be respected. Moving the lower bound to the current phase must also leave the projection at that phase. The dimensionless projection defect limit is 5 × 10⁻¹⁰, with 10⁻¹⁰ J/m² for the original normal rows. Initial age is 1 s on every station. The unloaded control alone runs for an additional D = 1/1024 s.

Read the provider and smallest production contracts first.

```text
refactoring/phase-field-fault/results/overnight-matched-sliding/strip.prm
refactoring/phase-field-fault/results/overnight-matched-sliding/strip.cc
include/aspect/material_model/phase_field_fault/stationary_cut_history.h
source/material_model/phase_field_fault/stationary_cut_history.cc
source/reconstructed_fault/stationary_cuts.cc
source/simulator/solver/stationary_cut_assembly.cc
```

## Mechanics and state lifetime

The existing growing-fault step builds CohesiveFaultSystem. The whole-cell Q8×8 rule retains intact elasticity, the Q2/Q1 divergence blocks and the prescribed load. The stationary Q8×4 samples in cache_cut_shapes supply native shear tests γ(v) = ∂ᵣvₛ + ∂ₛvᵣ. The reference adds ∫t₀ γ(v)/G dA to the displacement residual. Each normal cell has mean stress T₀ and zero first stress moment. Thus the first part integrates against the affine derivative just as constant T₀ would, and cancels at interior interfaces. For the second part, t₀ is constant along strike and ∫∂ₛvᵣ ds = 0 on the free tests. The two terms belong to disjoint component rows. ASPECT assembles both and checks their joint free norm. The independent calculation measures them separately.

The weak endpoint equations, with p scaled by G, are

\[
 \int [2\epsilon(v):\epsilon(u)-\tfrac23\,\nabla\!\cdot v\,\nabla\!\cdot u-p\nabla\!\cdot v]\,dA
 +\sum_{k,j,q} ds\,dr\,\gamma(v)[t/G-\gamma(u)]
 -\beta\,l(v)=0,\qquad -\int q\nabla\!\cdot u\,dA=0 .
\]

Here u is the endpoint displacement increment since transfer. Both displacement components vanish on all four walls. Set p = 0 at the bottom left, remove the associated pressure test and check its residual separately by partition of unity. The x load at peak is 2.46 × 10¹⁰ r exp(−[(s/0.24)²+(r/0.08)²]/2) N/m³ with lengths in metres. The functional l divides by G. The y load is zero. Linear interpolation through (time/D, β) = (0,0), (4,.9), (8,1), (9,1), (13,0) determines the body force at both stage times.

Write d for damage and A for the recoverable engineering shear. At every native point, H = md(1+d)/(1−d)², F = H/(1+H), m = 2G K_f/C², K_f = 60 kPa, C = 85 MPa. G = 80/3 GPa. Fixed d gives
\[
 t=t_0+G[\gamma(u)-(A-A_0)],\quad GA=H(t-f),\qquad
 A-A_0=F(\gamma(u)-f/G).
\]
At intact points H = 0, A = 0. The station inventory ∑dr [F(t/G+A)−A] equals cf, with c = ∑ dr F/G. This supplies the diagnostic endpoint resistance.

At h = Δt/2, assemble_stationary gathers moments with dr, reduces them over cell owners, calls the shared signed return and assembles the transpose load with area weights. The Newton unknown for velocity rows is h times midpoint velocity. Midpoint pressure is scaled by G. For a fixed parent the midpoint equilibrium is the average of the two endpoint equations, including the previous residual. Station::endpoint uses the returned midpoint rate Vₘ to advance age, signed slip and total variation. For the native history recover_sample advances t and A, signed shear and the sum of absolute shear increments. Mixing a cell mean into this step would erase the within-cell moments. The rate-and-state parameters and exponential age rule are those in the reversal test, with a varied between .0137 and .009.

Only the converged endpoint becomes a trial for ASPECT acceptance. Endpoint pressure is 2pₘ − pₙ. The trial remains disposable through the timestep manager's veto. Publication writes DG mean stress and the actual Bernstein phase polynomial for inspection. The provider records accepted results through post_accept_timestep. The ordinary history postprocessor exports native samples and stations. The archive keys the immutable reference including both traces, rule and histories, geometry and load. Physical cell IDs and station order survive repartition. No mesh change, evolving geometry or damage solve is enabled.

## Independent mixed elimination and bound

The Python calculation assembles Cartesian tensor basis values and derivatives independently. It shares the prescribed donor and the earlier Python signed-law routines. Let K₀ be the intact scaled displacement stiffness, Bₖu = ∑dr Fγ(u), P = Bᵀ diag(ds)/G and Cₚ the negative weak divergence matrix. Use zero pressure entries in the load and coupling. Factor once per grid,

\[
 K=\begin{pmatrix}K_0-\gamma^T\mathrm{diag}(ds\,dr\,F)\gamma&C_p^T\\ C_p&0\end{pmatrix},
 \qquad S=\mathrm{diag}(c)+BK^{-1}P,\qquad J=S^{-1}BK^{-1}l .
\]

The superscript −1 denotes solves. With W = diag(ds), W¹ᐟ² S W⁻¹ᐟ² is symmetric positive definite. Solve
\( S[f_m-f_n-J(\beta_m-\beta_n)] + h V_m=0 \)
in the signed asinh velocity coordinate, update fₑ = 2fₘ − fₙ and recover (u,p) = K⁻¹(βₑ l − P fₑ). The independent reference sets the self-equilibrated initial resultant to zero only after testing both terms. The audit also reconstructs the full uncondensed weak rows directly from ASPECT endpoint stresses and nodal fields at every accepted time.

The Q2 shear square has degree at most four along either axis, so the two positive tensor rules integrate the same quadratic form. The independent test compares all entries of the two discrete shear Gram matrices, including both off-diagonal blocks. On the incompressibility kernel, the remaining normal-strain quadratic form is nonnegative. For a traction vector g the displacement part z of K⁻¹Pg therefore satisfies

\[
 \sum ds\,dr(1-F)\gamma(z)^2 \le g^T W Bz/G.
\]

Cauchy–Schwarz in the same measure bounds the feedback by
\(g^T W Bz \le \sum ds\,g_k^2 \sum dr\,F^2/[(1-F)G]\).
Adding c gives the upper bound maxₖ ∑ dr H/G. This argument uses the full sampling measure. For weakening require that bound times σb/D_c be below one, covering all trial rates. The signed local denominator check remains active. A rank may contribute exactly zero compliance before reduction.

Relative bulk storage is G uᵀK₀u/2 plus the area sum of
\(t_0\gamma(u) + [t^2-(t_0+G\gamma(u))^2]/(2G)\).
The reference work term is retained in both implementations. Add G(A²−A₀²)/(2H) where H > 0, zero otherwise. Surface energy stays fixed. Check the change against G βₘ lᵀ(uₑ−uₙ) less the frictional work. The independently evaluated area sum of fₘ(Aₑ−Aₙ) equals the line sum of fₘ Vₘ Δt. Work and storage are J/m out of plane. ASPECT checks free mechanics at 10⁻¹³ m, endpoint norm below 2 × 10⁻¹² in its scaled rows, inventory below 10⁻¹⁸ m, local and integrated rate errors below 10⁻¹⁴ s⁻¹ and m/s, signed work mismatch ≤ 10⁻¹¹ max(10⁻¹², |work|) and energy imbalance below 10⁻⁵ J/m.

## What the frozen phase prevents

At the endpoint set the lower obstacle to the current d. For any admissible nonnegative Bernstein test v the unfrozen residual must be nonnegative. At fixed effective stress τ = t − fₑ the rows are

\[
 \int [K_f-H'(d)\tau^2/(2G)]v+2K_f\ell^2 \nabla d\cdot\nabla v\,dA
 +2K_f\ell^2\sum_e\int_e [90[d][v]/h_e-\{\partial_n d\}[v]-\{\partial_n v\}[d]]\,ds .
\]

Here ℓ = 0.0625 m, hₑ is cell width normal to an interior face, and the jump is minus trace less plus trace. H′ = m(1+3d)/(1−d)³ remains m at intact points. Both consistency terms and the penalty are included. Vertical faces contribute zero because d is independent of x. Side flux is natural. Only the exterior normal traces are prescribed. The per-cut residual in J/m² omits the x test. Tensor Bernstein testing integrates it along strike with ds before testing signs, yielding J/m. The diagnostic threshold is the normal tolerance times Δx/3. Also report rows below −10⁻⁶ after division by K_f Δx Δr/9. Neither threshold changes ASPECT.

A second check differentiates the full two-dimensional potential with a complex perturbation in a reproducible, nonnegative discontinuous direction, including x gradients and all interior faces. Holding τ fixed isolates the required partial derivative. An isolated wrong-stress calculation sets fₑ = 0 to measure the effect of dropping the resistance. No phase coefficient is changed in a simulation.

## Why the hold is stationary to roundoff

Four steps with zero displacement retain exactly the reported slip, travel and phase. The first changed exported stress is at normal cell 16, Q4 point 3 on the coarse grid and cell 27, point 2 on the fine grid, using zero-based indices. At most 7.451 × 10⁻⁹ Pa separates the exported stresses.

For an independent 55-digit decimal check, define I = F(t/G + A) − A pointwise. At zero strain and negligible station speed the force is f = ∑dr I/c. Here |hV/c| is below 3 × 10⁻³⁶ Pa. Inserting the donor values gives f ≈ −1.064 × 10⁻⁹ Pa with the original wide modulus and −3.785 × 10⁻⁹ Pa with its ASPECT double representation. Thus there is already a small local mismatch in the incoming discrete values. The first half increment q = I − Ff/G is at most 7.02 × 10⁻²⁰ in magnitude. Then tₑ = t − 2Gq and Aₑ = A + 2q give Iₑ = I − 2q. This preserves the integrated inventory and reverses the local discrepancy. The absolute counter still adds 2|q| per step.

The hold table compares those predictions directly with all reported native points. Every odd-step export agrees. On even steps the only mismatch per cut is a binary64 rounding tie. In the coarse case A₀ at (17,3) lies within 4 × 10⁻⁴² of the midpoint between its two printed neighbors. On the fine grid t₀ at (33,1) is exactly halfway. The test requires adjacent doubles and verifies the midpoint against the original printed coefficient. The accumulated absolute change stays below 5.43 × 10⁻¹⁹ through the tested hold. This experiment gives no long-time drift bound. No values were snapped or reset.
