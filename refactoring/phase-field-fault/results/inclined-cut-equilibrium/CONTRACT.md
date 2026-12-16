# Stage 13B contract before equilibrium runs

Baseline d52e6077d12d7eeb70b577fd4d404cffb241e900. In the private build the Simulator calls the inclined mechanical step from the iterated Newton scheme, after static temperature. ASPECT owns the clock, repetition, FE solution and checkpoint. The material owns the accepted displacement and endpoint pressure, native oriented stresses, recoverable and cumulative signed and absolute shear, ages, cut slip and travel, stored energy and cumulative work. A candidate is provisional until post_accept_timestep. No transport or moving mesh. Save and load accepted data only, in invariant physical order. The 12D Cartesian route remains separate.

Use the 13A centered 30° geometry, fixed F=H/(1+H), B=1, h=Δt/2, z=h u in m, π=p/G. Canonical order is x-fast Q2 pairs then Q1. Zero wall values and one pressure datum at (0,0). K₀ contains the intact plane strain deviatoric elasticity and the negative pressure-divergence pair. Full-cell tensor Q8 integrates the force on the unit square. β in Pa/m² multiplies the scaled unit load l. No cut samples enter l. The balanced uniform 95 MPa shear does zero free-row work. With Uₙ the accepted displacement, test

    K₀(Uₙ+z,πₘ) − ∫(aₙ−a₀+hq) γ(test) dA − βₘ l = 0

in momentum and −∫p_test div z = 0. For each cut Bz=∫Fγ(z)dr, d=∫[F(τ/G+a)−a]dr and c=∫F/G dr. Solve hV+c f=d+Bz with f=R(V,A_h(θ,V)) using the Stage 12D signed A arithmetic. One collocated age, no interpolation. hq=F[(τ−f)/G+a+γ(z)]−a. The derivative is

    K = K₀ − ∫ F γ⊗γ dA
    J = K + Bᵀ diag(ds ρ/[G(h+cρ)]) B,  ρ=Rᵥ+R_T Aᵥ .

For the endpoint use Uₑ=Uₙ+2z, πₑ=2πₘ−πₙ, fₑ=2f−d/c and test K(Uₑ,πₑ)+Bᵀ diag(ds) fₑ/G−βₑ l separately. Publish τ+2G(γ−hq), a+2hq, signed and absolute increments 2hq and 2|hq|, cut increments Δt V and Δt |V|, and A_Δt. Check normal rate, dₑ=d+2(Bz−hV), line versus area work, local balance, and whole-domain body work against the change in elastic and cohesive energy plus Δt ∑ds fV. Use Pa, m, s and J/m out of plane. Storage is relative to the compatible initial state. No work from an extra station solve.

## Comparison budget

Before comparing any C++ trajectory, retain the 12D free ℓ² test 10⁻¹³, direct linear residual ceiling 8×10⁻¹³, local rate check 10⁻¹⁴ s⁻¹ and work gate 10⁻¹¹ max(10⁻¹²,|work|) J/m. Each endpoint residual is twice the stage error minus its parent's with roundoff. Check against the 12D 2×10⁻¹² row guard and report actual norms. Energy error includes G times the displacement increment paired with residual and continuity errors. Report that scale separately. Centered differences must reach relative 10⁻⁸ with a step sweep. Compare only like stages and pressure gauges.

Use the independent reduced model in μm and MPa with a section residual at most 10⁻¹¹ μm. The bulk inverse amplifies row errors, particularly at a point pressure pin. Before inspecting field differences measure the inverse response to the actual free residual, including its sign. Replay those perturbations in the independent elimination to separate solver error from equation error. For the unperturbed path compare absolute peaks to that propagated effect plus arithmetic allowances of 10⁻¹² m in displacement and travel, 10⁻⁶ m/s in velocity, 1 Pa in pressure and force, 10⁻⁷ s in age and 10⁻⁶ J/m in work. These conservative arithmetic guards allow subtraction of O(100 μm) displacements at short durations and stress recovery with G=80/3 GPa. Report the observed errors and finer spatial and temporal differences regardless. An identical same-rank parent and retry should reproduce byte for byte. For changed ownership compare with the physical budgets and report clock differences.
