# Transverse friction · scope and tests specified before calculation

Start at 2a81420f38b97dcdedd246a29bfd099b6aba1a45. These are isolated, serial experiments for the supplied notes. No FE solver, material, age at birth, acceptance rule or parameter changes. No cycle inference.

## Section test

On a straight formed strip use orthonormal coordinates (s,z) in metres. Pull signed Cartesian Q1 shear rates q (1/s) to quadrature on full normal cuts. Split cuts at cell faces. Use a reduced constant in z on each cut and arbitrary tests per cut with positive along-strike quadrature lengths. With T the normal integral of basis functions in m and D the diagonal along-strike measure, solve diag(∫w dz) V = Tq. Use independently normalized positive w (1/m). Check the actual rates, the adjoint load TᵀDf and virtual work (W/m) for arbitrary variations against direct volume quadrature and analytic integrals. Include redistributions with sign changes, a stationary patch, oblique angles, shifts, refinement and a wrong pointwise or measure choice. Test exact strong element constraints separately for locking. No extrapolation between sampled sections or conclusion about branches.

## Stack test

Prescribe physical inelastic speed U=1 nm/s. Take compression 50 MPa, fixed orientation, constant shear modulus G and frozen profile. Use the regularized positive friction R including radiation and ageing constants in the notes. For layer lengths Δz, set αᵢ = χᵢ Δzᵢ, W=Σαᵢ. Use

~~~text
Σαᵢ Vᵢ = U,      t = R(Vᵢ,θᵢ) + Kᵢ sᵢ,
dsᵢ/dt = Vᵢ,      dθᵢ/dt = 1 − Vᵢθᵢ/Dc.
~~~

Here t on the left is total shear (Pa), time in derivatives is in seconds, K in Pa/m, s local accumulated slip (m), V positive (m/s), θ positive (s). Slips and initial elastic offsets start at zero. For equal K subtracting the same KUt from every shear gives the notes' difference test. Keep physical shear in the energy balance. Start from common age Dc W/U before imposing opposite fractional offsets on opposite flanks. For nonuniform K this is only an initial condition. Also run unperturbed monotone loading. Rebuild every stage from the integrator state, publish only successful trajectories. Compare at common physical times. No Maxwell creep in these stacks.

* Set H=1/g−1. Exact discrete I=ΣH Δz on participating layers, χ=H/I and K=G/I. Compare K=0 isolation and a single age and speed with the same integrated elastic spring. For the shared spring only, q=χU follows from uniform initial shear offset, elastic isostress and common friction. Never impose this shape in the section test.
* Reconstruct the old obstacle and its stationary-profile lookup I(ψ), using χ=H/I(ψ) and K=G/I(ψ). Check lower bound, sign of residual and complementarity. Compare against the true continuous integral and isolate sampling and extension errors. Check the reaction on a constant and the bending penalty on an affine field.
* Use the frozen positive-slip specialization of Fei et al., χ=(1−g)Γ, K=GgΓ. Keep W as measured, even for unit-integral Γ. Check both positive and vanishing center stiffness. Test local mixture and strain increments independently, including the Appendix age discretization.

Measure inelastic slip S=Σαᵢsᵢ, work ∫t dS, dissipation Σαᵢ∫R dsᵢ and recoverable increment Σαᵢ Kᵢ sᵢ²/2 in J/m². Check the wall displacement from total strain after subtracting L Δt/G (L strip width, Δt shear change) and add L Δ(t²)/(2G) for the elastic part of wall work. Vary normal sampling and timestep. Compare growth of the odd component to the linear spectrum only on uniform backgrounds. Require independent two-layer agreement, perturbation reversal, zero seed, damping and closure under time refinement. Distinguish any loss of numerical resolution from physical stabilization.

## Historical evidence

Trace actual inputs, version and output through the August material update. Compare a measured local increment tangent against the frozen elastic scale and a direct derivative. Keep version conflicts and incomplete provenance visible. Neither a local tangent nor an archived pattern identifies the cause of global BP3 behavior.
