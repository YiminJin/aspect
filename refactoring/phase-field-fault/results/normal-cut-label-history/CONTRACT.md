# Stage 12C · Contract before changing the private solver

The Stage 12B baseline is `bcf9bb8926401dac14801e08f3891a5d2a00804f`. Its archived stationary horizontal band, weak loading, elastic B=1, frozen material frame and phase, L, signed A, endpoint M, gates, age sampling and wide cut arithmetic stay fixed. R0 is separate. Only the recovery of the rate that advances each pre-existing station age changes between the two experiments.

With half duration h (s), half displacement z (m), P=sym(tangent ⊗ normal), engineering γ=2 ε(z):P, old shear traction t (Pa), and engineering recoverable shear a, the point law gives
h q = F(t/G+a+γ−f_m/G)−a. Here F=H/(1+H), f_m is the signed midpoint resistance in Pa, q is in s⁻¹. Integrate through the band in dy, with c=∫F/G dy (m/Pa), I=∫F(t/G+a) dy, U=∫a dy, δI=∫F γ dy (m). Then

    h V_m + c f_m = I_n − U_n + δI
    f_m = R(V_m, θ_n, h)

The elastic update gives t_e/G+a_e=t_n/G+a_n+2γ. With fixed F, I_e=I_n+2δI. Endpoint equilibrium M imposes U_e=U_n+2hV_m and a_e=F(t_e/G+a_e−f_e/G). Thus c f_e=I_e−U_e. Keep d=I−U in metres and update d_e=d_n+2δI−2hV_m. The independent identity f_e=2 f_m−f_n follows for a compatible parent. No division on virgin sites. The tested band has positive integrated c everywhere on the trace.

In the coupled Simulator, the mechanical solve uses accepted station ages interpolated at cuts and the original native response at every trial. At recovery compute δI directly from the converged Cartesian Q2 coefficients and the Q4 normal rule at each station. The original rule interpolates b,C from the mechanical cuts instead. Neither station rule adds a load to the mechanics. Only material acceptance advances the single age by the full elapsed interval and publishes the trial station inventory alongside native histories. Retry must rebuild from the unchanged parent.

For homogeneous velocity walls a zero displacement guess satisfies the wall lift and every weak continuity row. Preserve the pressure datum, old phase, full projection solve and all final residual tests. Compare this initialization with the original initial fields on identical loads. The applied force multiplier is evaluated at the physical midpoint, with the load corner at 0.25 s.
