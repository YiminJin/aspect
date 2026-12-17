# First activation of a stationary section

## Contract and the missing endpoint

Restrict Stage 16A M to uniform shear stress T, constant G, no rotation, viscosity,
inherited shear or neighbouring source. U is recoverable slip, here also the signed
travel from virgin rock. Use SI in the field equations. At either stage j = m,e,
let γ be the engineering shear increment from the **same** accepted parent n.

\[
 Z_j=T_n/G+A_n+\gamma_j,\quad H=m d(1+d)/(1-d)^2,\quad F=H/(1+H),
 \quad A_j=F_j(Z_j-f_j/G),\quad T_j=G(Z_j-A_j).
\]
\[
 g_j=\int(F_j Z_j-A_n)\,dr,\qquad {\cal C}_j=\int F_j\,dr/G,\quad
 g_m-{\cal C}_m f_m=hV_m,\qquad g_e-{\cal C}_e f_e=2hV_m .
\]

Here h is half the accepted duration. In particular g is an increment inventory,
including the effect of changing F on inherited strain. Eliminating Z pointwise
gives \(A_j=H_j\tau_j/G,\ \tau_j=T_j-f_j,\ U_j=\tau_j I_j/G,\ I_j=\int H_j\,dr\).
The inventory uses F even though the equilibrium compliance is I/G. At an intact
point both A and F vanish. The phase drive there is still \(m\tau_j^2/(2G)\)
with the **section** reaction. With an entirely intact endpoint the staged
obstacles imply a virgin parent and midpoint. Both sides of the endpoint equation
vanish. There is no division by compliance. Adopt zero reaction before formation.

Let \(K_f=3G_c/(8\ell),\ m=2GK_f/c_0^2\). For a nonnegative test w at d=0
the directional row is \(K_f[1-(T/c_0)^2]\int w\,dr\). At equality the first
variation alone gives no release decision. Follow the intact branch while this
test is nonnegative, including a touch and subsequent unloading. For a positive
linear ramp with a strictly negative endpoint find the first zero of the minimum
unreplaced movable row per unit mass. End the elastic interval at the zero with
exactly zero phase, slip, travel and resistance and no age. Use a right-hand
birth age of 1 s at that time only for the outgoing active interval. Publish
formation once with its first successful endpoint. This is a loading and clock
convention. It makes no claim about other minima or the physics of nucleation.

For the unsplit 70 to 90 MPa step, the midpoint is subcritical, so
\(V_m=0,\ U_e=0\). Intact rows at the endpoint are negative. Any positive
phase with 0 ≤ d < 1 has I > 0 and must have \(\tau_e=0\). At this stress,
testing the endpoint residual with d itself gives
\(R^T d=K_f[\int d\,dr + D^T K_d D]>0\) for Bernstein coefficients D.
The stiffness term is nonnegative by coercivity of the penalty form below.
Indeed on a cell of width b the sum of the two squared endpoint derivatives
times b is at most six times the integral of the squared derivative (linear
derivative). Thus \( \sum b(d_r^-+d_r^+)^2\le12\int d_r^2\).
Young's inequality bounds the cross term by half the gradient integral plus
six times the jump penalty with unit coefficient. The penalty coefficient is 90.
All positive coefficients must have zero rows and all other contributions
to the contraction vanish, a contradiction. The proof applies also to
\(c_0-3\epsilon\) to \(c_0+\epsilon\) with subcritical midpoint. Shrinking
a straddling step alone cannot supply this endpoint.

## Actual obstacle and its scaling

Use the Stage 9B centered, reflection-symmetric, monotone continuation on
\([-4\ell,4\ell]\). Fix only the exterior traces. Fold reflected rows for
the solve and examine both traces on the full mesh. There is no prescribed
contact set. With discontinuous quadratic Bernstein phase and jump left minus
right, use
\[
 \Gamma/K_f=\int d\,dr+\tfrac12D^TK_d D,\qquad
 \tfrac12D^TK_d D=\ell^2\left[\int d_r^2 dr+
 \sum(90[d]^2/b-(d_r^-+d_r^+)[d])\right].
\]
For a test N, \(R_N/K_f=\int N[1-\rho^2 B(d)]\,dr+(K_d D)_N\)
with \(B=(1+3d)/(1-d)^3=H'/m,\ \rho=\tau/c_0\). A free row vanishes.
A row on the lower obstacle must be nonnegative, including at zero.
Require \(D_n\le D_m\le D_e<1\) coefficientwise. Use the same eight
Gauss points per cell in normalization, drive, compatibility and energy.

Set \(x=r/\ell,\ u=c_0 U/G_c>0,\ D=uY,\ d=uy,\ \rho=1-up\).
Divide R by \(K_f\ell u\). Since \((B-1)/u=y(6-3d+d^2)/(1-d)^3=L\)
and \(U=\tau I/G\), the full rows and scalar constraint are
\[
 r_N=(K_d Y)_N/\ell+\int N(2p-up^2-\rho^2 L)\,dx,\qquad
 q=\tfrac34\rho\int y(1+d)/(1-d)^2\,dx-1=0 .
\]
Solve against the obstacle \(D_{\rm previous}/u\), keeping u fixed.
For a variation v of y and k of p, the volume action is
\(-6\rho^2(1+d)v/(1-d)^4+2\rho B k\). Add the unchanged stiffness
action. The last row is
\(\tfrac34\int[\rho Bv-uk y(1+d)/(1-d)^2]dx\).
Use the independent variable p even when floating point ρ equals one.

At u = 0 the one-sided free equation is \(y''+3y=p\).
Evenness, tangency to zero at the first minimum and normalization give
\(p=2\sqrt{3}/\pi,\ y=2[1+\cos(\sqrt{3}x)]/(\pi\sqrt{3})\) up to
\(|x|=\pi/\sqrt{3}\), and zero beyond. This is a predictor and a limiting
test. It gives no actual positive phase or mobility at U = 0.

## Time, loading and energy

Use MPa, µm and s for the scalar device, so MPa µm is J/m².
Set \(c_0=85\) MPa, \(G=80/3\) GPa, \(G_c=10^4\) J/m²,
\(\ell=.0625\) m, \(K_f=60000\) Pa. Start S at 70 MPa, ramp at
500 MPa/s, \(T=S-KU,\ K=1.445\) MPa/µm. K is specified, independent
of the transverse mesh. At midpoint solve simultaneously for phase and
\(V_m\) at \(U_m=U_n+hV_m\) using
\[
 \Theta(s)=\Theta_n e^{-z}+s(1-e^{-z})/z,\quad
 z=|V_m|s/D_c,\qquad
 f_m=(S_m-c_0)-KU_m+c_0u_m p_m
 =Na\,\mathrm{asinh}(V_m/V_*(\Theta(h)))+\eta_r V_m.
\]
Use the continuous rest limit, \(V_*=2V_0\exp[-(.75+b_{\rm rs}\ln(\Theta V_0/D_c))/a]\),
\(a=.0137,\ b_{\rm rs}=.0156,\ D_c=1\) µm, \(V_0=1\) µm/s,
\(\eta_r=4.2031734\,10^{-6}\) MPa s/µm, N = 6 or 70 MPa.
Re-equilibrate at \(U_e=U_n+2hV_m\) with the midpoint obstacle.
Use \(\Theta(2h)\) from n and invert instantaneous friction at e for
diagnostics only. Count \(2h|V_m|\) travel. All trials, including shortened
marker searches, start with unchanged history.

For device displacement S/K the trapezoidal work is
\(W=\bar T\Delta S/K\). Device storage is \(T^2/(2K)\).
After subtracting its change analytically, the work is \(\bar T\Delta U\).
Spring storage is \(E_s=\tau U/2\). Test the Stage 16 product identity
in SI with bars denoting endpoint averages
\[
 \bar T\Delta U-\Delta E_s-\Delta\Gamma-f_m\Delta U
 =(\bar f-f_m)\Delta U+\tau_n\tau_e\Delta I/(2G)-\Delta\Gamma .
\]
The two dissipative terms are the asinh and radiation contributions separately.
The left side is a time integration defect. Subtracting the right side tests
algebraic balance. Keep elastic work before release. Use the reduced form
also where subtracting two macroscopic energies loses the whole signal.
