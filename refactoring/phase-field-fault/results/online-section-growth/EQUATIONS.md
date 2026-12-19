# Fixed bulk chart, online material groups

## What knows the guide

Use the 19B material coordinates, no advection. At grid construction
`Bulk` evaluates the supplied graph Y through `Chart` and `grid` over
the **whole** rectangle. For p = Y′, $g^2=1+p^2$ and upward normal,
$x=\xi-p(y-Y)$, $z=g(y-Y)$ and $J=1-Y''(y-Y)/g^2$.
Here β = 0 so $y=\rho$. The odd rising graph starts bending at
$|\xi|=1.5\ell$, is flat beyond $4\ell$, and has
$p=16(.08)t^2(1-t)^2$, $t=\mathrm{clip}((|\xi|/\ell-1.5)/2.5,0,1)$.
The split-flat control uses p = Y = 0 with identical panel breaks.
$J>.595$ by the 19B curvature bound and $x_\xi=g^2J>0$ at fixed y.
This proves unique coverage because x is continuous and maps the two
walls to themselves. Interior Gauss points have one cell owner. Both
DG traces remain distinct on faces.

The full 36 × 24 mapped grid on ±6ℓ by ±4ℓ, ℓ = 0.0625 m, needs the
future guide for physical positions, inverse gradients, determinants,
mixed matrices, projected lift data in Cartesian coordinates, SIP
widths and faces, the disk obstacle and its zero-time relaxation.
`grid` itself computes temporary metric data over the whole rectangle.
The full strike rule also fixes the address space of possible stations.
Changing the unseen continuation can already change preparation.

## Material ownership and measures

* The bulk keeps Q2/Q1 displacement and pressure, DG quadratic Bernstein
  phase, surface rows, Cartesian derivatives and physical weights. Mixed
  quadrature is 8 × 8 per panel, phase and section quadrature 8 × 4.
  Pressure is pinned for LU, then mean shifted with the physical Q1
  weights. Test all divergence rows including the omitted row.
* `Registry` owns only exposed groups. `SectionGroup` constructs the
  complete transverse stencil, projected gradients, local tests,
  resistance weights and arclength for one strike cell. There are 8
  labels per ordinary cell and 16 in each split cell. The permanent
  key is the ordered (strike cell, panel, Gauss node) index on this
  immutable rule. `Layout` sorts only permitted keys for algebra. A
  terminal zero used to delimit empty column ranges in the stiffness
  classifier has no equation or state.
* `Accepted` stores both stages, per-label resistance, rate, age, slip,
  travel, birth and per-point variation, lower-bound masks, pending
  columns and remaining physical targets. Arrays are read-only. A
  lookup outside the registry throws. A cold solve rebuilds geometry.
  Temporary slots for outgoing permissions have zero inventory and
  no birth. The first advance uses 1 s explicitly. The independent
  observer embeds absent records as zeros with infinite birth only
  in a scratch vector. No earlier history is interpolated.

Use $ds=g\,d\xi$, $dz=g\,dy$, $d\Omega=J\,ds\,dz$, $R=J^{-2}$,
$I(a)=\int a\,dz/J$. At each foot $U=I(A)$ in metres. Storing
$W R/ds$ as normal weights for area weights W gives
$\sum ds\,f I(\delta A)=\sum W R f\,\delta A$ with f in Pa.
Signed work, stored energies and dissipation are J/m out of plane.

## Discrete problem

Start the relaxed disk (radius 1.25ℓ, peak obstacle .2) at zero load.
Take $G=80/3$ GPa, $K_f=60000$ Pa, $c=85$ MPa. Use both exact 19C
lifts, $u=u_h+(Sv+Pw)/G$, $v=(y,0)$. In units of $H_b=4\ell$,
$X=x/H_b$, $Y_b=y/H_b$, the quartic lift has engineering strains
$(e,-e,b)$ with $e=X(7X^2+17Y_b^2-12)/8$ and
$b=Y_b(3-3Y_b^2-X^2/2)$. S ramps to 82 MPa at 8 µs. P is zero until
28 µs, then remains zero or rises linearly to 2 MPa by 32 µs.
Evaluate both at each physical stage. The unknown q contains the
homogeneous correction and scaled pressure. Use the intact mixed
form $2\epsilon:\epsilon-2(\mathrm{div}\,u)^2/3$ with negative
divergence coupling. The quartic lift contributes its discrete action.

With total projected engineering shear $Z=B u$, let
$H=m d(1+d)/(1-d)^2$, $m=2G K_f/c^2$, $F=H/(1+H)$.
The shear energy added to the intact bulk is
$G(A^2-2ZA+A^2/H)/2$ per area. Local equilibrium with the signed
resistance gives $A=F(Z-Rf/G)$ and $\tau=(GZ-Rf)/(1+H)$.
At zero H, A and spring storage $H\tau^2/(2G)$ vanish. The scaled
mechanical row is the intact row with lifts minus $B^T W A$.
Phase uses
$$
 r_i=\Gamma'_i-\sum_q W_q N_i H'(d_q)\tau_q^2/(2G),\qquad
 \Gamma=K_f\left[\int d\,d\Omega+\ell^2 a_h(d,d)\right].
$$
The gradient form includes both consistency terms
$-[v]\{\partial_n d\}-[d]\{\partial_n v\}$ and
$90[d][v]/h_\perp$ on the mapped interfaces. Impose coefficient
irreversibility at each stage, $d<1$, nonnegative reaction on a
lower bound and zero reaction on free rows. Fix exterior trace
coefficients at zero. Require one connected support, a clear outer
cell layer and strictly positive exterior reactions.

Midpoint duration $h=\Delta t/2$ gives
$h V_m+C_m f_m=I(F_m Z_m)-U_n$ with $C=I(FR)/G$ in m/Pa.
Use the signed asinh law
$$
 f_m=\sigma a\,\mathrm{asinh}\left[\frac{V_m}{2V_0}
 \exp\left(\frac{.75+b_r\log(\theta(h)V_0/D_c)}a\right)\right]+\eta V_m,
\quad
 \theta(s)=\theta_n e^{-x}+s(1-e^{-x})/x,\quad x=|V_m|s/D_c .
$$
Use the continuous rest limit, $\sigma=6$ MPa, $a=.0137$,
$b_r=.0156$, $D_c=1$ µm, $V_0=1$ µm/s and
$\eta=4203173.4$ Pa s/m. The signed solve includes the age derivative
and checks its slope. The condensed tangent uses $C+h/f'_m$ at
midpoint and C at endpoint. At prescribed zero increment and first
capacity $d=\epsilon v$, the limiting f is $G I(vZ)/I(vR)$.
The unformed search has no frictional equation. During the outgoing
finite-duration midpoint, zero speed gives zero signed resistance.

Re-equilibrate the endpoint at $U_n+2hV_m$ with the midpoint phase
as obstacle. Its instantaneous rate is diagnostic. Advance age and
travel from the parent at durations h and 2h using $V_m$ only.
Local variation accumulates $|A_m-A_n|+|A_e-A_m|$ before integration.
Check the mechanical power identity with both lift reactions, signed
friction and radiation. Keep the physical defect
$W_S+W_P-\Delta E-\sum ds\, f_m\Delta U$ distinct from its residual
against the polarization
$\sum ds\,(\bar f-f_m)\Delta U+
\sum W\tau_n\tau_e\Delta H/(2G)-\Delta\Gamma$.
Bars average endpoints. Friction uses $(f_m-\eta V_m)\Delta U$,
radiation $\eta V_m\Delta U$.

## Virgin search and publication

For a fully unformed column all local phase coefficients, A and f
vanish. The face part of $\Gamma'$ can still be large. With total
$T=G(u_{x,y}+u_{y,x})$, $D=G(u_{y,y}-u_{x,x})$ in Pa,
$G Z=T\cos2\vartheta+D\sin2\vartheta$, $\tan\vartheta=p$.
The squared norm bounds its projection. Since $H'(0)/(2G)=K_f/c^2$,
$N_i\ge0$ and W is positive, replacing the subtracted square by
$T^2+D^2$ yields
$$
 L_i=\frac{\Gamma'_i-(K_f/c^2)\sum W N_i(T^2+D^2)}{M_i}
 \le r_i/M_i,\qquad M_i=K_f\sum W N_i.
$$
This is a discrete fixed-rule bound. A live point with d = 0 may
retain $fR$. Exclude every formed or permitted column before applying
it. The physical row tolerance is $t_i=10^{-10}\min(h_\xi,
\min_q h_\xi gJ)/3$ on its cell, in J/m with widths in metres.

Visit immediate neighbors. Also query every virgin column with any
$L_i\le t_i/M_i+5\,10^{-12}$, including fixed rows. For an exact
allowed minimum m, query in increasing lower-bound order while the
column could reach $m+10^{-12}+5\,10^{-12}$. A smaller incumbent can
only shrink this set. Unqueried positions are infinite in the search
only. Test actual losses against $-t_i$, use both bracket sides for
ties and retain all tied columns. Accept the low side at a minimum
in $[0,2\,10^{-9})$ and relative bracket width below $2\,10^{-6}$.
A low state grants a permission. A new clock at its time belongs
only to a successful outgoing pair. Rejected attempts publish nothing.

The all-guide auditor receives recorded decisions after each attempt
and can veto publication. It returns no geometry, field or event
proposal. It tests both stages using the other Cartesian stress
recovery and the uncontracted face terms. Enforce the 19C physical
limits, including half-step travel ≤ .43 $D_c$, the weakening bound
$\sigma b_r I(HR)/(GD_c)<1$ and the original excursion rule.
