# Stationary finite seed • Discrete experiment

This private plane-strain calculation uses the mixed strip basis of Stage 15F,
the AT1 obstacle of 16A and the matched inventories of 16B. The reference
shear and displacement are zero. No device stiffness, inertia, advection,
curvature, reconstruction, remeshing, body force or bulk relaxation enters.

## Domain, boundary data and preparation

Set $s$ along the prescribed material plane and $r$ normal to it. Lengths are
metres, stresses Pa, time seconds and energies J/m of out-of-plane thickness.
Use $\ell=0.0625$, $G=80\,10^9/3$, $G_c=10^4$ J/m², $K_f=3G_c/(8\ell)$
and $c_0=85\,10^6$. In the box $|s|\le6\ell$, $|r|\le4\ell$, prescribe
$(Sr/G,0)$ on the four exterior walls. $S$ is the shear **the intact slab
would carry**. Ramp it linearly from zero to 30 or 82 MPa over 8 µs, then
hold the walls fixed for another 8 µs. Repeat two paths in the $8\ell,6\ell$
half-box at unchanged cell width. These accelerated quasi-static inputs
test the discretization. They do not establish a physical loading rate.

Compute the positive quadrant, reflecting scalar phase and shear evenly.
The displacement correction $u_s$ is even in $s$, odd in $r$ and $u_r$
has the opposite parity. Thus $u_r=0$ at $s=0$, $u_s=0$ at $r=0$, with
the complementary traces natural. Q1 pressure is odd in both coordinates
and zero on both axes, fixing the full-box gauge. This restricts the test
to a symmetric branch. The second tip is its mirror. The axes have no
phase jump or net average normal derivative. Exterior phase traces vanish.
The trial space is continuous Q2/Q1 with discontinuous tensor-product
quadratic Bernstein phase. Integrate the fault and phase on the same 8
Gauss points along strike and 4 in the normal direction per cell. Check
the mixed shear Gram matrix against 8 × 8. The other mixed blocks use
8 × 8. Each strike point is a stationary material station. Write
$I_j q=2\sum_i w_i^r q_{ij}$, $w_{ij}=w_i^r w_j^s$ on the quadrant.

Let $P$ evaluate phase coefficients at these points. With interior jumps
oriented from minus to plus, the full energy and face form are

$$
\Gamma(d)=K_f\left[\int d+\ell^2 a_h(d,d)\right],\qquad
a_h(d,v)=\sum_K\int_K \nabla d\cdot\nabla v
+\sum_e\int_e\left(\frac{90}{h_\perp}[d][v]
-\{\partial_n d\}[v]-\{\partial_n v\}[d]\right).
$$

Here $h_\perp$ is the cell width perpendicular to each face. Both face
families and both gradients are included. Inside formulas $d$ also denotes
the field $Pd$. Evaluate $.2[1-(s^2+r^2)/(1.25\ell)^2]_+^2$ at the
Bernstein control coordinates as coefficient **obstacle**. Minimize
$\Gamma$ above it with zero shear and no elapsed time. The relaxed state
is the lower bound of the first physical solve. Nothing continues to
impose the core. The only prior energy is its relaxed $\Gamma$. The
control hold is separate. Each physical ramp begins again from preparation.

## Equilibrium and inventories

Let $q=(u,p/G)$, $Bq=\partial_r u_s+\partial_s u_r$, $Z=S/G+Bq$.
The pressure coupling $C_p$ tests minus the divergence. The displacement
block $K_0$ tests $2\epsilon(v):\epsilon(u)-2\,\mathrm{div}(v)
\,\mathrm{div}(u)/3$ and includes $B$ shear. Define

$$
H=\frac{2G K_f}{c_0^2}\frac{d(1+d)}{(1-d)^2},\quad
F=\frac H{1+H},\qquad
\tau=\frac{GZ-f_j}{1+H},\quad A=H\tau/G,\quad t=G(Z-A)=f_j+\tau .
$$

$A$ is signed inelastic engineering shear, $\tau$ recoverable cohesive
traction, $t$ material shear and $f_j$ the common resistance on the cut.
Net section slip $U=I_j A$ in m can cancel locally. Let $W$ contain
the quadrant weights. The affine shear tests to zero against the free
displacement variations. The original mixed and phase rows are

$$
Kq-B^TW A=0,\qquad K=\begin{pmatrix}K_0&C_p^T\\C_p&0\end{pmatrix},
\qquad R_d=\Gamma'_Q(d)-P^TW H'(d)\tau^2/(2G).
$$

$\Gamma_Q$ is per quadrant. Each movable coefficient has $d\ge d_{\rm prev}$,
$R_d\ge0$, $(d-d_{\rm prev})R_d=0$. The midpoint lower bound is the parent
and the endpoint bound the solved midpoint. Reject a singular $d\ge1$.
Normalize a row by $K_f h_s h_r/9$ only for reporting and locating entry.

For midpoint duration $h=\Delta t/2$, use the signed Stage 18A choice A,

$$
\theta(x)=\theta_n e^{-z}+x(1-e^{-z})/z,\quad z=x|V_m|/D_c,\qquad
R(V,\theta)=Na\,\mathrm{asinh}\left(
\frac{V}{2 V_0}\exp\frac{\mu_0+b\log(\theta V_0/D_c)}a\right)+\eta V.
$$

Take the continuous value at zero. $D_c=10^{-6}$ m, $V_0=10^{-6}$ m/s,
$\mu_0=.75$, $a=.0137$, $b=.0156$, $\eta=4203173.4$ Pa s/m and
$N=6$ or 70 MPa positive compression. The clock starts at 1 s on existing
sections and at the right limit of first positive phase on a new section,
including a hypothetical section with zero net slip. Zero in a clock
column means unformed, excluded from the friction law. The initial prepared
seed and its zero-load hold provide examples with phase and no slip.
No comparative birth law was tested.

Write $C=I_j F/G$ (m/Pa), $g=I_j(FZ)-U_n$. At the load midpoint solve
$hV_m+C_mR(V_m,\theta(h))=g_m$, $f_m=R(V_m,\theta(h))$ jointly with
the field equations. At the endpoint solve $C_e f_e=g_e-2hV_m$ **again**
with the field equations at full load. Inverting $R(V_e,\theta(2h))=f_e$
is diagnostic. Use $U_n+xV_m$, travel $L_n+x|V_m|$ and $\theta(x)$ from
the same parent at $x=h,2h$. Accumulate pointwise variation in $A$ along
$n,m,e$ separately. Only the endpoint is published. At $C=0$ on an intact
cut $U_n=0$, $f=V=0$, no station equation or clock is needed. There is no
division by $U$, added capacity or phase tail. An active endpoint uses
the actual positive $C$ even if extremely small.

## Entry and numerical checks

Continue the currently positive columns, constraining wholly intact
columns. Evaluate **all** their unilateral rows at both stages. Reject an
interior excursion. Bracket the minimum endpoint row from the same accepted
parent using safeguarded secants with optional bisection, requiring a
nonnegative lower side within $2\,10^{-9}$ of zero and width below
$2\,10^{-6}$ of the proposed step. Commit only the lower side. On the
outgoing interval allow the minimizing column to participate, with all
its coefficients still subject to the original obstacle. Require actual
midpoint formation and recheck every row. At the first event save and
reload the incoming and root states, repeat the discarded proposal and
the outgoing step and compare every field. Existing partly positive
columns already participate. A separate constrained continuation pins
their zero coefficients to locate their first release from native parents.

For the original directional derivative, sum the mass, gradients, penalty
and both fluxes directly on the touched cell and neighbors. Independently
perturb the coefficient in the feasible direction by $10^{-6}$ and half
that, re-solving mixed equilibrium at the current multipliers. Differentiate
the stationary potential whose field-dependent terms are
$G(q^TKq-\sum wF(Z-f/G)^2)/2+\Gamma_Q$.
The variation holds the multipliers fixed as required by stationarity.
Polarize the difference about the current field to avoid subtracting bulk
energies. Extrapolate the two forward quotients to zero. Both sides of
the bracket are checked. Where roundoff obscures a sign at contact, retain
both estimates and test the sign again on both sides, offset by 0.001
of the discarded duration and limited to its original interval. Use
the same parent in every probe. The competing $U=0$ endpoint limit for a
newborn mode $v$ uses $f_*=G I_j(vZ)/I_jv$ and
$A'=H'(0)v(Z-f_*/G)$. It can cancel in a nonuniform field. This is
a constrained directional test. A zero-rate
midpoint under signed A has $f=0$.

The local midpoint inversion brackets the speed in asinh coordinates.
The derivative includes the age dependence through
$V\partial_V\log\theta=([\theta_n(1-z)+h]e^{-z}-\theta)/\theta$.
Check positive slope, $h|V_m|/D_c\le .43$ and
$N b I_jH/(G D_c)<1$. These guards give no time-accuracy guarantee.
For fixed free rows the station Schur term in the Jacobian divided by $G$
is $\sum_j 2 Q_j^T Q_j/[w_j^s G(C_j+h/R'_j)]$,
where $Q_j$ sums the quadrant weights times
$(FB,\ H'(1-F)\tau P/G)$ along a cut. Drop $h/R'_j$ at prescribed
endpoint slip. The factor two comes from the half cut. A sparse LU with
one residual correction solves each linearization. The endpoint predictor
extrapolates displacement and capacity through phase. In a column where
all denominators $G(C+h/R')$ are below $\sqrt{\epsilon_{64}}\ell$,
settle moving rows before pivoting one more bound row. This affects the
search only. Validate every original equation after the solve.

## Work and acceptance

Here sums and integrals are over the **full** slab, with quadrant fields
reflected. For $K_0$ below use the full quadratic form. Pressure work is
zero by the mixed constraint. Define

$$
E_b=\tfrac G2 [u^TK_0u+|\Omega|(S/G)^2+\int(A^2-2ZA)],\qquad
E_c=\int H\tau^2/(2G),\quad E=E_b+E_c+\Gamma .
$$

Trapezoidal wall work is $W_b=(\Delta S/G)\int(t_n+t_e)/2$.
Friction and radiation are $\int(f_m-\eta V_m)\Delta U\,ds$
and $\int\eta V_m\Delta U\,ds$ respectively. Each step checks

$$
W_b-\Delta E-\int f_m\Delta U\,ds
=\int [(f_n+f_e)/2-f_m]\Delta U\,ds
+\int \tau_n\tau_e\Delta H/(2G)-\Delta\Gamma .
$$

The left side is the **time discretization defect**. The difference
between sides tests the identity to $10^{-9}$ J/m. Retain both. Require
each quadrant KKT error below $10^{-10}h_s/3$ in SI (J/m), mass-scaled
projection below $5\,10^{-10}$, mixed rows below $10^{-13}$ in the
displayed scaling, inventory and travel errors below $10^{-15}$ m,
friction below $10^{-4}$ Pa and age error below $10^{-13}$ s. Recompute
the phase rows by direct traces, both inventories by integrating $A$ and by
$g-Cf$, and age by Gauss integration of the source term. Report relative
inventory residuals only above $10^{-11}$ m per stage. The birth table
also shows the station residual relative to peak slip for each new group.
Subtracting mature inventories near cancellation cannot certify very small
physical slip. Use direct integrated velocity, refinement and finite markers.
