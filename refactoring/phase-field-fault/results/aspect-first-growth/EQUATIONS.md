# Stage 20A · straight, stationary, full-depth sections

## What the code owns

The release Simulator already sequences nonlinear solution, repeat requests,
acceptance signals, checkpoint writing and end-time criteria. Its ordinary
Stokes operator has no obstacle rows or station return. The branch's
coupled fault dispatch and fixed-row solvers already support these.
There is no edit to the release time loop, stock Stokes equations, output
conventions, checkpoint manager or generic time-stepping manager.

1. The finite-seed material extends PhaseFieldFault and supplies a
   StationaryBand with an obstacle callback, ordered panel breaks, ages
   and a load rate. CohesiveCurveHistory requires the exact horizontal
   box contacts and a fixed, constant-compression signed cut law. It
   constructs StationaryLayout, forms the zero-time material state and
   publishes each successful pair on post_accept_timestep. Removing this
   provider leaves the frozen cuts, transported law and R0 path unchanged.
2. StationaryCuts orders samples by column, panel, strike Gauss index,
   normal cell and normal Gauss index. The lowest cell anchors each cut
   ID. Samples use $ds\,dr$, never a second line Jacobian. Every physical
   point has one owning cell. The order is independent of MPI partition.
   Reading a cut address has no effect on its material status.
3. Simulator::solve_coupled_fault_newton calls GrowingFault::advance_step.
   A seeded stationary layout selects CohesiveFaultSystem::solve_stationary_growth.
   The system supplies FE data, boundary constraints, the phase tangent,
   signed resistance law and prescribed-row direct or distributed Krylov
   corrections. Growth::Problem maps global FE rows to physical nodes and
   DG rows. Geometry and local matrices stay distributed. Long-double
   fields and active masks are replicated on this small fixed grid.
   Mixed rows, section moments, drive, local fields and inventory are
   reduced before decisions. Each rank searches the complete global rows.
4. Growth::attempt proposes, probes and requests a retry. Each probe has
   two Growth::Equilibrium solves through FaultNewton::iterate. The
   additional feasible-pivot option is off by default. It allows the
   active set to change without requiring decrease of the old set's merit.
   The two existing linear backends still take prescribed rows. Only
   admissible, converged pairs can reach acceptance. The benchmark time
   plugin consumes the staged request using the ordinary repeat reaction.
5. StationaryGrowth contains the pair of SectionEquilibrium records, the
   nominal target cursor, pending columns, tied rows and integrated work.
   The material keeps the accepted record unchanged throughout Newton,
   a line search, a localization probe or a veto. Trial station values
   are constructed again from the accepted endpoint on every evaluation.
   The frozen binary128 section and transported archives keep their own
   formats. A new growth v1 signature covers the grid, band, obstacle
   parameters, ordered rule, ages, loading targets and constitutive data.
   Restore validates clocks, stages, address sets, masks and permissions.
   A high bracket, retry duration and predictor are disposable.

Read the public pair first, then the equations and step dispatch.

```text
include/aspect/material_model/phase_field_fault/stationary_growth.h
source/simulator/solver/stationary_growth.cc
source/simulator/solver/growing_fault_step.cc
source/material_model/phase_field_fault/stationary_growth.cc
source/material_model/phase_field_fault/stationary_cut_history.cc
source/material_model/phase_field_fault/cohesive_curve_history.cc
source/reconstructed_fault/stationary_cuts.cc
source/phase_field/fracture_rows.cc
source/simulator/solver/phase_field_fault_assembly.cc
benchmarks/growing_fault/finite_seed/loading.cc
```

## Fields and residuals

Use the flat $J=1$, $P=0$ specialization. The box is $12\ell$ by $8\ell$,
centered at zero with $\ell=0.0625$ m. The 36 by 24 square cells carry
Q2 displacement, Q1 pressure and cell-local Bernstein DG2 phase. Physical
row order is y then x, and within each cell Bernstein y then x. Both
traces survive. Q8 strike panels split at $x/\ell=\pm1.5,\pm4$. The
latter coincide with faces. Q8 normal Gauss integrates intact mechanics
and Q4 per normal cell integrates sections and phase drive over the full
depth. No pairing, parity constraint, or central inversion correction
subspace is used.

Let $u=u_h+(S/G)(y,0)$, $S=\dot S t$, and $B u=\partial_y u_x+\partial_x u_y=Z$.
The lift is divergence free, with zero interior residual and nonzero wall
work. The displacement correction is zero on all four walls. In units of
G the mixed row is

$$
 \int_\Omega \left[2\,{\rm dev}\,\epsilon(v):{\rm dev}\,\epsilon(u_h)
       -(p/G)\nabla\cdot v-q\nabla\cdot u_h\right]d\Omega
       -\sum_k ds_k I_k((Bv) A)=0.
$$

Deviatoric
strain uses plane strain with a third normal component. One pressure
node at lower left is pinned. The audit evaluates its divergence row too
and removes the physical Q1 mean from pressure in Pa. Native mixed fields
are $u_h$ in m and $p/G$ at each stage. Ordinary ASPECT output takes
$h v_m=u_{h,m}-u_{h,n}+h(\dot S/G)(y,0)$ and $p_m=G(p_m/G)$.
It receives endpoint DG coefficients directly. Display stresses are
endpoint cell means. The next return reads the accepted physical pair.

With $I_k$ the normal quadrature, $W=ds\,dr$, $m=2GK_f/c^2$,
$K_f=G_c/((8/3)\ell)$ and $c$ the cohesion,

$$
 H=m\,d(1+d)/(1-d)^2,\quad F=H/(1+H),\quad
 A=F(Z-f/G),\quad \tau=(GZ-f)/(1+H),\quad T=G(Z-A).
$$

$A$ is dimensionless and $U=I(A)$ is signed slip in m. The recoverable
spring stores $H\tau^2/(2G)$ in Pa. Relative to the intact mixed elastic
energy the shear contribution in the rock is $G(A^2-2ZA)/2$.
$\Gamma=K_f(\int d+\ell^2 a_h(d,d))$ uses both negative SIP consistency
terms and the $90/h_\perp$ jump penalty. The Cartesian first variation
uses exact tensor products of the one-dimensional Bernstein mass and
gradient matrices with both face traces. This avoids cancellation in
the near-neutral rows. The existing FE operator supplies its derivative.
At each physical stage

$$
 r_i=\Gamma'_i-\sum_q W_q N_i H'(d_q)\tau_q^2/(2G).
$$

The exterior coefficients are fixed zero. Interior coefficients satisfy
$d_n\le d_m\le d_e<1$. Bound rows need $r_i\ge0$ and free rows $r_i=0$
within $10^{-10}\Delta x/3$ J/m. The zero-time preparation solves the
linear AT1 obstacle over the entire box with zero motion and stress.
The obstacle is $0.20[1-(x^2+y^2)/(1.25\ell)^2]_+^2$ at control positions.
Every station on a damaged column starts at age 1 s. No time elapses.

## Return, tangent and new material

For $h=(t_e-t_n)/2$, $C=I(F)/G$ in m/Pa, advance the midpoint age by
$\theta(s)=\theta_n e^{-s|V_m|/D_c}+\int_0^s e^{-z|V_m|/D_c}\,dz$.
Use the signed law

$$
 f(V,\theta)=\sigma a\,{\rm asinh}\left[
 {V\over2V_0}\exp\{(\mu_0+b\log(\theta V_0/D_c))/a\}\right]+\eta V.
$$

Midpoint solves $hV_m+C_m f(V_m,\theta(h))=I(F_m Z_m)-U_n$.
The binary128 signed return includes the age derivative and its continuous
rest traction slope. The separate endpoint solves
$C_e f_e=I(F_e Z_e)-U_n-2hV_m$ with $d_m$ as obstacle. Its predictor is
disposable. Recompute all mixed and phase rows and solve the instantaneous
inverse at fixed $\theta(2h)$ only for diagnostics. Both age and travel
come from the original parent and $V_m$. Variation adds
$|A_m-A_n|+|A_e-A_m|$ at each normal point.

At fixed force, set $g=H'(1-F)\tau/G$. Then
$\delta A|_f=F B\delta u+g\,\delta d$ and the derivative of the phase
drive divided by G is
$g B\delta u+[H''-2(H')^2(1-F)](\tau/G)^2\delta d/2$.
The matching displacement-phase blocks are both negative. For a
fixed active set the force increment is

$$
 \delta(f/G)=I(F B\delta u+g\,\delta d)/D,\quad
 D_m=G(C+h/f'_m),\qquad D_e=GC.
$$

Here $f'_m$ is the total signed slope including age. The derivative
$g$ includes the $f\,\delta C$ contribution. The scaled border is
$\sqrt{ds/D}$ times that integral with opposite signs in its two
off-diagonal blocks. Eliminating the identity border adds a positive
outer product. Congruent scaling bounds the phase-border entries.
At tiny D the active-set pivot admits one new row per stiff column
after the moving rows balance. All pending rows are tested again.
No capacity, strain, rate or time floor is inserted.

An absent column has $f=A=0$. It still sees the intact drive with
$H'(0)/(2G)=K_f/c^2$. At an intact sample of a formed column the
section force still contributes to $\tau$. A permitted zero-capacity
midpoint starts with $f=V=0$ and a duration-dependent slope. Every
accepted outgoing pair requires positive capacity and integrated local
shear consistent with slip. At fixed zero inventory the limit along
$d=\epsilon v$ is $G I(vZ)/I(v)$, which generally differs from rest
resistance. Never divide by zero at the origin. The separate weakening
test is $\sigma b I(H)/(GD_c)<1$ at both stages.

## Permission, time and work

Search all virgin rows of each trial with $M_i=K_f\sum W N_i$.
Inspect exterior reactions separately. For a loss, probe from the same
parent for at most 60 iterations. Resolve a nonnegative low more tightly
than required for common-clock work comparisons. Retry through ASPECT
and recheck the actual shortened interval with an adjacent high trial.
Require a low below $2\,10^{-9}$, negative high, relative bracket width
below $2\,10^{-6}$, and the intersection of the two $10^{-12}$ tie sets.
An earlier midpoint loss at the candidate low or overlapping grant
raises a bounded error. One permission per column survives the low.
The retained target remains unconsumed. Use the permission time as
birth origin in the next positive-capacity pair. Rejected labels, work
and fields never become history.

For an affine shear virtual displacement the conjugate shear resultant
is $Q=S|\Omega|-G\sum ds\,U$. Wall work is
$\Delta S(Q_n+Q_e)/(2G)$. The independent recovery integrates wall
tractions and evaluates virtual work. Friction and radiation are
$\sum ds\,(f_m-\eta V_m)\Delta U$ and $\sum ds\,\eta V_m\Delta U$.
Subtract their sum and the changes in rock, spring and fracture storage
from wall work. The resulting physical defect must agree with

$$
 \sum ds\,[(f_n+f_e)/2-f_m]\Delta U
 +\sum W\,\tau_n\tau_e(H_e-H_n)/(2G)-\Delta\Gamma.
$$

Only the difference between these evaluations is an identity residual.
Count each full increment once. All work and storage are J/m out of plane.
