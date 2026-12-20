# Fixed curved sections in the 20C.2 experiment

## What runs

The ordinary finite seed input sets the disk, material, ramp and initial
age. The private executable reads one extra test record with the slope
amplitude and the two orders. A flat record reproduces straight sections.
The existing horizontal anchors and shear lift still describe the box
loading. For the bend, the prescribed graph supplies the actual integration
sections, including their local stress frames. There is no evolving trace,
material interpolation, decision on direction or installed curved provider.

The normal entry is `Simulator::solve_coupled_fault_newton`, then
`GrowingFault::advance_step`, `CohesiveFaultSystem::solve_stationary_growth`
and `Growth::attempt`. Each probe runs two `Equilibrium` solves through
`FaultNewton::iterate`. The branch already has the mixed FE assembly,
physical row ordering, phase inequalities, signed return, direct correction
and ASPECT repeat request. The release Stokes operator alone has no
section border or obstacle. The experiment replaces five translation
units in a private build using the patch below. It leaves the release
time loop, installed material and solver sources and input defaults intact.

Read the physical pair, the test geometry and the patch together.

~~~text
include/aspect/material_model/phase_field_fault/stationary_growth.h
refactoring/phase-field-fault/results/aspect-curved-entry/entry.h
refactoring/phase-field-fault/results/aspect-curved-entry/geometry.cc
refactoring/phase-field-fault/results/aspect-curved-entry/entry.patch
refactoring/phase-field-fault/results/aspect-curved-quadrature/normal_sections.cc
refactoring/phase-field-fault/results/aspect-local-time-control/interior.cc
benchmarks/growing_fault/finite_seed/seed.prm
benchmarks/growing_fault/finite_seed/loading.cc
~~~

## Fixed geometry and admissibility

Use a plane strain rectangle $[-6,6]\ell\times[-4,4]\ell$ with 36 by
24 square cells, $\ell=0.0625$ m. On the guide $(\xi,y_g(\xi))$ the slope
is $p=16\alpha b^2(1-b)^2$, where
$b=\mathrm{clip}((|\xi|/\ell-1.5)/2.5,0,1)$ and $y_g(0)=0$.
Take $\alpha=0.08$. Use the increasing tangent $t=(1,p)/g$ with
$g=\sqrt{1+p^2}$ and the left normal $n=(-p,1)/g$. At signed normal
distance $z=g(y-y_g)$ the Cartesian point is
$(\xi-p(y-y_g),y)$ and $J=1-y_g''z/g^3>0$.

Split strike at guide joins, mesh breaks and projected vertices.
Split each normal at every crossed cell face. A shared vertex alone adds
no support. The rule is Q6 along each curved panel and each of its normal
spans, Q8 and Q4 on flats. Use arclength and normal weights $w_s,w_z$
in m. Area $W=w_s w_z J$ and inventory $I(a)=\sum_z w_z a/J$ are related
by $R=J^{-2}$, so $\sum W R f a=\sum w_s f I(a)$. In this test `dr` stores
$w_z J$. Applying $R$ once yields the line measure and twice yields
the weight of compliance. Section keys are ordered along the guide.
Offsets describe all normal samples and each compact list of active
stations. They do not depend on local cell or MPI traversal.

The initial obstacle at control points is
$0.2[1-(x^2+y^2)/(1.25\ell)^2]_+^2$. Relax AT1 at zero stress and time.
Constrain the exterior layer to zero, and require $d_n\le d_m\le d_e<1$
on the nine Bernstein DG2 coefficients per cell. For cell $(i,j)$ local
row $r$ has index $9(36j+i)+r$, with x varying fastest. Every basis value
at every interior sample is positive. With positive weights, a station
has strictly positive capacity exactly when it intersects a cell with a
positive coefficient. This equivalence depends on the basis and the
nonnegative obstacle. It is checked again from the integrated capacity.

## Residual and physical time

Use $G=80/3$ GPa, $c=85$ MPa, $G_c=10^4$ J/m² and
$K_f=G_c/((8/3)\ell)=60000$ Pa. Apply $S(t)=82\,\mathrm{MPa}\,t/(8\,\mu\mathrm{s})$
on this interval. The Q2 displacement correction $u_h$ vanishes on all
walls, $u=u_h+(S/G)(y,0)$. Pressure is Q1 with the lower left node
pinned for the solve and zero physical mean for comparison. Set
$Bv=2t\cdot\epsilon(v)n$, $Z=Bu_h+(S/G)\cos(2\vartheta)$,
$\cos(2\vartheta)=(1-p^2)/g^2$. Then

$$
 H=\frac{2GK_f}{c^2}\frac{d(1+d)}{(1-d)^2},\quad
 F=\frac{H}{1+H},\quad A=F(Z-Rf/G),\quad U=I(A),\quad C=I(FR)/G,
 \qquad T=G(Z-A),\quad \tau=T-Rf .
$$

$A$ is dimensionless, $U$ signed slip in m, $C$ in m/Pa, and $T,\tau,f$
in Pa. The intact Cartesian mixed form divided by $G$ is the integral of
$2\,\mathrm{dev}\,\epsilon(v):\mathrm{dev}\,\epsilon(u_h)
-(P/G)\nabla\cdot v-q\nabla\cdot u_h$ for pressure $P$ and test $q$.
Use Q8 by Q8 on bent runs and preserve the straight split integration
in the flat control. Subtract $\sum W (Bv)A$. Recover the stress
correction using the local shear plane, including in cell means.
The phase residual is

$$
 r_i=\partial_i\Gamma-\sum W N_i H'\tau^2/(2G),\qquad
 \Gamma=K_f\left[\int d+\ell^2 a_{\rm SIP}(d,d)\right].
$$

The mass is Cartesian. Both negative face flux terms and the jump
penalty enter $a_{\rm SIP}$. At a lower obstacle require nonnegative
reaction, elsewhere zero. A point with $d=0$ can have $Rf\ne0$ on an
already formed section. Its phase derivative still depends on $f$.
An unformed section has no such term.

Write $h=(t_e-t_n)/2$. From the same accepted parent at both stages,
with initial age $\theta_n$ (1 s for a new label), use

$$
 \theta(s)=\theta_n e^{-|V_m|s/D_c}+\int_0^s e^{-|V_m|z/D_c}\,dz,
 \quad f(V,\theta)=\sigma a\,\mathrm{asinh}\left[
 \frac{V}{2V_0}\exp\left(\frac{\mu_0+b_f\log(\theta V_0/D_c)}a\right)\right]+\eta V .
$$

Here $\sigma=6$ MPa, $a=0.0137$, $b_f=0.0156$, $\mu_0=0.75$,
$D_c=10^{-6}$ m, $V_0=10^{-6}$ m/s and $\eta=4203173.4$ Pa s/m.
The midpoint solves $hV_m+C_m f(V_m,\theta(h))=I(F_m Z_m)-U_n$.
Re-equilibrate the endpoint at
$C_e f_e=I(F_e Z_e)-U_n-2h V_m$. Its instantaneous inverse rate at
$\theta(2h)$ is diagnostic. Signed slip and travel advance by $2h V_m$
and $2h|V_m|$. Point variation adds $|A_m-A_n|+|A_e-A_m|$.
Require $\sigma b_f I(HR)/(G D_c)<1$, $h|V_m|/D_c\le0.43$
and positive total midpoint slope.

At fixed force write $g_d=H'(1-F)\tau/G$. Then
$\delta A|_f=F B\delta u+g_d\delta d$ and the scaled phase drive
derivative is $g_d B\delta u+[H''-2(H')^2(1-F)](\tau/G)^2\delta d/2$.
The station increment is $\delta(f/G)=I(\delta A|_f)/D$ with
$D_m=G(C_m+h/f'_m)$ and $D_e=GC_e$. Include the variation of compliance
and the age dependence in $f'_m$. The identity border has opposite
off-diagonal signs and row $\sqrt{w_s/D}\,I(\delta A|_f)$.
At first contact a permitted zero-capacity candidate has the finite
one-sided midpoint derivative. There is no endpoint division for it.
Stiff rows sharing a station pivot one at a time until moving rows
balance. This selects Newton corrections only. The physical test
retains every row.

## Publication and work

A cell can vary only if every intersecting section is inherited or
permitted. Sum moments, mixed and phase contributions globally before
testing. Evaluate the full reactions on blocked cells too. Localize
a negative endpoint from the unchanged accepted state, solve the
20B.3 interior low and recheck the high on the repeat. The pending set
is the union of missing keys of the common tied rows. The old target
remains pending until reached. A permission starts no material clock.

The midpoint solve can discard unused candidate slots. Only positive
sections survive to endpoint equilibrium. A successful pair gives fresh
labels the accepted low time as origin. The material publishes both
stages, origins, slip, age, variation, work and the remaining schedule
once on `post_accept_timestep`. A failure or a time plugin veto publishes
nothing. The test signature extends the ordinary grid, rule, law and
schedule with slope, orders, offsets, $R$ and frame projection. These
archives have private semantics, including keys in place of column grants.

For nonzero loading compare the generalized force
$Q=S|\Omega|-G\sum W A\cos(2\vartheta)$ with the Cartesian nodal
reactions applied to the unit wall lift. $Q$ has units Pa m².
Wall work is $\Delta S(Q_n+Q_e)/(2G)$. Add
$\sum WG(A^2-2ZA)/2$ to intact rock energy. Store
$\sum W H\tau^2/(2G)$ and $\Gamma$ separately. Friction and radiation
are $\sum w_s(f_m-\eta V_m)\Delta U$ and $\sum w_s\eta V_m\Delta U$.
All are J/m of out-of-plane thickness. The finite step work defect
(wall minus storage change minus both losses) should equal

$$
 \sum w_s\left[(f_n+f_e)/2-f_m\right]\Delta U
 +\sum W\tau_n\tau_e(H_e-H_n)/(2G)-\Delta\Gamma .
$$

Test the difference of these two evaluations, and report the defect
itself separately. Neither a zero work hold nor a straight resultant
checks the rotation of the wall correction.
