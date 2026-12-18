# Stage 19C · Boundary action and discrete problem

Use plane strain in the reference rectangle $|x|\le6\ell$, $|y|\le4\ell$,
$\ell=.0625$ m. Keep the disk, relaxation, mapped panels, SIP penalty,
AT1 energy, signed resistance and material labels of 19B. The frozen
orientation comes from the supplied guide throughout. $G=80/3$ GPa,
$c=85$ MPa, $K_f=60000$ Pa, prescribed $N=6$ MPa, old and newborn
initial ages 1 s. No pressure feedback into friction, body force,
heat or phase source.

## Exact traces

Write $X=x/H_b,Y=y/H_b,H_b=4\ell$. Use $u=u_h+(S v+P w)/G$ with
$v=(y,0)$ and
$$
w/H_b=(-3X^2/4+17X^2Y^2/16+7X^4/32+3Y^2/4-55Y^4/96,\quad
3XY/2-17XY^3/24-7X^3Y/8).
$$
Only $u_h$ is interpolated, with homogeneous Q2 traces. S reaches
82 MPa at 8 µs. The child manifest determines P in Pa, zero up to
28 µs, linear to the signed target at 32 µs and constant to 44 µs.
Each stage uses its physical time, including bracket probes. The accepted
parent provides the correction, total mean-free Q1 pressure, both
stages, phase, station variables and clocks, variation, guesses, pending
releases and future targets. A new child changes only the load schedule.

The engineering strain triples $(u_{x,x},u_{y,y},u_{x,y}+u_{y,x})$
of v and w are $(0,0,1)$ and $(e,-e,b)$ with
$e=X(7X^2+17Y^2-12)/8$, $b=Y(3-3Y^2-X^2/2)$. Both traces have zero
divergence. Differentiating gives $\nabla\cdot(2P\epsilon(w))=
\nabla[19PX(X^2-3Y^2)/12]$. Subtract this mean-zero pressure in
the intact continuum stress. Direct traction integration gives zero
force and moment and actions $|\Omega|(S,kP)$ on v,w with
$k=104901/35840$. The cross term is odd in Y. Thus
$E^L=|\Omega|(S^2+kP^2)/(2G)$. Only the discrete pressure enters
the numerical stress.

## Residual and history

With $q=(u_h,p_h/G)$, zero mean imposed after eliminating one
pressure coordinate, mixed K includes the negative divergence block
and its transpose. The intact bulk form is
$a(u,v)=\int(2\epsilon(u):\epsilon(v)-\frac23\mathrm{div}u\,\mathrm{div}v)$.
The homogeneous residual divided by G is
$$
Kq+(P/G)[a(w,\phi_i),0]^T-B^T W A .
$$
The S action vanishes on these tests. The divergence of both lifts is
zero pointwise. B extracts engineering shear along the section and W
contains physical area weights. Use
$$
Z=Bq+[(S+Pb)\cos2\theta-2Pe\sin2\theta]/G,\qquad
A=\frac{H}{1+H}(Z-fR/G),\quad \tau=G(Z-A)-fR .
$$
Here $R=J^{-2}$, $H=(2GK_f/c^2)d(1+d)/(1-d)^2$. A is dimensionless.
Keep the full 19B weak reaction
$\Gamma'(d)-N_d^T W H'\tau^2/(2G)$ including both consistency
terms and penalty. Coefficients may only increase, remain below one
and stay zero on the exterior trace. Free reactions vanish and bound
reactions must be nonnegative within the original row tolerances.

For $I(q)=\int q\,dz/J$, $F=H/(1+H)$ and $C=I(FR)/G$, at
$h=\Delta t/2$ solve $hV+C f=I(FZ)-U_n$, using signed resistance
and radiation at the exact age advanced for h at V. At the endpoint
impose $Cf=I(FZ)-U_n-2hV$ with the current F,Z and the midpoint V.
Use the original derivative including age in the condensed station
denominator $G(C+h/f')$ and omit the second term at the endpoint.
At either stage take the phase lower obstacle from the preceding
stage. Advance slip, absolute travel and age from the same parent.
Local variation accumulates $|A_m-A_n|+|A_e-A_m|$. Unformed labels
have zero inventory, rate, reaction and age and infinite birth time.
The first admissibility loss across all remaining columns brackets
the next entry. Re-evaluate already permitted columns in those probes.
Only coincident low and high row minima can qualify together. New clocks
start at the low endpoint on the outgoing increment. Audit both stages
before publication. Failed searches retry the original parent.

## Work per unit out-of-plane thickness

Use $G a(u,u)/2$ on the mixed rule, add
$G\int(A^2-2ZA)/2$ and $\int H\tau^2/(2G)$ on the section rule and
add the SIP fracture energy. For either unit lift r,
$Q_r=\int(2G\epsilon(u):\epsilon(r)-
(2G\mathrm{div}u/3+p_h)\mathrm{div}r)-G\int A B(r)$.
The first and second integrals use those same respective rules.
Subtract two different homogeneous Q2 tests from each lift and compare
their stress actions even on holds. Polarizing the bulk change, testing
homogeneous increments by equilibrium and using $GA=H\tau$ gives
$$
\bar Q_v\Delta S/G+\bar Q_w\Delta P/G-\Delta E-\int f_m\Delta U\,ds
=\int(\bar f-f_m)\Delta U\,ds+
\int\tau_n\tau_e\Delta H/(2G)-\Delta\Gamma .
$$
Bars average endpoints. Keep the physical defect, report friction and
radiation separately and gate the difference of the two sides. The
full pressure and total mixed rows are tested again by Cartesian stress
action. For a second check subtract the discrete intact mixed solution
from q solely in the old homogeneous row checker. The production of
these private histories uses the explicit known load action once.
