# Fixed sections and a free obstacle problem

All coordinates are material reference coordinates, with no advection.
Stage 17D's moving-cut counterexample excludes replacing a material
rate by an inventory difference after changing section membership.
Here membership is fixed. Use the assignment's odd Y and even p.
The upward normal reverses 17C's clockwise n, so z, signed curvature,
oriented shear, signed rate and resistance change sign together.
The metric and power are invariant. A shear jump on the outer walls
omits both the elastic contribution and the along-strike derivative
of normal displacement. Differentiating a normal integral would also
require the moving-limit terms at $g(\pm4\ell-Y)$. Use no wall rate.

For fixed y, $x_\xi=1+p^2-Y''(y-Y)=g^2J$. The extrema of
$u(1-u)(1-2u)$ at $(3\pm\sqrt3)/6$ give
$\ell|Y''|\le32(.08)\sqrt3/(18\cdot2.5)$.
Thus $J\ge1-.098535(4+.106667)>.595$ everywhere including the
inactive exterior. x is continuous, strictly increasing from
$-6\ell$ to $6\ell$ at each y. The transverse change has fixed
endpoints and $y_\rho\ge1-2(.106667)/4>0$. These two triangular
bijections give global ownership. The same sections, lengths and
offset limits hold for every β. The disk obstacle uses mapped
physical control positions, then relaxes at zero elapsed time.
There is no prescribed ridge or prescribed subsequent damage.

For the full rectangle write $S/G=e$, total displacement
$(ey,0)+u$, $q=(u,p_b/G)$, $Z=e\cos(2\theta)+Bq$, where
$\tan\theta=p$ and
$Bq=\cos(2\theta)(u_{x,y}+u_{y,x})+\sin(2\theta)(u_{y,y}-u_{x,x})$.
Cartesian mixed K uses $2\epsilon:\epsilon-2(\nabla\cdot u)^2/3$
and minus divergence in both pressure couplings. Pin one redundant
pressure coordinate for LU, subtract its physical weighted mean
for physical stress and check the omitted row too. The homogeneous
tests annihilate the affine lift. Use the full area weights
$W=J\,ds\,dz$ with $ds=g\,d\xi$, $dz=g y_\rho\,d\rho$.
Physical gradients are the inverse-transpose chart action. A face
uses the mapped tangent length and a common unit normal pointing
to the increasing coordinate. For normal coordinate width h the
physical width is h times determinant divided by tangent stretch.
Both cells share this width at the face since the chart is C¹ and
the computational grid uniform.

Use the 18B AT1 energy $\Gamma=K_f[\int d+\ell^2 a_h(d,d)]$.
The volume gradient form includes the two face terms
$-[v]\{\partial_n d\}-[d]\{\partial_n v\}$ and
$90[d][v]\{1/h_\perp\}$. The AT1 constant is 8/3 and
$K_f=60000$ Pa. Cohesion is $c=85$ MPa. Bound every DG Bernstein
coefficient by its previous value from below and require $d<1$.
Exterior trace coefficients are zero. No damage in the outer layer
is permitted. $P$ evaluates d. Test the original complementary row
using the actual physical test mass and the minimum local strike-face
width at quadrature nodes capped by nominal width.

The candidate measure is $I a=\int a/J\,dz$ and $U=IA$.
For arbitrary signed variations the station work $f I\delta A\,ds$
equals $\int fR\delta A\,dA_{\rm phys}$ with $R=J^{-2}$.
Add $G(A^2-2ZA+A^2/H)/2$ per area to the intact elastic energy,
$H=(2GK_f/c^2)d(1+d)/(1-d)^2$, setting A to zero at H zero.
Stationarity with the positive resistance work gives
$A=F(Z-Rf/G)$, $F=H/(1+H)$, $\tau=(GZ-Rf)/(1+H)$,
$T=\tau+Rf$. T is projected bulk shear. The remaining rows are
$Kq-B^TWA$ and $\Gamma'-P^TWH'\tau^2/(2G)$. No shear is rotated
twice. No transverse isostress or prescribed slip shape enters.

At midpoint $h=\Delta t/2$, solve $hV_m+C_m f_m=I(F_m Z_m)-U_n$,
$C=I(FR)/G$, using 18B signed resistance and its age-dependent
slope. At the endpoint impose $U_n+2hV_m$ using current C, Z, d
and a fresh f. Advance age and absolute travel from the parent at
both durations using only the midpoint rate. The endpoint rate is
diagnostic. Set prepared and newborn age to the explicit 1 s input.
A genuinely intact station has no equation, no clock and no storage.
At constrained first capacity $d=\varepsilon v$, $U=0$ gives
$f_*=G I(vZ)/I(vR)$, distinct from a zero-speed midpoint with f = 0.

At fixed f the derivatives of A in q and d are
$FB$ and $H'(1-F)\tau P/G$. Sum these times WR at each station to
obtain Q. Differentiating f adds the positive term
$Q^T[ds\,G(C+h/f')]^{-1}Q$ to the symmetric fixed-f block
(rows divided by G). At the endpoint omit $h/f'$. A bordered
solve keeps station equations sparse. For the fully equilibrated
fixed-phase compliance the 18D bound replaces $I H$ by $I(HR)$.
Indeed minimizing in u under incompressibility cannot give more
compliance than dropping the nonnegative elastic energy entirely.
The remaining local quadratic $G A^2/(2H)$ subject to load $Rf$
gives that bound. With $f'\ge\eta-Nbh/D_c$, require
$Nb\max I(HR)/(GD_c)<1$, positive slope and half travel ≤ .43 Dc.

The bulk energy is $G[u^TK_0u+|\Omega|e^2+\int(A^2-2ZA)]/2$,
the spring energy $\int H\tau^2/(2G)$. Polarizing bulk changes
gives boundary work minus $\int\bar T\Delta A$ by equilibrium
and zero pressure work. Since $GA=H\tau$, the difference
$\bar\tau\Delta A-\Delta(H\tau^2/(2G))$ equals
$\tau_n\tau_e\Delta H/(2G)$. The transpose converts the remaining
$\bar f R\Delta A$ to line work. Thus, for total stored E including Γ,

$$
\Delta e\int\bar\sigma_{xy} - \Delta E-\int f_m\Delta U\,ds
=\int(\bar f-f_m)\Delta U\,ds+\int\tau_n\tau_e\Delta H/(2G)-\Delta\Gamma.
$$

Bars average endpoints. Use Cartesian $\sigma_{xy}$ with the
$-GA\cos(2\theta)$ correction and independently test boundary nodal
reactions. Radiation is $\int\eta V_m\Delta U\,ds$. The physical
defect on the left can be nonzero. Check the difference of the two
sides in J/m. The unseeded reaction normalized by physical mass is
a positive weighted average of $1-(S\cos(2\theta)/c)^2$.
