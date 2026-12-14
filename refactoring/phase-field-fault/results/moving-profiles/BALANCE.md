# Which work crosses the section?

Start with an incompressible material parcel and an orthonormal, fixed plane
$P=(m\otimes n+n\otimes m)/2$, $2P:P=1$. Use SI, engineering shear
$a=2A:P$, $A=aP$, $t=\tau:P$, positive signed inelastic rate $q$ in the
$m$ direction on the positive $n$ face. Strain and excess compliance $H$
are dimensionless. $q$ is in s⁻¹, $G,t,p,f$ in Pa, $\eta$ in Pa s.
Take $G,\eta$ constant. On $0<H<\infty$, $F=H/(1+H)$ and
$t_c=Ga/H$. At $H=0$ require $a=q=0$. Nothing here takes a loaded
spring to the fully damaged limit. R0 starts separately with no spring.

## Local identity and signs

With $\lambda=G/\eta$ the deviatoric Maxwell equation
$D_t\tau/(2G)+\tau/(2\eta)=D'-qP$ contracted with $\tau$ gives
$\tau:D=D_t e_b+2\lambda e_b+tq$, $e_b=\tau:\tau/(4G)$.
For $e_c=Ga^2/(2H)$ the product rule gives
$D_t e_c=t_cD_t a-Ga^2 D_t H/(2H^2)$.
Insert $D_t a=q-\lambda a+s_a$ and $t=f+t_c+r$ to obtain

$$
tq=fq+D_t e_c+2\lambda e_c+
\underbrace{Ga^2 D_t H/(2H^2)}_{X_H}+r q
\underbrace{-t_c s_a}_{X_a}.
$$

Positive $X$ leaves mechanical storage or consumes supplied work.
$X_H$ needs a phase reservoir or imposed actuator and $X_a$ a transfer
mechanism. Either can be negative. A residual cannot supply either law.
`balance.py` integrates nonzero independent $q,t,f,s_a,r,D_t H$
and compares against the endpoint difference. For a control volume with
outward normal $\nu$ moving at $c$, integrate $e=e_b+e_c$ using relative
flux $e(v-c)\cdot\nu$. Wall reactions plus applied work plus inflow
minus outflow **plus** $\int p\,\mathrm{div}\,v$ equal storage change
plus the five powers $2\lambda(e_b+e_c),fq,X_H,rq,X_a$.
This pressure sign follows from testing $\tau-p\,1$ with velocity.
If compressible, subtract $\int e\,\mathrm{div}\,v$ on the storage side
for densities defined per current volume. A separate prescribed surface
inventory below never silently pays a mechanical exchange.

## Section and phase

For a complete, flat, fixed normal measure $dz$, $I=\int H\,dz>0$,
$\chi=H/I$, $U=\int a\,dz$ in m and $V_{\rm int}=\int q\,dz$ in m/s.
Completing the square gives
$E_c=GU^2/(2I)+\int G(a-\chi U)^2/(2H)\,dz$ in J/m².
The negative variation per unit volume for a prescribed positive profile is
$G(a/H)^2 H'(\phi)/2$ at fixed local $a$, or $G(U/I)^2 H'(\phi)/2$
for the minimum at fixed section $U$. The latter varies **all** strains
compatibly. The tests use $H=\phi(1+\phi)/(1-\phi)^2$,
$H'=(1+3\phi)/(1-\phi)^3$ and vary each positive sample with its own
weight. This is a partial derivative, without an irreversibility condition.
For prescribed profiles track separately
$\Gamma=\int(3G_c/8)(\phi/\ell+\ell|\nabla\phi|^2)\,dz$,
$G_c=1$ J/m², $\ell=0.25$ m (illustrative AT1). Reverse motion is imposed.

L enforces $r=s_a=0$ on support and the weak projection
$M V=N^T W q$, $M=\int N^T N\,dx$, with actual area weights $W$.
$V_h=NV$ can differ from $V_{\rm int}$. Integrated friction with
$f=\beta V_h$ is $\beta V^T M V$ for both laws.
R admits only $\chi N\delta V$ in the force equation, hence
$\int r\chi N\,dA=0$. This kills work against $\chi V_h$ only.
With the same clock through the section and $\int D_t\chi\,dz=0$,

$$
D_t(\chi U)=\chi D_t U+U D_t\chi,\qquad
D_t\chi=D_t H/I-\chi D_t I/I .
$$

1. For $s_a=0$, $D_t U+\lambda U=V_{\rm int}$ and
   $q=\chi V_{\rm int}+U D_t\chi$. For a line-representable integral
   the extra reaction power is $\int t\,U D_t\chi\,dA$ because
   $f+t_c$ is constant through depth. This rate enters Maxwell too.
   The stationary R solve cannot simply be reused to equilibrate it.
2. The solved comparison prescribes $q=\chi V_h$, $a=\chi U_h$,
   $D_t U_h+\lambda U_h=V_h$. Then $s_a=U_h D_t\chi$,
   $X_a=-(GU_h^2/I)D_t\chi$. The integral vanishes under the stated
   normalization, even when local exchange is large. A material
   mechanism for that exchange remains unspecified. The integrated
   $X_H=GU_h^2 D_t I/(2I^2)$ need not vanish.

## Discrete split for a fixed line

Take the accepted state at $t_n$, prescribe $H_n\to H_m$ at fixed
$a$ (L) or fixed line $U_h$ (R), solve the Stage 2 midpoint problem at
$H_m$ from this immutable parent, reflect the midpoint histories about
that parent, then prescribe $H_m\to H_{n+1}$ by the same rule.
The shape substeps have zero elapsed constitutive time, $q=0$,
unchanged stress and no boundary work. At fixed $a$ they charge
$G a^2(1/H_i-1/H_j)/2$ to $X_H$ and zero to $X_a$.
At constant $I$ in R the local charges are
$G(U_h/I)^2(H_j-H_i)/2$ and $-(G U_h/I)(a_j-a_i)$.
Inactive points contribute zero. Check both against quadrature along
a linear path through each substep. At fixed $\chi$, changing $I$ at
fixed $U$ keeps $a$ fixed and uses the first formula.

At fixed $H_m$ use $h=\Delta t/2$, $B=1/(1+\lambda h)$.
$\tau_m=B[\tau_i+2Gh(D'_m-q_mP)]$, $a_m=B(a_i+hq_m)$.
For either history $y_j=2y_m-y_i$, so
$y_j^2-y_i^2=2y_m(y_j-y_i)$ exactly. This gives endpoint differences
and midpoint losses with the same measure used in the force rows.
Use the line mass, check native friction separately, test all physical
rows before accepting each result and include both shape legs in the
ledger. A periodic or material box has zero net flux. The open box
below counts each side separately.

## Crossing a prescribed profile

For normal material speed $v$ and fixed Eulerian $\phi(z)$ the imposed
production is $D_t\phi=v\phi'$, including **removal** on the descending
side. Zero spontaneous growth does not provide that source. In the
kinematic crossing experiment set $q=t=f=0$ and retain homogeneous
relaxation. The constraint $r=-t_c$ does no work. If $a/K$ relaxes
on a parcel, then with $z_0=z-vt$,

$$
a(z,t)=a_0(z_0)e^{-\lambda t}K(H(z))/K(H(z_0)),\qquad
s_a=a\,vH'\,\partial_H\log K .
$$

$K=1,F,H$ respectively gives zero, $1/[H(1+H)]$, $1/H$
for the logarithmic derivative. The last case preserves spring traction
apart from relaxation. A co-moving profile has $D_t H=0$ in all three.
An initially unloaded intact parcel has no defined $Z$ or traction.
The compact test supplies zero transported content there and explicitly
keeps new entrants unloaded. Other entry data require a source.
For a jump of $a$ at fixed $H$ charge
$-G(a_++a_-)(a_+-a_-)/(2H)$ to the impulse exchange. This isolates
the effect of a numerical limiter without making it a physical law.

At exit, $a=O(H^\alpha)$ has $e_c=O(H^{2\alpha-1})$ and
$t_c=O(H^{\alpha-1})$. A finite energy limit can coexist with unbounded
traction. With $K=1$ a loaded crossing cannot be continued to intact
rock. With $K=F,H$ the stored energy flux tends to zero and the
last traction need not vanish. The loss goes into the separately
integrated Maxwell and prescribed-transfer terms, including their signs.
No spring traction is evaluated on the intact side.

## Moving boundaries, weights and basis

Let a moving tube map $X(\xi,t)$ have physical Jacobian $J>0$, grid
velocity $c=X_t$, and relative coordinate flow
$u=(\nabla_\xi X)^{-1}(v-c)$. In a flat translating cut use $J=1$.
For a planar curved offset $X=x(s,t)+z n(s,t)$ with
$\partial_l n=-\kappa m$, use $J=|x_s|(1-\kappa z)$ before focal
points, including the line stretch. A per-current-length section divides
by $|x_s|$ and differentiates that quotient too. For fixed parameter
limits the product rule and integration by parts give

$$
\frac{d}{dt}\int Jg\,d\xi
=\int [J D_t g+g(J_t+\nabla_\xi\cdot(Ju))]\,d\xi
-\oint Jg\,u\cdot\nu_\xi\,dS_\xi .
$$

The last integral is physical relative flux. For moving parameter
limits subtract their velocity from $u$ there. A cut section must also
account for tangential divergence at its ends. In one physical dimension
the endpoint terms are $[g(\dot z_b-v)]_-^+$ with the respective
boundary speeds. Apply this rule to $1,H,a,e,\chi$. In particular the
normalized integral of $\chi$ has zero derivative, while the integral of
$D_t\chi$ must offset the weight and boundary terms. Even a common
clock no longer suffices to omit redistribution work. Unknown exterior
history, traction and energy supply at a free surface remain open.

In a moving orthonormal frame $D_t a=2D_t A:P+2A:D_t P$.
For a spin $\Omega=Q_t Q^T$, rotation with the plane adds
$\Omega A-A\Omega$ to $D_t A$ and the analogous term to $D_t P$.
These contributions cancel in the scalar and preserve tensor norm.
Holding Cartesian $A$ fixed instead gives $a'=a\cos(2\theta)$ for a
pure initial shear. Projecting the result back to a scalar spring can
lose the remaining orthogonal energy. The 30° check gives .010 versus
.020 and a .0015 J/m³ loss on projection at $H=1$. The two weights
$(1+.4t,1)$ change $U$ to .022 m, $I$ to 4.4 m and the inventory by
.00005 J/m². Omitting the weight derivative leaves −.09531 in the
integrated normalization identity. For $e=2+z-.4t$ on
$[.1t,1+.2t]$ over one second the face fluxes .555 and .580 J/m²
give precisely the observed −.025 J/m² change.
