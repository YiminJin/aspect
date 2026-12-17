# Stage 17B · Prescribed softening on fixed material sections

## Mechanical problem

Use SI per unit physical line length $ds=R\,d\theta$ and unit thickness. The inner wall is fixed. Set $r_i=R-2w$, $r_o=R+2w$, $R=.1$ m, $w=.01$ m, $J=r/R$, $x=(r-R)/w$. The polar frame at each point is fixed. The support $|x|<1$, labels, material points, line length and local area $J\,dr\,ds$ stay fixed. No transport, body torque, normal motion, viscosity or source of elastic shear. Let $y=Ru_\theta/r$, $Y=y_o-y_i$ (m). The engineering shear $\gamma=J y'$ splits into bulk and fault shear $T/G+a$. Local $a$ is dimensionless and $q=\dot a$ is in s⁻¹. Stress $T$, spring traction $p$, resistance $f$ and shear modulus $G$ are in Pa. On support,

$$
p=Ga/H,\quad T=p+k f/J,\quad U=\int k a\,dr,\quad V=\dot U=\int k q\,dr .
$$

Use $a=q=0$ in the flanks. The return $k f/J$ is the area adjoint of the line measurement. Hence $\int J(k f/J)q\,dr=fV$ in W/m². Use $k=1/J$ to measure the fault contribution to $R$ times the relative angular velocity. Test $k=J$ separately with its own compatible history. Positive shear increases angular displacement outwards.

Weak equilibrium $\int J^2 T\,\delta y'\,dr=T_R\,\delta y_o$ with inner test value zero gives $J^2 T=T_R$ and outer torque $2\pi R^2 T_R$ per unit thickness. Integrating $y'=(T/G+a)/J$ for rotational slip yields

$$
C_B=\int_{r_i}^{r_o}\frac{dr}{GJ^3},\quad
C=\int\frac{H}{GJ^3}\,dr,\qquad
T_R=\frac{Y-U}{C_B},\quad f=T_R-\frac{U}{C},\quad
a=\frac{HU}{GJ^2 C}.
$$

Both compliances have units m/Pa. All formulas use total displacements from the unloaded 17A origin. Holding $Y$ at its incoming **nonzero** value makes external power zero. Traction and stored energy can still change. Time $t$ below starts at the hold, 0.59375 ms into the original cycle.

## What equal compliance determines

Write $s=t/P$ with $P=50$ µs, $\lambda=.05s^2(3-2s)$ and $\dot\lambda=.3s(1-s)/P$. On support set $H_0=1.5(1-x^2)^2$ and $H=H_0(1+\lambda b)$, with $b=0,1+x,1+\bar x$ for fixed, asymmetric and uniform respectively. Use zero outside. Here $\bar x$ is the mean of $x$ with weight $H_0/J^3$, distinct from the centroid of H. Both growth paths give $C=C_0[1+\lambda(1+\bar x)]$ for all times. Neither changes the set $H>0$.

At a given $Y,U,\Theta$ the rotational response therefore has the same $T_R,f,V$ on both paths. For signed A,

$$
f=N a_{\rm rs}\operatorname{asinh}(V/V_*)+\eta_r V,\qquad
V_*=2V_0\exp[-(\mu_0+b_{\rm rs}\ln(\Theta V_0/D_c))/a_{\rm rs}] .
$$

The instantaneous law at positive age is odd with positive slope. Together with $\dot U=V$, $\dot L=|V|$ for travel L and $\dot\Theta=1-|V|\Theta/D_c$, this gives identical histories from identical data. The parameters are $G=80/3$ GPa, $N=70$ MPa, $a_{\rm rs}=.009$, $b_{\rm rs}=.010$, $\mu_0=.75$, $V_0=10^{-6}$ m/s, $D_c=10^{-6}$ m, $\eta_r=4203173.4$ Pa s/m. Keep all three incoming histories. Compare the continuum and numerical 17A starts separately.

For a general fixed weight let $C_x=\int Hk/(GJ^2)\,dr$ and $C_k=\int Hk^2/(GJ)\,dr$. The two equations become

$$
Y=(C_B+C)T_R-C_x f,\qquad U=C_x T_R-C_k f.
$$

For area weighting the additional weights are $J^{-1}$ and $J$. The asymmetry therefore changes the cross and direct responses even at equal C. The elastic energies per line area are $E_B=C_B T_R^2/2$, $E_C=(CT_R^2-2C_x T_R f+C_k f^2)/2$. Only in the rotational case do all three moments coincide and $E_C=U^2/(2C)$.

## Local sign and the centroid

Differentiate at fixed material radius. At an edge evaluate the product directly,

$$
q=\frac{H V+U(\dot H-H\dot C/C)}{GJ^2C}.
$$

The second term integrates to zero against $dr/J$ because $\dot C=\int\dot H/(GJ^3)\,dr$. Local spring shear redistributes as equilibrium and compatibility change. No rate shape has been imposed. At $H>0$ the sign is that of $V+U(\dot H/H-\dot C/C)$. For uniform scaling it is the sign of V. For asymmetric growth it is the sign of

$$
[1+\lambda(1+x)]V+\frac{U\dot\lambda(x-\bar x)}{1+\lambda(1+\bar x)} .
$$

For positive U and V the inner region slips backwards if its deficit of fractional growth exceeds $V/U$. A sign change inside the band occurs when the expression is negative at the inner limit. Then one root separates the regions. Both edges have zero q. As $w/R\to0$ take $J\to1$, $\bar x\to0$, $C\to\int H\,dr/G$. The criterion becomes $[1+\lambda(1+x)]V+U\dot\lambda x/(1+\lambda)<0$. Thus even flat cuts can have opposing local rates. If $U=0$ the redistribution term vanishes. Signed A constrains $fV\ge0$ at the section. Requiring $(f/J^2)q\ge0$ at every point would be an additional physical condition.

With the unweighted H centroid, $\int x^2 H_0\,dx/\int H_0\,dx=1/7$ by integrating the polynomial. Only asymmetric growth shifts it,

$$
c=\frac{w\lambda}{7(1+\lambda)},\qquad
\frac{d}{dt}[(R+c)U/R]=(1+c/R)V+\frac{w\dot\lambda U}{7R(1+\lambda)^2}.
$$

The second term is solely the change of measuring length. Neither correction belongs in aging at fixed R. A passive chart $z=r-r_0(t)$ changes coordinate bounds and point positions together, with $dr=dz$ and $J=(z+r_0)/R$. The material derivative is $\partial_t|_z-\dot r_0\partial_z$. Differencing the same physical points implements it without subtracting large transport terms. No boundary flux occurs.

## Independent equilibrium and time discretization

Use continuous piecewise cubic y with the inner value pinned, natural outer traction adjusted to the prescribed Y. Its derivative g is an arbitrary discontinuous quadratic on each radial cell. This is a one-to-one change of basis since $y(r)=\int_{r_i}^r g\,dr$. With $F=H/(1+H)$ eliminate $a=F(Jg-k f/(GJ))$. For every quadratic test derivative $\psi$ on one cell solve

$$
G\int J^3(1-F)\psi g\,dr=T_R\int\psi\,dr-f\int J k F\psi\,dr .
$$

A local derivative test has constant continuation of its displacement past the cell to the outer wall. Its wall value is $\int\psi\,dr$. The independent cell solves are the full cubic displacement weak problem in this basis. No exact stress distribution or continuum compliance is supplied. Assemble for unit $T_R$ and unit f, measure Y and U from the solved fields, and eliminate $T_R$. Write $Y=A T_R-Bf$, $U=D T_R-Kf$, $\ell=D/A$, $S=K-DB/A$. Check reciprocity $B=D$ and $S>0$. Rebuild at the actual midpoint and endpoint profiles.

For $h=\Delta t/2$, solve
$$
h V_m+S_m\mathcal R(V_m,\Theta(h))=\ell_m Y-U_n,\qquad
\Theta(\tau)=\Theta_n e^{-z}+\tau(1-e^{-z})/z,\quad z=\tau |V_m|/D_c .
$$

Take the continuous limit at zero. The slope bound is $S_m\eta_r+h(1-S_m N b_{\rm rs}/D_c)$ since $-h/D_c\le\partial_{|V|}\ln\Theta(h)\le0$ from the positive exponential mixture. Test this bound for each new scalar equation. It covers every trial rate at that profile. Use $U_m=U_n+hV_m$. Advance to $U_e=U_n+2hV_m$, $L_e=L_n+2h|V_m|$, $\Theta_e=\Theta(2h)$. Reconstruct all endpoint fields using $U_e,Y,H_e$ and equilibrium M before accepting together. The parent never changes during a trial. The slip is linear within the step, whereas the map from slip to spring shear changes with H. Reflection of all fields about the midpoint would generally violate endpoint equilibrium.

## Mechanical exchange and a discrete check

Test equilibrium with the displacement rate. For fixed walls and $a=Hp/G$,

$$
0=\int J T\dot\gamma\,dr=\dot E_B+\dot E_C+fV+X_H,\qquad
X_H=\int J\frac{p^2}{2G}\dot H\,dr
=\tfrac12(\dot C T_R^2-2\dot C_x T_R f+\dot C_k f^2).
$$

For rotation $X_H=(U/C)^2\dot C/2$. It is nonnegative on both imposed ramps. Positive exchange leaves the mechanical store. No phase balance or autonomous softening rule is inferred. Compute the midpoint powers independently using local fields and compare time integrals with the storage change. Expect a time error. Omitting exchange should leave a deficit of its magnitude.

There is also an exact endpoint identity at the discrete quadrature points. Let angular brackets denote the mean of the two endpoint values and $\Delta$ their difference. The pointwise spring energy obeys

$$
\Delta[Hp^2/(2G)]=\langle p\rangle\Delta a-\frac{p_n p_e}{2G}\Delta H .
$$

Test the mean of both equilibrium equations with the displacement increment, which vanishes at both walls. Quadratic bulk storage has the exact difference $\langle T\rangle\Delta T/G$. Thus

$$
\Delta(E_B+E_C)+\langle f\rangle\Delta U+\int J\frac{p_n p_e}{2G}\Delta H\,dr=0 .
$$

This identity audits the rebuilt fields and the measure to roundoff. It does not replace the physical midpoint friction and exchange quadratures. For constant H the linear response recovers the 17A midpoint identity.

## Next kinematic check

For an arclength parameter l, outward normal n, tangent m, $\partial_l n=-\kappa m$, signed offset z and metric $j=1-\kappa z>0$, differentiate the velocity in the two orthonormal directions. The engineering shear and wall difference are

$$
2D_{mn}=j\,\partial_z(v_m/j)+\partial_l v_n/j,\qquad
[v_m/j]_i^o=\int_i^o 2D_{mn}/j\,dz-\int_i^o \partial_l v_n/j^2\,dz .
$$

For the circle $\kappa=-1/R$ this subtracts $R\int \partial_\theta v_r/r^2\,dr$ from the shear integral. After removing the normal-velocity contribution and separating bulk shear, only the fault contribution remains. The rigid translation $(v_r,v_\theta)=(v_0\cos\theta,-v_0\sin\theta)$ has zero strain with generally nonzero scaled wall difference. It is a useful negative control for dropping the tangential derivative. With along-fault variation the axisymmetric constant-torque reduction itself requires reconsideration.
