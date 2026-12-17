# Circular sections · equations to test

## Which motion is measured?

Use the orthonormal frame $m=e_\theta$, $n=e_r$, fixed at each material point in the small-strain reference annulus. Radius $r$ increases toward the outer wall. There is no normal velocity, no dependence of the polar components on angle and no body torque. The tangential gradient along $n$ is $\partial_r v_\theta$. The normal component of the derivative along $m$ is $-v_\theta/r$ because $\partial_\theta e_\theta=-e_r$. Thus

$$
2D_{r\theta}=\partial_r v_\theta-v_\theta/r=r\Omega'(r),\qquad v_\theta=r\Omega .
$$

The strain vanishes for rigid rotation. With no initial offsets, bulk shear stress $T$ (Pa), engineering fault shear $a$ (dimensionless), $q=\dot a$ (s⁻¹), modulus $G$ (Pa) and $J=r/R$,

$$
\gamma=u_\theta'-u_\theta/r=T/G+a,\qquad
R(\Omega_o-\Omega_i)=\int_i^o \dot T/(GJ)\,dr+\int_\mathrm{band}q/J\,dr .
$$

Subscripts $i,o$ identify the walls. The first integral includes the bulk contribution **inside** the band too. Only the second is the contribution of fault deformation to relative rotation, converted to m/s at the selected physical radius $R$. Neither term alone is the measured wall rate in a loaded specimen.

Let $ds=R\,d\theta$, $dA=J\,dr\,ds$ and $k=J^p$. Define $U_k=\int k a\,dr$, $V_k=\int k q\,dr$. With a fixed measure and support, $\dot U_k=V_k$. Let $f$ be the section reaction in Pa. Local L has $T=Ga/H+f_\mathrm{loc}$ for fixed positive compliance ratio $H$. In the flanks $H=0$ imposes $a=q=0$, with $T=G\gamma$. Require the frictional power identity for **arbitrary** supported virtual shears $\psi$,

$$
\int (J f_\mathrm{loc}-k f)\psi\,dr=0.
$$

It fixes $f_\mathrm{loc}=f k/J$ almost everywhere on support. A restricted shear space only fixes the projection onto those tests. At discrete points with transfer row $B_k$ and physical area mass $W$ per unit line the return solves $W f_\mathrm{loc}=B_k^T f$. A check on just the attained velocity cannot determine the return uniquely. A prescribed profile, unsupported points and zero virtual directions leave complementary reactions undetermined.

| p | k | $f_\mathrm{loc}/f$ | Interpretation selected by the model |
|---:|---|---|---|
| 0 | 1 | $1/J$ | Plain integral of shear through distance |
| 1 | J | 1 | Common resistance per physical area, as in an unweighted local L reaction |
| −1 | $1/J$ | $1/J^2$ | Arc speed due to fault rotation at R |

All three pairs balance work. Keeping the uniform local reaction selects the area measure. Choosing rotational slip requires a proposed change in the distribution of resistance. Work balance by itself cannot choose the physics. Local power $f_\mathrm{loc} q$ may have either sign under redistribution even when $f V_k\ge0$.

## Curvature and shifts

Write $x=(r-R)/w$, $\epsilon=w/R<1$, $M_j=\int_{-1}^1 x^j q(x)\,dx$. The three rates divided by w are $M_0$, $M_0+\epsilon M_1$ and $M_0-\epsilon M_1+\epsilon^2 M_2-\cdots$. The leading difference is generally first order for biased shear. For even shear, plain and area agree and the rotational correction starts at second order. For $q/q_0=x(1-x^2)$ all even moments vanish. Since $\int x^{2j+2}(1-x^2)\,dx=4/[(2j+3)(2j+5)]$ over the full interval, the dimensionless rates are

$$
0,\quad 4\epsilon/15,\quad
-\sum_{j\ge0}\frac{4\epsilon^{2j+1}}{(2j+3)(2j+5)}.
$$

The rotational weight favors the negative inner lobe. Normalize absolute defects by $\int|q|\,dr=q_0 w/2$ here. This is a test of kinematics only.

A coordinate change $z=r-r_0$ preserves $dr=dz$, $J=(z+r_0)/R$, physical fields and limits. A new plotting origin or a new section parameter cannot affect material observables. In particular a translated profile in a complete flat interval has unchanged integrals for translation-invariant weights and translated sampling. It can have different material values. The centroid of a profile can also change through unequal growth on fixed material labels.

A different experiment changes the **physical** reference length to $R'=\lambda R$ at fixed angle, radii, walls, support and instantaneous physical fields. Do not recenter $H$. Then $ds'=\lambda ds$, $J'=J/\lambda$, and preserving local tractions requires

$$
V'_k=\lambda^{-p}V_k,\quad U'_k=\lambda^{-p}U_k,\quad
f'=\lambda^{p-1}f,\quad T'_{R'}=\lambda^{-2}T_R .
$$

Here $T'_{R'}$ denotes the total shear evaluated at the new radius. The local reaction $k'f'/J'$ is invariant. Relative angular velocity and $\int q/r\,dr$ are invariant. The rotational speed in m/s scales with radius. Torque $2\pi R^2 T_R$ is invariant, as is total power $2\pi R fV_k$. Power per reference length changes by $1/\lambda$. The section reaction times $2\pi R^2$ is conjugate to the physical fault angular velocity only for the rotational choice. A stored age in seconds does not jump when the scale is changed. With the same $D_c$ its future derivative $1-|V'_k|\Theta/D_c$ generally changes. Even the plain measure, which preserves speed and aging, needs a rescaled conjugate traction. The instantaneous transformations do not assert that the unchanged RSF parameters satisfy both constitutive equations on identical fields.

## Equilibrium, constraints and power

Use $y=R u_\theta/r$ in metres, so $\gamma=J y'$ and $Y=y_o-y_i=R\Delta\alpha$. The virtual work of total shear per unit reference line is $\int J^2 T\,\delta y'\,dr$. Integration by parts with free interior variations gives $(J^2 T)'=0$, independently of the choice of $k$. Thus $T=T_R/J^2$. Opposite wall torques have magnitude $2\pi R^2 |T_R|$ per unit out-of-plane thickness. Outer wall work at a fixed inner wall is $2\pi R T_R\,dY$. Constant torque constrains total stress. The spring can carry the difference between it and the distributed friction reaction.

Substitute $a=H(T_R/J^2-kf/J)/G$ in the compatibility and slip integrals. With the wall integral extending through both flanks and through the support,

$$
C_B=\int_i^o\frac{dr}{GJ^3},\quad
C_j=\int\frac{H\,dr}{GJ^3},\quad
C_x=\int\frac{H k\,dr}{GJ^2},\quad
C_k=\int\frac{H k^2\,dr}{GJ}.
$$

All four have units m/Pa. Then

$$
Y=(C_B+C_j)T_R-C_x f,\qquad U_k=C_x T_R-C_k f.
$$

The bulk and cohesive energies per reference length are
$E_B=C_B T_R^2/2$ and $E_C=(C_jT_R^2-2C_x T_R f+C_k f^2)/2$ in J/m². Direct local integration uses $J T^2/(2G)$ and $JGa^2/(2H)$, taking zero spring storage in the flanks. Differentiation at frozen geometry and H gives $T_R\dot Y=\dot E_B+\dot E_C+fV_k$. Multiply by $2\pi R$ for W/m of thickness.

A static constraint $U_k=0$ needs multiplier $f=C_x T_R/C_k$. The remaining fault contribution to $Y$ per applied $T_R$ is

$$
C_j-C_x^2/C_k =
\int\frac{H}{GJ^3}\left(1-\frac{C_x}{C_k}Jk\right)^2dr\ \ge0 .
$$

It vanishes exactly when $Jk$ is constant on support. Only rotational locking imposes no fault rotation in a finite annulus among the proposed weights. The constraint supplies no work on its admissible motion. Its nonzero multiplier at rest is not the value of smooth signed A at zero speed. For this symmetric $H$, $\langle x^2\rangle_H=1/7$. The remaining fraction starts at $(p+1)^2\epsilon^2/7$ for p = 0, 1.

## Independent displacement discretization

Use continuous piecewise polynomial $y$ with inner value zero. For the trial and test functions $B_i=J N_i'$ and $F=H/(1+H)$, eliminate only the pointwise shear, $a=F(\gamma-k f/(GJ))$. The displacement and measurement equations are

$$
K_{ij}=\int J(1-F)B_iB_j\,dr,\quad b_i=\int k F B_i\,dr,\quad
d=\int k^2 F/J\,dr,\qquad
K y=e_o T_R/G-b f/G,\qquad U_k=b^T y-d f/G .
$$

$e_o$ tests the outer node. Compute the two unit responses independently of the continuum stress field. The four coefficients of $(Y,U_k)$ versus $(T_R,-f)$ follow from the outer value and the measured shear of each response. Test reciprocity. Evaluate the wall reaction, both storage integrals and local errors directly from gradients. This problem has no radial motion, pressure work or body force. It tests tangential equilibrium in the axisymmetric subspace.

## Signed sliding and domain

For imposed wall motion write $A=C_B+C_j$, $L=C_x/A$, $S=C_k-C_x^2/A$. Then $U_k=L Y-S f$, $T_R=(Y+C_x f)/A$. The square above and $C_B>0$ ensure $S>0$. Use the corresponding **measured** compliance for the displacement calculation. At half duration $h$ the scalar midpoint equation, from the immutable parent, is

$$
hV_m+S\,\mathcal R(V_m,\Theta(h))=L Y_m-U_n,\qquad
\Theta(s)=\Theta_n e^{-z_s}+s\frac{1-e^{-z_s}}{z_s},\qquad
z_s=s|V_m|/D_c .
$$

Use the continuous zero-rate limit. The existing law is
$\mathcal R=N a_\mathrm{rs}\operatorname{asinh}(V/V_*)+\eta_r V$ with
$V_*=2V_0\exp[-(\mu_0+b_\mathrm{rs}\ln(\Theta V_0/D_c))/a_\mathrm{rs}]$.
The age is a positive mixture of exponentials with exposure times in $[0,h]$, so $-h/D_c\le\partial_{|V|}\ln\Theta(h)\le0$. For positive speed, with an even slope by symmetry,

$$
\frac{d\mathcal R}{dV}=\eta_r+
\frac{N(a_\mathrm{rs}+b_\mathrm{rs}|V|\partial_{|V|}\ln\Theta)}{\sqrt{V^2+V_*^2}}
\ \ge\ \eta_r-N b_\mathrm{rs}h/D_c .
$$

The residual slope is at least $S\eta_r+h(1-S N b_\mathrm{rs}/D_c)$. Check this sufficient bound for the actual wall-controlled section, including the geometry, before solving. Its failure would leave uniqueness uncertified. The torque-controlled compliance would instead be $C_k$. No stability theorem for a growing multidimensional fault follows.

Use a piecewise linear interpolation of one smooth wall history sampled at endpoints. Then $Y_m=(Y_n+Y_e)/2$. Publish $U_e=U_n+2hV_m$, travel increased by $2h|V_m|$, $\Theta_e=\Theta(2h)$ and endpoint equilibrium M with $f_e=(L Y_e-U_e)/S$. The linear field response gives $f_e=2f_m-f_n$ and similarly for total shear and spring shear. Midpoint wall work less $2h f_m V_m$ must reproduce the quadratic storage difference exactly up to arithmetic error. Compare this discrete identity separately from integration errors against the continuously driven problem. No endpoint inverse is substituted for the integrated midpoint rate.
