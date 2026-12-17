# Stage 17C · A wall measurement and a section shear

## Fixed geometry and ownership

Let m be the unit tangent in order of increasing physical arclength s, n its clockwise normal, $m_s=\kappa n$, $n_s=-\kappa m$. A point is $x=X(s)+zn(s)$. Thus $x_s=Jm$, $x_z=n$, $J=1-\kappa z$, $dA=J\,ds\,dz$ for positive J. All derivatives in s below keep z fixed. The offsets of the two faces are constant. All lengths are in m and all velocities are in m/s.

Use a tilted straight line, a circle of radius .1 m, and the ellipse $X(u)=(a\cos u,b\sin u)$ with $(a,b)=(.12,.08)$ m. For the ellipse $g=|X_u|$, $ds=g\,du$, $\kappa=-ab/g^3$ and $\kappa_s=3ab(a^2-b^2)\sin u\cos u/g^6$. The strip half-width is .01 m. The circle translation test has the original .02 m wall offsets.

Positive J alone is only local. For two distinct ellipse points X and P, let $D=\mathrm{diag}(a,b)$ and $\delta=P-X$. Then $n(X)\cdot\delta=-|D^{-1}\delta|^2/(2|D^{-2}X|)$. Consequently $|X+zn-P|^2-z^2=|\delta|^2-2z n\cdot\delta>0$ for $|z|<b^2/a$, since $|D^{-2}X|\ge1/a$. X is the unique closest point. The limit .05333 m also covers the interpolation stencils, which extend by at most the cell diagonal. The circle has the same proof with $a=b$. Distinct straight normals are parallel. Closed curves wrap periodically. The straight example has a smooth continuation beyond both ends.

## Cartesian derivative

Write $v=v_m m+v_n n$. A derivative in the physical tangent direction acts as $J^{-1}\partial_s$, and a normal derivative as $\partial_z$. Contract the Cartesian gradient in both orders,

$$
\gamma=2D_{mn}=m\cdot(\nabla v)n+n\cdot(\nabla v)m
=\partial_z v_m+(\partial_s v_n+\kappa v_m)/J
=J\,\partial_z(v_m/J)+\partial_s v_n/J.
$$

Here $\gamma$ is an engineering **rate** in s⁻¹. Divide by J and integrate from $-w$ to $+w$. Then

$$
W=[v_m/J]_-^+,\quad N=\int\partial_s v_n/J^2\,dz,\qquad
\int\gamma/J\,dz=W+N .
$$

If a field equation or a manufactured split supplies $\gamma=\dot\gamma_b+q$, define $B=\int\dot\gamma_b/J\,dz$ over the entire thickness and choose $V=\int q/J\,dz$. Now $V=W-B+N$, and $V=W-B$ exactly when N vanishes, including cancellation across z. Axisymmetry is sufficient. N corrects the inference from wall data. Adding it to the direct fault integral would count it twice. For varying curvature,

$$
\partial_s\int v_n/J^2\,dz=N-2\int v_n J_s/J^3\,dz,\qquad J_s=-z\kappa_s.
$$

A face that changes offset with s would give additional endpoint terms. These relations do not determine q or select the physical rate for friction.

## Manufactured controls

For translation c and rigid rotation with angular rate $\Omega$ counterclockwise, $v=c+\Omega(-y,x)$ has zero symmetric strain. At a foot X, $\partial_s v_n=-\Omega-\kappa v_m(X)$ for all z. On a straight strip clockwise rotation at $\omega>0$ gives $v_m=-\omega z$, $v_n=\omega s$ and $W=-2w\omega$ with $N=-W$. On the circle $v_m=r\Omega(r)$ gives $\gamma=r\Omega'(r)$ and $N=0$ when $v_n=0$.

For the nonrigid test take $\psi=A\cos(ks)P(z)$, $P=(1-z^2/w^2)^2$, $v_m=\psi_z+\beta z$, $v_n=-\psi_s/J$. Since $\nabla\cdot v=[\partial_s v_m+\partial_z(Jv_n)]/J$, divergence vanishes. The stream part vanishes on both faces. The linear part supplies $W=2\beta w/(1-\kappa^2w^2)$ and leaves N unchanged. Varying A at fixed $\beta$ has the complementary effect. Differentiating the normal component gives

$$
N=A k\int P\left[k\cos(ks)J^{-3}-\sin(ks)J_s J^{-4}\right]dz.
$$

For a flat strip the result is $(16/15)A k^2 w\cos(ks)$. The comparison uses Cartesian derivatives of actual velocities for total shear. The analytic normal derivative and direct face values are independent of that calculation. The prescribed fields are smooth continuations outside the faces for Cartesian interpolation.

Splits are imposed only after the total-rate check. A useful signed example is $q=q_0 J(1-\xi^2)[\xi+\delta(1-\xi^2)]\cos(ks+.2)$, $\xi=z/w$. Its measured rate is $(16/15)w q_0\delta\cos(ks+.2)$, including exact cancellation at zero bias. The bulk takes the remainder. Also impose a bulk shear independently and obtain q by subtraction. A shear source, positive age or mechanical equilibrium cannot be inferred from these tests.

## Work and equilibrium

At fixed geometry the transpose of the shear measurement obeys

$$
\int f\,\delta V\,ds=\int (f/J^2)\,\delta q\,dA,\qquad
W_A f_{\rm loc}=B_q^T W_s f,\quad (B_q)_{ij}=\int N_{ij}/J\,dz .
$$

Here the area and line mass matrices are diagonal at independent samples, $N_{ij}$ selects the local value and f is in Pa. Power is in W/m of thickness. Arbitrary local variations fix the return on support. Restricted variations fix only its projection. A **velocity** test of W acts on the two tangential faces with opposite signed weights $1/J_\pm$. Equivalently its distributed form is $\int f(\delta\gamma/J-\partial_s\delta v_n/J^2)\,dz\,ds$. Integration by parts in s gives a volume coefficient $\partial_s(f/J^2)$ on $\delta v_n$ in the second term with the corresponding end load. A rate adjoint alone omits this derivative. Zero face velocity with nonzero N distinguishes them.

For symmetric Cauchy stress $\sigma$, $T=m\cdot\sigma n$, tangential force balance follows from $m\cdot[\partial_s(\sigma m)+\partial_z(J\sigma n)]=0$ with no body force. Thus $\partial_z(J^2T)=-J\,\partial_s\sigma_{mm}$. Even constant Cartesian stress can have varying $\sigma_{mm}$. The axisymmetric torque reduction requires an additional equilibrium hypothesis.
