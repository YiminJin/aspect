# Measurements and the displaced-mesh reaction

Use the reference configuration and SI units of 19B. Its derivation
specifies the stationary material operator and clock equations.

~~~text
refactoring/phase-field-fault/results/prescribed-curved-growth/EQUATIONS.md
~~~

Here
$Y(\xi)$ is signed, $p=Y'$, $g=\sqrt{1+p^2}$, $\kappa=Y''/g^3$,
$ds=g\,d\xi$, $J=1-\kappa z$. The upward normal gives
$(x,y)=(\xi-pz/g,Y+z/g)$. Neither $\beta$ nor a measured phase ridge
changes these sections. The computational ordinate solves
$y=\rho+\beta Y_+(\xi)(1-\rho^2/H_{\rm box}^2)$. The 19B positive
Jacobian bounds apply to all runs.

## Reflected scalar measurements

Use $D=d-d_{\rm prep}$ with each history's relaxed, zero-time state.
At fixed foot reflect **physical z**, invert separately for both
ordinates and evaluate the tensor Bernstein polynomial in each containing
cell. The even and odd fields $D_s,D_a$ are half the sum and difference.
For the inverse image of each signed Cartesian window let
$M=\int gJD\,d\xi dz$. In the first moment insert $y=Y+z/g$ and expand
only the last factor $zJ$. Thus

$$
M\bar y=\int (YgJD + zD_s -\kappa z^2D + zD_a)\,d\xi dz .
$$

All four terms share one mass. Also evaluate $\int ygJD_s/M$ and
$\int ygJD_a/M$ directly and give the even-only centroid with its own
mass. The terms overlap in their dependence on D. No odd mass is used
as a denominator. In a complete section, writing angle brackets for
normal averages weighted by D,

$$
\bar z_J=\frac{\langle z\rangle-\kappa\langle z^2\rangle}
                     {1-\kappa\langle z\rangle},\qquad
\bar z_J-\bar z=-\frac{\kappa\,{\rm Var}_D(z)}{1-\kappa\bar z}.
$$

This holds separately at each occupied foot. The primary aggregate is
$\int zD\,ds\,dz/\int D\,ds\,dz$. Its vertical counterpart includes
$1/g$ in the numerator. The symmetric limits ±3ℓ include the entire
occupied cells. The bound uses the outermost nonzero Bernstein cell in
the foot strip, the maximum slope and both possible height shifts.
Check the remaining distance to the box for original and reflected
points. Integrate in z across the union of original and reflected faces,
split ξ at cell boundaries, guide joins, corners and changes of clipping
order. Compare orders 6 and 12 and the independent direct ρ integration
from 19B. All interpolated 70 µm samples use the first upward crossing
after the ramp on the first positive core station. Linearly interpolate
time, d, slip and travel between the two accepted endpoints. This sample
never enters equilibrium, clocks or subsequent history.

The even projection duplicates a quadrant polynomial by reversing
both cell order and local Bernstein coefficients in each mirrored
direction. Its coordinates are $|\xi|, |z|$ in metres. Its mesh
contains no constitutive variables. The separate constant-strike
control is $0.08[1-(z/(1.5\ell))^2]_+^4$.

## Incremental and instantaneous diagnostics

Evaluate the total engineering shear
$Z=\cos(2\theta)(u_{x,y}+u_{y,x}+S/G)+
\sin(2\theta)(u_{y,y}-u_{x,x})$ with the homogeneous Q2 displacement
u, $\tan\theta=p$. For either component the physical derivatives are
$(\partial_\xi-y_\xi\partial_\rho/y_\rho)/(g^2J)$ and
$p\partial_x+\partial_\rho/y_\rho$. Use the actual station resistance
f, with $N=6$ MPa prescribed independently of the local normal stress.
Set $R=J^{-2}$, $E=GZ-fR$ (Pa), $H=(2GK_f/c^2)d(1+d)/(1-d)^2$,
$W=H'/(2G(1+H)^2)$ (1/Pa). Then $A=HE/[G(1+H)]$ and the
instantaneous drive is $\mathcal D=WE^2$ (Pa). For the lower minus
upper difference at equal distances, arithmetic means give exactly

$$
\Delta\mathcal D=\overline{E^2}\Delta W+
\bar W(E_-+E_+)(G\Delta Z_{\rm shear}+G\Delta Z_{\rm normal}
-f\Delta R).
$$

For positive curvature, positive f and positive E on both sides, the
resistance term favors the lower side. Report all terms divided by
$K_f=60000$ Pa, including in bands that reach intact points. Identify
the common active support independently. A constrained weak balance
governs the increment. For a test v
in the DGQ2 Bernstein basis the integrated row in J/m is

$$
\int (K_f-\mathcal D)v\,dA+
2K_f\ell^2\left[\int\nabla d\cdot\nabla v\,dA+
\sum_e\int_e\left(\frac{90}{h_\perp}[d][v]
-\{\partial_n d\}[v]-\{\partial_n v\}[d]\right)dl\right].
$$

Faces use physical lengths, left minus right jump and increasing
coordinate normal. Compare the separately summed contributions with
the uncondensed row, using the native volume and face rules. A moving
coefficient must annul the row to its original tolerance. A bound
coefficient must have nonnegative reaction within that tolerance.
Exterior trace coefficients remain zero. The midpoint obstacle is
the accepted phase, the endpoint obstacle the midpoint phase.

## Virtual work at the wall

For a unit change of engineering shear let $l=(y,0)$, with y the
exact mapped ordinate. The prescribed displacement has lift $(S/G)l$.
The old wall test $l_b$ uses the boundary nodal values of l and zero
interior nodes. Write $I_hl=l_b+(v_I,0)$. The interpolant has the
right trace because the side edges are at constant ξ and the top and
bottom ordinates are constant. Its interior omits part of the quintic
strike dependence for $\beta\ne0$. In general $l-l_b$ is inadmissible
as a homogeneous discrete test. Instead use
$l-(v_I,0)=l_b+(l-I_hl)$. The subtracted part is exactly in the
homogeneous Q2 space. For $\beta=0$ the omitted part vanishes.

For test $(v,0)$ the full action is

$$
Q(v)=\int_{\rm mixed}[(2G(u_{x,x}-\nabla\cdot u/3)-P)v_x+
(G(u_{x,y}+u_{y,x})+S)v_y]\,dA
-G\int_{\rm section}A(\cos(2\theta)v_y-\sin(2\theta)v_x)\,dA .
$$

P is compression-positive Q1 pressure with its physical mean removed,
including the pinned coordinate. Use $dA=J\,ds\,dz$ on both native
rules. Set $v_x=-\partial_x v_I$, $v_y=1-\partial_y v_I$ separately
on each rule. The section test shear consequently has a **positive**
sine term multiplying $\partial_x v_I$. Compare trapezoidal Q times
$\Delta S/G$ in J/m to the independent Cartesian resultant work.
Also evaluate the old lift, the interpolation remainder by itself and
a different interior test interpolating
$H_{\rm box}\cos(1.5\pi\xi/L)\sin(\pi\rho/H_{\rm box})$.
The physical and polarized energy gates stay at $10^{-9}$ J/m. Only
the test changes. The full mixed equations, phase, loading and
acceptance order stay fixed.

## Like-for-like localization

At each exact foot solve each transverse Bernstein quadratic for
$d=.020$, intersect with its element and join only touching intervals.
Return both strike traces on a face. Report a width and midpoint only
for one positive-width interval. The normalized displacement uses its
full width. Twice the rms spread of D is separately available even when
the level is absent. Check the nearest and first outward native station
separately. At exact transverse faces compare inner with inner limits
and outer with outer. Pairing the higher-index cell on both sides
would mix traces.

At a native foot use the station f and the Q2 strains, and compare D,
$|A_e|$, $|A_m-A_n|+|A_e-A_m|$, and $|A_e-A_n|$ on the same intervals.
The third is the last accepted step's increment in absolute motion.
It counts cancellation within the step and differs from cumulative
travel. Use the last term only to check reversals. Take the same
$ds\,dz$ first, then physical $J\,ds\,dz$, then constitutive
$ds\,dz/J$. In the native band sum restrict the original strike weights
by the window indicator at the actual labels. Split the transverse
integral at every DG face and the exact clipping limits. Check 8 and
16 points per transverse panel and the signed inventory against U.

A clipped window can cut between stations. To diagnose the strike
sampling, at 40 and 44 µs also use the full clipped integration of the
first section above. Evaluate displacement and phase polynomials
directly. For this passive measurement alone extend each saved f by a
Lagrange polynomial through its cell's strike nodes. In this band no
cell straddles a guide join. Compare the full interpolation with four
well-spaced nodes and compare orders 6 and 9. The signed slip, age,
motion history and drive tests always use the original labels.
The interpolated measurement cannot certify local equilibrium.
