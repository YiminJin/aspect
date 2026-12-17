# Stage 18E · Measurement contract

## Fixed experiment and numerical path

These are private stationary plane-strain calculations. The equation
and acceptance references, unchanged at 26a68be1e, are

~~~text
refactoring/phase-field-fault/results/finite-seed-entry/EQUATIONS.md
refactoring/phase-field-fault/results/directional-seed-growth/METHOD.md
refactoring/phase-field-fault/results/loading-timescale/METHOD.md
refactoring/phase-field-fault/results/loading-timescale/RETURN.md
~~~

Use the reflected positive quadrant of a $(2W\ell)\times(2H\ell)$
specimen, with $\ell=.0625$ m. Displacements on the four walls are
$(S r/G,0)$, $S=82\,\mathrm{MPa}\min(t/T,1)$ with $T=8$ or 800 µs,
then fixed for up to 32 µs. The peak affine strain is .003075. The
prescribed compression in friction is 6 MPa. The load is the shear
in the intact affine solution. Changing height moves the wall and
changes its prescribed displacement. Both wall changes alter the
elastic boundary value problem.

Coordinates $s,r$ follow strike and normal. Use continuous Q2
displacement corrections, Q1 pressure odd on both axes, DGQ2
Bernstein phase and 8 × 4 integration for the evolving terms.
Station labels are fixed quadrature points on the prescribed plane.
Grid n has n cells per ℓ. Grid 4s has two extra strike cells across
the 6 ℓ half-length. On each grid relax the coefficient obstacle
$.20[1-(s^2+r^2)/(1.25\ell)^2]_+^2$ at zero shear, with no elapsed
time. The relaxed coefficients are the initial bound. Only formed
sections have clocks. On formation the initial age is 1 s.

The prior Case and advance functions own the schedule, entry
brackets and queue. The 18C bordered correction uses sparse LU in
the 18B two-stage System. With $I$ the full normal integral,
$Z=S/G+\partial_r u_s+\partial_s u_r$, $K_f=3G_c/(8\ell)$,
$G_c=10^4$ J/m², $G=80/3$ GPa and $c=85$ MPa, define

$$
H_d=\frac{2GK_f}{c^2}\frac{d(1+d)}{(1-d)^2},\quad
\tau=\frac{GZ-f}{1+H_d},\quad A=\frac{H_d\tau}{G},\quad U=IA.
$$

Here $H_d$ is the local compliance factor, distinct from the box
height H. $A$ is inelastic engineering shear, $f$ is the signed
section resistance including radiation. At both stages solve mixed
equilibrium and the original irreversible phase inequalities with
quadrant residual for test $\psi$

$$
R_\psi=\Gamma'_Q[d](\psi)
 -\int_Q\psi H_d'(d)\tau^2/(2G).
$$

Keep both interior face consistency terms and the same penalty.
For a step of length $\Delta t$, $U_m=U_n+\Delta t V_m/2$,
$U_e=U_n+\Delta t V_m$. Signed smooth friction at midpoint uses
the age advanced at $V_m$ over half the step. Endpoint compatibility
uses the full increment and the solved midpoint phase as lower bound.
The endpoint speed is diagnostic. Each attempted solve starts from
the same accepted parent. Publish the two stages and pending release
only after all gates pass. A retry retains the parent and its release
but stores the revised targets. The earlier sufficient weakening
bound remains in force at both stages.

New and retained stages pass through the same independent 18D audit,
including the original mixed and phase rows, both inventories, local
variation, chronology, travel, clock, friction, exterior signs, intact
layer and work identities. Check connected positive cells at every
stage and sampled components of .002, .020, .050 and .100 at 8 and
16 subdivisions per direction on reported snapshots. This only tests
that spatial resolution. Direct energy changes use the full reflected
specimen, in J/m out of plane. Tabulate bulk, recoverable shear,
AT1 change from preparation, wall input, midpoint friction and radiation.
The time-discrete work defect and the residual of the independent
polarized identity have different meanings. At matched slip interpolate
the cumulative accounts between endpoints. The strip measurements
below are spatial integrals only. No local energy balance or boundary
flux is inferred from them.

## Independent clock and sampling

Use $D_c=10^{-6}$ m. On each live station, independently accumulate
travel $L$ and the unit aging source $Q$. From the same accepted
parent use $h=\Delta t/2,\Delta t$ and $z=h|V_m|/D_c$ in turn.

$$
L_h=L_n+h|V_m|,\qquad B_h=(1\,{\rm s})\,e^{-L_h/D_c},\qquad
Q_h=e^{-z}Q_n+h\frac{-\operatorname{expm1}(-z)}{z}.
$$

The quotient is one at rest. Start the source and travel at zero,
including on the first outgoing interval after birth. Inactive
stations have no age. Check $B_h+Q_h$ against the actual stage clock
and $L_h$ against native travel. The inherited audit independently
integrates the unit source by Gauss quadrature. A synthetic reversal
has zero signed slip but $L=.5D_c$. Replacing L by net slip would
change the surviving contribution by .39347 s.

Use the first increasing crossing of $U_c$, the innermost positive
station's signed slip, or $U(.01\ell)$ for the fixed registration
test. Never extrapolate. At a fixed site use the two adjacent live
labels and linear interpolation. Only signed slip and travel extend
by zero to unformed stations. For clocks and traction require all
contributing samples live at both endpoints of a nontrivial time
bracket. Keep the interpolated log of $\theta/(1\,{\rm s})$ and the
log of interpolated age separately. Interpolate the actual native
friction $f-\eta V$ in Pa with $\eta=4203173.4$ Pa s/m. No sampled
clock enters a solve.

Write $P_t$ for time interpolation and $P_s$ for the fixed-coordinate
observer or strip mean. With $b(L)=(1\,{\rm s})e^{-L/D_c}$ the
temporal and spatial differences recorded in seconds are

$$
P_s[P_t b(L)-b(P_t L)],\qquad
P_s b(P_t L)-b(P_s P_t L).
$$

Their sum is the total difference between averaging the survival
and applying the exponential to the mean path. Convexity predicts
both signs. These differences do not test the native state equation.
For the independent 70 µm check, shorten the actual bracket using
a scalar root search that repeats both solves on the unchanged
parent. Check the resulting state and work, keeping the original
trajectory untouched. At local 1 and 3 $D_c$ the event variable
is interpolated **absolute travel** at 2.25 ℓ. Report interpolated
endpoint speed and the actual bracket's midpoint speed separately.

## Spatial integration and the exterior check

Compare prepared coefficients, clocks and coordinates in the same
$[-3,3]^2\ell^2$ region on each common mesh. Verify an intact outer
ring around the prepared support so its full AT1 energy is also the
energy in this window. Compare the assembled quadratic face form
with independent direct surface traces. Preserve changes of sampled
obstacle, relaxed energy and support edge when changing grid.

For the positive strike strip integrate $d-d_0$ over
$[2,2.5]\ell\times[-3,3]\ell$ in m² using exact Bernstein
antiderivatives on clipped cells. Check against a separate mapped
3 × 3 rule on every subdivision, including reflection, unit and
linear fields. Travel in metres is the spatial **mean** on the
strike interval. Integrate the piecewise linear stationary observer
exactly on its own clipped panels. Independently apply three-point
Gauss integration on these panels. An alternative uses a separate
degree-seven interpolant through each cell's native Gauss samples,
integrated on each clipped cell. It checks sensitivity to sampling.

For a wall test identify the actual minimum original exterior row.
Require its cell and face neighbors intact and its station resistance
zero. Check that all gradient, jump and flux terms vanish, so
$\Gamma'_Q=K_f h_s h_r/9$. Substitution of $H_d'(0)=2GK_f/c^2$
and $\tau=GZ$ then gives

$$
\frac{R_\psi}{K_f\int_K\psi}
=1-\frac{\int_K\psi(GZ)^2}{c^2\int_K\psi}.
$$

Rebuild both Q2 displacement components including the zero symmetry
and wall corrections from the native mixed coefficient ordering.
Evaluate gradients directly from the unit-cell nodal polynomials,
including $1/h_s$ and $1/h_r$. Integrate with 4 × 4 and 6 × 6 rules,
independent of the solver's shear and phase matrices. The integrand
has degree at most six per coordinate. Retain a deliberately
unweighted cell comparison.

## Reading the comparisons

Order corners 00, 10, 01, 11 with W changing first. Report both
differences in W and both in H, the diagonal 11 minus 00, and
interaction 11 − 10 − 01 + 00. For each repeated contrast require
common sign and smallest magnitude above twice its observed range
over the available matched discretizations, with at least two
spatial grids. Unrepeated means no second mesh at those corners.
Observed changes are sensitivities, without an assumed convergence
order. Use each single change's own smaller box as denominator for
the 2% test. Normalize the diagonal by 00. Report changes in
locations in ℓ with a .05 target. Interpret near-zero amplitudes
using absolute changes only. The directional test in PLAN uses the
same specimen throughout each refinement comparison.

For a single specimen, compare the range across all available
discretizations, including the shifted grid and the halved histories.
Divide by the smallest positive amplitude. Also give signed pairwise
changes, relative to the second member when meaningful. For travel
below 10 nm, age components below $10^{-12}$ s and work defects, use
absolute changes. A missing width is excluded, with presence counts
in the range table. At the fixed sites separate the original first
label on or beyond the target from the linear observer at the target.
Retain both signed 10 nm slip and absolute 10 nm travel. A connected
passage must reach the site from the axis and meet the level on
both traces. Record the actual enclosing endpoint times, even when
the relative-to-hold time is negative.

After the 55 µm marker failed the amplitude screen on the 6 × 4,
8 µs paths, check the three consecutive 5 µm intervals individually.
On each, merge **all** native core-slip knots from the six time,
alignment and mesh variants, including the two ends of the interval.
All three positive local amplitudes are affine between successive
knots of a path under the chosen observation rule. Each pairwise
ratio is monotone or constant on each common piece, so testing every
knot captures the largest relative spread. For the two front levels
we instead enclose each common piece by the largest following and
smallest preceding native half-length. Coefficient irreversibility
and positivity of the Bernstein basis make a connected axis length
nondecreasing, even at a DG interface. Verify both monotonicities.
This gives an enclosure for this interpolant on the tested paths.
It supplies no bound on the time integration or continuum error.
