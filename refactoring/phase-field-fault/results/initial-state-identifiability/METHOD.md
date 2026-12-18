# Initial state versus a persistent coefficient

## Frozen experimental contract

Private stationary quadrant, clean tracked base
c04a52b5d94a911d293ba68afc41db67a9462db6 on
experiment/nodal-cohesive-friction. The following earlier
specifications and their original numerical gates apply.

~~~text
refactoring/phase-field-fault/results/finite-seed-entry/EQUATIONS.md
refactoring/phase-field-fault/results/directional-seed-growth/METHOD.md
refactoring/phase-field-fault/results/loading-timescale/METHOD.md
refactoring/phase-field-fault/results/loading-timescale/RETURN.md
refactoring/phase-field-fault/results/front-and-walls/METHOD.md
refactoring/phase-field-fault/results/section-birth-age/METHOD.md
~~~

Use the .20 disk obstacle of radius parameter $1.25\ell$,
$\ell=.0625$ m. Relax separately on each mesh without aging.
The straight plane and its eight quadrature labels per strike
cell stay fixed. The 6 × 4 and 8 × 4 half-boxes use the same
strain history. Shear displacement on the exterior is $Sr/G$
along strike, $G=80/3$ GPa, $S=82$ MPa times the linear ramp from
0 to 8 µs and then constant for 32 µs. Compression in the signed
law is fixed at $N=6$ MPa.

Use the original continuous Q2 displacement correction, Q1
pressure, DGQ2 Bernstein phase, interior penalty and 8 × 4
integration. For engineering shear $Z$, full normal integral
$\mathcal I$ and the 18F local compliance factor $H_d$, solve
the original mixed equilibrium with
$\tau=(GZ-f)/(1+H_d)$, $A=H_d\tau/G$ and $U=\mathcal I A$.
For test $\psi$ the phase row is
$\Gamma'_Q[d](\psi)-\int_Q \psi H_d'\tau^2/(2G)$.
Preserve both irreversible inequalities $d_n\le d_m\le d_e$.
At elapsed $h=\Delta t/2,\Delta t$ impose $U_h=U_n+hV_m$.
Use midpoint age in the midpoint inverse and solve endpoint
equilibrium at the resulting full slip. Endpoint speed is diagnostic.
Keep 18D's 125 ns ceiling, early subdivision and localized entries,
or halve the schedule from preparation. Grid n has n cells per ℓ.
4s adds two cells over the strike half-length.

## One input differs between hypotheses

Every prepared label starts at 1 s with $\mu=.75$. On a newly
formed label I starts at $k$ seconds with the same coefficient.
P starts at 1 s with $\mu=.75+b\ln(10)z$ for its entire life.
Use $a=.0137$, $b=.0156$, $\eta=4203173.4$ Pa s/m, $D_c=1$ µm.
For age in seconds and rate in m/s, define

$$
v_* = 2\,10^{-6}\exp[-(\mu+b\ln\theta)/a],\qquad
R=Na\,\operatorname{asinh}(V/v_*),\qquad f=R+\eta V.
$$

The case includes both ages, mode and round-tripping binary64
offset, in addition to all prior geometry, loading and schedule
fields. The prepared mask comes from the independently relaxed
seed. With stationary labels it and the native birth time identify
the same population at every accepted stage. Check this equivalence.
An absent section has zero age, infinite birth time and no clock.
A scratch argument on a zero-capacity row cannot create history.
The original active mask permits the existing columns and the
low parent's pending release. Preserve that parent's time for
all eight births. Retries start from it again with revised targets.

The private driver generates the earlier two checked copies and
changes only the coefficient dependency. Hypothesis.plane supplies
the coefficient by original material identity. The 18D advance
function calls Bordered.trial and the inherited stage/evaluate
and correction machinery. The local inverse solves
$hV+C f(V,\theta_h)=g$, with $C=\mathcal I[H_d/(1+H_d)]/G$,
$g=\mathcal I[ZH_d/(1+H_d)]-U_n$. Its starting scale, signed
resistance and tangent all use the same coefficient. For
$x=h|V|/D_c$,

$$
\theta_h = e^{-x}\theta_n + h(1-e^{-x})/x,\quad
\frac{df}{dV}=\eta+
\frac{Na+Nb[(\theta_n(1-x)+h)e^{-x}/\theta_h-1]}
{\sqrt{V^2+v_*^2}}.
$$

Use the continuous limit at zero. Endpoint inversion uses $h=0$
with the advanced age. The independent native stage audit uses
positive birth time on live labels and the power form of the
friction argument. The slope check differences a separate
12-point source quadrature at fixed incoming state for both
durations. The production ASPECT path has no new interface.

## Direct replay and actual histories

With $L$ the absolute travel since formation, independently advance
from the parent at each duration, using $V_m$ at both stages,

$$
B=(1\,{\rm s})e^{-L/D_c},\qquad
Q_h=e^{-x}Q_n+h[-\operatorname{expm1}(-x)]/x .
$$

On a common unit trajectory, new-label age in I is $kB+Q$.
P stores $B+Q$ and uses $10^z(B+Q)$ as its effective age in the
unit-coefficient friction formula. At $z=\log_{10} k$ the two
arguments coincide when $Q=0$. Only I loses the perturbation
when $Q\gg B$. Neither replay changes the seed. Use actual
$B_{\rm initial}=\theta_{\rm initial}\exp(-L/D_c)$ for each
history's reported fraction. Evaluate fractions and nonlinear
resistance **per live label and endpoint** before temporal and
spatial averages. Site speeds are signed endpoint diagnostics,
friction excludes radiation. The full-feedback comparisons solve
all fields afresh, including later release times.

For a native label with parent gap $g_B=B_{\rm initial}-Q>0$
and constant rate $\lambda=|V_m|/D_c$, equality occurs after
$\log(1+\lambda g_B)/\lambda$ within a crossing step, or $g_B$
at rest. Check the source equation there. Keep unreached labels
explicit through the end of the hold. The separate prescribed-rate
tests start from a unit label at formation or late in the hold.
They exercise rest, reversal and the unchanged prepared control.

## Match once

Use the first monotone crossing on the hold of innermost signed
slip $U_c$. Interpolate between accepted endpoints in that coordinate.
Repeat with the fixed .01 ℓ registration. Never extrapolate.
Mean travel integrates the linear station interpolant clipped
at the prescribed ends, checked with split Gauss integration.
Integrate phase gain since relaxation over the positive strip
through both normal sides to $3\ell$ with clipped Bernstein
moments and an independent rule. For whole-specimen energy
take the same fraction of each cumulative change between endpoints.

Let $M$ denote the **increment** in mean absolute travel from 60
to 70 µm over $[2,2.5]\ell$. On grid 3 alone solve P at 0 and
±1, check each signed bracket and use
$z_*=\operatorname{sign}(\ln k)(M_I-M_0)/(M_{\rm outer}-M_0)$.
Require $|E|=|M_P-M_I|\le .001 M_0$. Allow at most two additional
bracketed secants clipped to the inner 98% of the current
interval. Freeze the first successful value per sign at full
precision before measuring any withheld observable. On every
other path leave its residual intact.

The primary withheld $W$ uses the same increment at $1.50\ell$,
linearly interpolated from the two adjacent live labels. Check
the signed increment, the mean over $[1.45,1.55]\ell$, separate
halves and the sites at 1.75 and 2.25 ℓ. Compare both $D=W_P-W_I$
and $D-sE$ with $s=(W_P-W_0)/(M_P-M_0)$. Check the local alternative
slopes between the outer endpoint and the fitted value and between
zero and the outer endpoint. This projection is only a sensitivity
test. It never replaces a solved path.

## Resolution and uncertainty

Test each sign, registration, wake observer and box separately.
Require the same sign and minimum absolute value above twice
the full observed numerical range, for both raw and corrected
differences, with consistent direction. Also require minimum
$|D|$ above twice maximum $|sE|$. Evaluate absolute observables
against 2% spread divided by the smallest positive value, and
axis locations against .05 ℓ. Use the union of accepted knots
on both 60–70 and 65–70. Positive amplitude ratios are monotone
or constant on each affine piece. Enclose connected axis lengths
between bracketing native values by Bernstein positivity and
irreversibility. These empirical screens do not bound continuum
error. Report additional separate screens on increments.

For independent numerical ranges $[i_-,i_+]$ and $[p_-,p_+]$ in
nm set $g=\max(p_- - i_+,i_- - p_+)$. Nonpositive $g$ means
overlap even at zero measurement error. The supremum of symmetric
additional bounded error per wake prediction for disjoint ranges
is $g/2$ when positive. Require strictly smaller errors. Repeat
with $W_P-sE$ and take the more conservative result. If both
strip and wake increments have bounded errors $\epsilon_M$ and
$\epsilon_W$ per prediction, a sufficient first-order condition
is $2(\epsilon_W+\max|s|\epsilon_M)<g$. Also check the bracket
slopes. This is a deterministic allowance based on the measured
ranges and a local linearization, with no assumed laboratory
precision or probability model.
