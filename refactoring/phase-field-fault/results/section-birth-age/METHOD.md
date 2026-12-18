# Stage 18F · New section clocks on a fixed plane

## What changes

Use the 18E stationary mixed experiment at 71d094f04. The full
equations, entry algorithm, return protocol and measurement
definitions are in

~~~text
refactoring/phase-field-fault/results/finite-seed-entry/EQUATIONS.md
refactoring/phase-field-fault/results/directional-seed-growth/METHOD.md
refactoring/phase-field-fault/results/loading-timescale/METHOD.md
refactoring/phase-field-fault/results/loading-timescale/RETURN.md
refactoring/phase-field-fault/results/front-and-walls/METHOD.md
~~~

On the reflected quadrant $[0,W\ell]\times[0,H\ell]$, $\ell=.0625$ m,
use the same shear displacement $(Sr/G,0)$ on the outer specimen,
$S=82\,\mathrm{MPa}\min(t/(8\,\mu\mathrm{s}),1)$, $G=80/3$ GPa.
Hold at strain .003075 for 32 µs. Moving the normal wall thus
changes the prescribed displacement. Use fixed compression
$N=6$ MPa in friction. Relax the .20 disk obstacle with radius
parameter $1.25\ell$ independently on each grid at zero time.
Grid n has n cells per ℓ, 4s adds two strike cells on the half-box.
The 18D schedule has a 125 ns ceiling with additional early
subdivision, a fixed ramp corner, and localized releases. Halved
runs refine the schedule from zero including the ramp.

Keep the continuous Q2 correction and Q1 pressure, DGQ2 Bernstein
phase, face terms, 8 × 4 product rule, eight fixed station labels
per column, bordered sparse LU corrections, and original two
irreversible solves. For local L write $Z$ for engineering shear
including the affine strain and $I$ for the full normal integral.
With $H_d=(2G/c^2)(3G_c/(8\ell))d(1+d)/(1-d)^2$, $c=85$ MPa,
$G_c=10^4$ J/m², the stress is $\tau=(GZ-f)/(1+H_d)$ and
$U=I(H_d\tau/G)$. Both stages solve mixed equilibrium with the
phase variation $\Gamma'_Q-\int_Q \psi H_d'\tau^2/(2G)$ for test
$\psi$. For elapsed time $h=\Delta t/2,\Delta t$ from the same
parent, impose $U_h=U_n+hV_m$ and $d_n\le d_m\le d_e$. Use the
signed law A

$$
R(V,\theta)=Na\,\operatorname{asinh}\left[
\frac{V}{2\,10^{-6}\,\mathrm{m/s}}\exp(.75/a)
(\theta/1\,\mathrm{s})^{b/a}\right], \qquad f=R+\eta V,
$$

with $a=.0137$, $b=.0156$, $\eta=4203173.4$ Pa s/m. Solve for
$V_m$ with midpoint age. Endpoint equilibrium M gives $f_e$ at the
prescribed slip. Invert for diagnostic $V_e$ using endpoint age.
Only $V_m$ advances the inventories.

**One physical input varies.** Prepared sections start at 1 s.
After preparation a new column receives $\theta_b=.1,1,10$ s at
the localized low parent's time, on its first outgoing step.
The inactive high proposal is private. Preserve existing ages.
The old active columns plus the pending release are permitted at
midpoint, the midpoint columns at endpoint. Zero age and infinite
birth encode absence. A positive argument for the vectorized law
on an inactive row is scratch only, with zero rate, no saved age
and no history. Each trial starts from its accepted parent. Only
publish both stages, bounds, queue and pending release after the
original gates pass.

The private driver generates two files by exact, count-checked
substitution. The initial value enters both System.evaluate (local
nonlinear inverse and slope) and System.trial (stage inventories),
and the separate check_stage quadrature. State.initial is unchanged.
Runtime identity checks confirm the bordered solver and audit use
these copies. The normal path is Experiment → loading.main →
advance → Bordered.trial → System.stage/evaluate. No ASPECT
dispatch, material interface or production default changes.

## Independent checks

For each formed label, begin with $L=Q=0$. For both durations from
the parent, with $D_c=10^{-6}$ m, $z=h|V_m|/D_c$, compute

$$
L_h=L_n+h|V_m|,\quad
B_h=\theta_{\rm initial}e^{-L_h/D_c},\quad
Q_h=e^{-z}Q_n+h[-\operatorname{expm1}(-z)]/z .
$$

Scale the earlier unit survival by the actual initial value on
that label. Test $B+Q$ against native age, and travel against
native absolute travel. A separate eight-point Gauss integral
checks the source directly. At rest the quotient is one. Two
opposing quarter-$D_c$ increments give zero net slip but survival
$\exp(-.5)$, tested at all three ages including an absent label.

For the 1 s control only, replace $B$ on post-preparation labels
by $kB$, retaining $Q,V$ and the entire path. Compute the signed
friction before any averaging. The derivative with respect to
$\ln\theta$ has magnitude $Nb|x|/\sqrt{1+x^2}\le Nb$ for asinh
argument $x$. Because $Q\ge0$, the replay is bounded by
$Nb|\ln k|=215521.96$ Pa per decade. Compare with fully recomputed
paths at matched markers. Their difference from replay includes
timing, release, slip, speed, phase and stress feedback.

The full case identity, directory and checkpoint include both
ages. Test mismatches and compare numerical payloads including
signed zeros but skipping the six storage padding bytes of
little-endian x87 extended values. Compare the fresh unit trajectory
to the archived baseline, including high proposals. Verify retained
controls by case, SHA-256 chain of step files, independently prepared
state, pending release, parent and birth checks, and full stage audit.
Map only these unit controls to read-only inputs, preserving the old
checkpoint identity. Recompute the legacy split cases. Compare the
whole prefix, high proposal, first bracket and outgoing initial
conditions recovered by inverting each stage age update. Restart
before localization, from the low parent and after a forced split
of the outgoing proposal. Keep the original target after its half.

## Matched measurements

Use the first increasing crossing on the hold of the innermost
positive signed slip $U_c$. Repeat 70 µm at fixed $s=.01\ell$.
Retain the enclosing endpoints and linear fraction. For selected
70 µm observations find the end time by root search with a fresh
shortened solve on the original parent and release. Keep the main
trajectory unchanged. No extrapolation. At +24 and +32 µs use
accepted endpoints. At each site interpolate neighboring native
observations linearly. Require live labels throughout the interpolation
for age, rate and friction. Slip and travel alone have a zero extension.
Use endpoint signed speeds for markers and keep actual step $V_m$
with neighbor records. Evaluate nonlinear laws on each native stage.

On positive strike integrate linear travel from $2\ell$ to $2.5\ell$
and divide by width. Also integrate the cellwise eight-station
interpolant for a sampling check. Integrate $d-d_0$ over the same
strip through $|r|\le3\ell$ with clipped Bernstein primitives. Check
both integrals independently by split Gauss rules. Interpolate field
coefficients before locating connected .002 and .020 axis lengths,
stopping at the first gap. Record both DG traces at the three sites.
Sample component counts separately at 8 and 16 subdivisions per
direction. Positive cell support remains a native gate.

Use the full reflected energy account in J/m. For a partial step
take the same linear fraction of each cumulative endpoint change,
including wall input, midpoint friction, radiation and work defect.
Report differences at 70 minus 60 µm. The defect equals input less
stored changes and dissipation. Its independent polarized identity
residual measures a different error. No strip energy balance is assumed.

## Decisions

Subtract matched 1 s values before comparing meshes. Divide by the
matched control where meaningful. For a wall move difference these
changes in physical units and difference their percentages in
percentage points. Use absolute changes for tiny values, work
defects and fixed-wall work increments. Each single-age spread is
range divided by minimum positive amplitude. Keep the empirical 2%
and .05 ℓ screens distinct from practical effect size. Resolve a
sign only on at least two spatial grids with common sign and minimum
magnitude greater than twice the observed range. Test
$D=\Delta s-\Delta r$ with $\min D>2\max(.05\ell,\operatorname{range}D)$.

Merge all native knots with 60, 65 and 70 µm across ages and repeats
in each box. For wall comparisons merge both boxes on matched grids.
Amplitudes and their physical contrasts are affine on each piece.
Each ratio with a positive affine denominator is monotone or constant.
For a common sign, the minimum magnitude minus twice the range is a
minimum of affine functions, hence bounded below by endpoint values.
Apply this at corresponding slips throughout, without treating
along-path growth as numerical uncertainty. Enclose differences
of percentages by subtracting the two separate endpoint ranges.

For fronts use preceding and following native lengths to enclose
each piece, subtracting opposite bounds for a contrast. Nonnegative
Bernstein basis and coefficient irreversibility imply monotonicity.
Tighten .002 strike bounds by evaluating the same interpolated
axis profiles at .01 µm intervals and again subtracting opposite
bounds. These enclosures only cover the observation rule on the
computed histories. No convergence order or continuum error follows.
