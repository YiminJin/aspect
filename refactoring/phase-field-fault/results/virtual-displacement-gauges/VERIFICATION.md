# Stage 18H verification

Tracked clean base 326577c45ac538269db515e56aa0a11472ed689a
on YiminJin/aspect experiment/nodal-cohesive-friction.
Plan 194ca7978 preceded the calculations. Commit 049b5cb20
records the two strip-only decisions before virtual wake processing.
Commit 87026f2d8 contains the checks, registration, reduction and plot.
No new coupled solves, production edits, acceptance changes or push.

## Reproduction

From the worktree root, with the native controls in place

~~~sh
h=refactoring/phase-field-fault/results/virtual-displacement-gauges
bash "$h/verify.sh" "$PWD/build-18g-c04a52b5d"
python3 "$h/check_exports.py" "$h/data"
python3 "$h/check_exports.py" "$h/data" "$PWD/build-18h-326577c45"
MPLBACKEND=Agg python3 "$h/figure.py" "$h/data" "$(mktemp -d)"
~~~

One single-thread Python worker, no MPI. The full shell replay
took 85.72 s elapsed, 79.88 s user and 3.10 s system. Native files
remain read-only. In order, the original archive, linked control
root, first processing root and fresh replay are

~~~text
build-18g-c04a52b5d
build-18f-71d094f04
build-18h-326577c45
build-18h-qb372wOv
~~~

The replay reproduced all compact numerical exports and the figure
byte for byte except for CPU timings in the internal table. The
standard-library check independently rebuilds paired decisions and
gaps from compact measurements. It checks 224 pairs, 56 tests and
1,152 paired perturbations. A pair here counts a particular grid,
target, wake definition, measurement and registration. The 43
histories include the nominal P zero and two outer controls.
With the optional private root, a separate piecewise linear
interpolation in nm reproduces 4,608 individual shifted strip and
wake changes to within 8e−12 nm.

## Call path and state

~~~text
refactoring/phase-field-fault/results/finite-seed-entry/slab.py
refactoring/phase-field-fault/results/loading-timescale/loading.py
refactoring/phase-field-fault/results/initial-state-identifiability/hypotheses.py
refactoring/phase-field-fault/results/virtual-displacement-gauges/archives.py
refactoring/phase-field-fault/results/virtual-displacement-gauges/gauges.py
refactoring/phase-field-fault/results/virtual-displacement-gauges/sample.py
refactoring/phase-field-fault/results/virtual-displacement-gauges/verify_gauges.py
refactoring/phase-field-fault/results/virtual-displacement-gauges/decision.py
~~~

The historical loading driver owns the target queue. It saves
the accepted physical midpoint and endpoint produced by the
bordered solver. Rebuild the private 18G driver copies in the
new root and compare their bytes with the originals. Recreate
the stationary plane and relaxed seed, compare the native initial
state and check binary64 input identities, legacy 18E/18F mappings,
ordered checkpoint SHA-256 chains, grid dimensions, targets and
release masks. Compare event columns, rows, low/high times and
proposals with 18G. All 19,432 accepted steps and 316 events
accounted for, zero pending releases, rejections or terminal
stops, all at 40 µs. The 18G compact physical and ledger checks
passed again with the recorded qualifications. The underlying
full stage audits and contact probes are prior verified evidence
bound to those histories. They were not rerun.

Use only accepted endpoints, excluding midpoint, high proposal
and retry states. Check both clocks and imposed shear at every
step. The 8 µs linear ramp ends exactly at the hold boundary.
The first hold sample is that boundary and all 13,826 hold
samples have exactly 82 MPa imposed shear parameter. Compression
is 6 MPa. Recover the old internal markers by clipped trapezoids
of the linear station interpolant. Check signed slip and travel
at 60, 65 and 70 µm against 18G to $10^{-16}$ in SI. On the
unit grid-3 case the 60–70 interval is 3.990641225 µs and M, W
are 2.007187527 and 5.644216638 µm.

## Displacement operator

The mixed unknown is a continuous Q2 correction plus Q1 pressure.
Use the existing wall observer to scatter the two displacement
blocks into a zeroed positive quadrant with normal coordinate
as row index. Tangential unknowns exclude both normal ends and
the outer strike edge. Normal unknowns exclude both strike ends
and the outer normal edge. The remaining $n_x n_y$ pressure entries
do not enter the gauge. Tangential displacement is even in s
and odd in r, normal displacement has the opposite parities.

With $G=80/3$ GPa and $\ell=.0625$ m use
$J_h=2[u_s^{corr}(s,h)+hS/G]$ and $j_h=J_h-2hS/G$.
The upper minus lower convention preserves signed motion.
A constant translation on both sides cancels. Evaluate nodal
Q2 at fixed physical points and integrate the local polynomial
primitives on each clipped strike cell. For the strip and
window divide by the actual lengths .5 ℓ and .10 ℓ. Measure
the point independently at 1.50 ℓ. No DG interpolation enters J.

Nominal increments at the internal crossings in µm

| h/ℓ | M | W | Wake window |
|---:|---:|---:|---:|
|.5|1.33280941|1.83523081|1.83516165|
|1|1.87665147|2.29834707|2.29820834|
|1.5|1.68065843|1.76954538|1.76942376|
|4|0|0|0|

All supplied values agree within half a last printed digit.
The imposed contribution is 384.375 µm at ℓ and 1537.5 µm
at the wall. Both wall corrections vanish, so the total jump
is constant on the hold and the subtracted jump is identically
zero. All 86 wall thresholds are absent.

Across 294 distinct endpoints bracketing the two registrations,
compare the analytic moments with split five-point Gauss rules,
both closed-cell traces, and independent integration of
$\partial_r u_s$ through the clipped normal panels, including
the affine field. The manufactured field combines a quadratic
strike factor with $r(1-r/H)$ on the positive half, vanishing
at both exterior walls. Nonzero sentinels in the normal and
pressure blocks exercise component selection. Reversing the jump
sign on this field would err by over .1 m.

| Absolute check | Maximum defect (m) |
|---|---:|
|Translation / affine shear|0 / <1e−17|
|Manufactured polynomial|1.53e−16|
|Clipped means and points|1.09e−19|
|Adjacent traces|0|
|Normal derivative integral|3.26e−18|
|Native stress partition|1.58e−19|
|Full A inventory versus slip|4.97e−23|

The $10^{-15}$ m absolute gate on the integral comparisons allows
roundoff on zero and millimetre-scale totals. At every native
station on complete panels reconstruct the accepted endpoint
from its displacement, DG phase and signed multiplier f. With
the original compliance H, $Z=S/G+B u$, $A=H(Z-f/G)/(1+H)$
and bulk $t_{sr}=G(Z-A)$. The cohesive stress is $t_{sr}-f$.
Check Z independently with separate Q2 component derivatives.
Use the native normal weights on **only** the panels within h,
double by symmetry, and check the sum of A, $t_{sr}/G$ and
$-\partial_s u_r$ against J. The full A integral is internal
slip. At .5 and 1.5 ℓ on odd normal resolutions a panel is cut.
Only the Q2 derivative check applies there. Never apportion
nonlinear native station values by a fractional panel length.

Example at h = ℓ, grid 3 unit control, original times. All
changes in µm. The two native stations straddle the wake point.

| s/ℓ | Full A | Excluded A | Inside A | Elastic | Signed cross | J |
|---:|---:|---:|---:|---:|---:|---:|
|1.46943|5.7960|.7387|5.0573|−3.0798|.3346|2.3121|
|1.53057|5.4924|.7053|4.7871|−2.8944|.3916|2.2843|

Omitting the cross term here would shift J by hundreds of nm.
The elastic change offsets much of the included slip. These
station values illustrate the mechanism. The wake gauge itself
comes from the continuous polynomial.

## Timing, damage and discrepancies

Interpolate linearly between the two bracketing endpoint
observations, reconstructing all nonlinear terms first. The
exact s = 0 axis at h = ℓ sets both thresholds for all spacings.
Each of 86 internal and 86 axis crossings was unique and increasing.
Axis slopes range from .55622 to .57399 m/s at the lower and
.75765 to .78239 m/s at the upper threshold. All 1,032 shifted
crossings were also unique with slopes .55622–.78941 m/s.
No extrapolation. The .5 ℓ axis diagnostic has 87 negative steps
between 11.875 and 14.25 µs, down to −.287 nm per step. No strip,
wake, window or primary trigger reversal occurred on the hold.

For position labels take extrema over the clipped Bernstein
trace on every touching cell at both axis gates. Positive phase
denotes damaged material, without imposing a new physical width.
For all interior spacings the axis, point and window are inside
damage. At h = ℓ the point spans .0371–.0534. The strip is
entirely damaged at .5 ℓ. At ℓ it intersects damage at 86/86
markers and is entirely inside at 78. At 1.5 ℓ it intersects at
78 and is never entirely inside. The wall is intact.

During processing, a legacy event count printed as 8.0 required
numeric parsing. Exact equality of independently evaluated ramp
midpoint shear first failed on grid-3 I− step 5 by $1.16\,10^{-10}$
Pa at 720703.125 Pa. The solver averages endpoint loads while
the observer evaluated the ramp at midpoint time. Retain the
18G $10^{-6}$ Pa check and exact hold equality. A rounded CSV
clock also failed a bitwise endpoint comparison. The private
marker tables now retain round-trip precision and endpoint
equality passes. Rounding paired increments before checking a
near-zero secant denominator introduced a $2.61\,10^{-8}$ nm
error. Full-precision pairs pass the unchanged export check.

## Compact tables

~~~text
refactoring/phase-field-fault/results/virtual-displacement-gauges/data
~~~

| Table stems | Contents |
|---|---|
|internal, candidates, fit− and fit+, chosen|Native hashes, internal increments in m and duration in s, archived strip candidates, residuals and first passing offsets|
|signals, gates, reversals|Signed increments in nm, timing brackets in s, thresholds and individual negative steps|
|checks, partition, positions|Maximum defects in m, nominal native contributions in µm and phase extrema over both displacement gates|
|pairs, tests, slopes|Matched residuals, sign tests, gaps and slope sensitivities in nm except dimensionless slopes, counts and flags|
|trigger, budget|Signed shifts per path and per pair, sampled limits in nm|

In the tables h is in ℓ. The internal trigger uses the innermost
station. The axis trigger uses the exact symmetry axis. The slip
rows use the original travel observer. A zero sign-test code
means the spread test failed. The paired flag tests repeatability
and leakage only. Check the match count and independent gaps
separately. Zero error limit means no positive allowance.
For the trigger table dR is the signed change in W minus s times
the change in M, with the unperturbed same-grid secant. In the
budget max_common refers to a shared perturbation of both models,
max_together to shifting the two thresholds in the same direction
on one path. The sampled limit covers all four sign pairs.
