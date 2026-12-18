# Stage 19A verification and measurement protocol

## What was checked

The frozen plan precedes the curved runs. The mixed and phase operators
in `operators.py` share a single physical chart in `chart.py`. A single
station array follows a section from bottom to top. The coefficient
columns stay whole even where a quadrature interval splits. The disk
obstacle and its relaxation use the actual mesh. `propagate.py` calls
`mechanics.py` twice per interval via `trial`. Only a passing
`physical.audit` publishes the endpoint, its two stage records, the
pending releases and remaining absolute targets. The parent is immutable.
There are no changes to the ASPECT call path.

The checks below refer to CSVs in `data`. SI unless marked otherwise.
A prepared or newly released section starts at 1 s, independently of
coordinates and load. This choice carries forward the Stage 18H decision.
A clock is absent in intact columns. The incoming, midpoint and endpoint
phase constraints use the actual preceding lower bound, including the
midpoint as obstacle for the endpoint. An active bound must have a
nonnegative reaction within the row tolerance. A moving coefficient must
annul that row. The tolerance in J/m is $10^{-10}/3$ times the minimum
of nominal strike width and sampled physical strike-face normal width
in metres. Normalize complementary projections by the AT1 linear
mass per test function. The frozen limits are listed in PLAN.md.

* **Geometry and power.** All nine (α, β) charts on grid 3.
  The analytic global bound is in EQUATIONS.md. The smallest sampled J
  was .59875. The largest foot, area, arc and normal-length errors
  were 8.33e−17 m, 7.24e−18 m², 6.67e−16 m and 1.00e−15 m.
  Inverse gradients on exact Cartesian lifts agreed within 2.23e−16.
  Rigid, extension, shear, divergence, wall and transpose checks passed.
  Each full pressure Gram matrix had one null mode to 1.52e−19
  and the next eigenvalue above 9e−7. The omitted pressure equation
  and the physical mean are checked after each solve. The relative
  work error was at most 4.09e−15. Omitting $J^{-2}$ gave .00827
  on the bends. Cancellation and independent $J^{-3}$ compliance
  errors stayed below 4.81e−15 and 6.67e−16.
* **Tangent.** `variations.py` changes displacement, pressure, phase,
  rate and resistance in the bent zone. It evaluates the original
  equations with separate Cartesian and phase actions and integrates
  the aging source by Gauss quadrature. It also compares a fresh
  condensed residual with the actual Newton blocks. At perturbations
  .1 and .0001 the midpoint mixed relative error falls from 3.42e−6
  to 4.04e−12, phase from 7.34e−8 to 7.33e−14, station balance from
  1.09e−4 to 1.10e−10 and condensed action from 1.76e−6 to 4.96e−12.
  Both stages show the second-order range then roundoff. See `tangent`
  for separate pressure and signed-law errors. The one-sided entry in
  column starting at $2\ell$, row 5080, gives a constrained reaction
  67.500764 MPa. At coefficient 1e−13 the capacity was 5.93e−28 m/Pa,
  relative reaction error 1.42e−16 and variation error 8.28e−12 J/m.
  Its constrained velocity test cancels opposite local motions.
* **Quadrature.** On fixed, discontinuous coefficients use both
  consistency terms and mapped penalty. From 8 × 4 to 12 × 10 the
  separate gradient and face forms change by 1.53e−9 and 5.43e−8,
  and the station work by 6.32e−6 on scale 21.28. At 8 × 8 the last
  difference is 5.25e−11. Counts 304, 380, 456 retain every actual
  station. The unsplit flat twin has 288. See `quadrature`.
* **Controls.** No unseeded entry on either sign or flat. Tested
  all 7776 rows at the ramp and hold stages with the analytic stress.
  Smallest margin .06934256. A relaxed seed held to 44 µs at zero
  shear keeps all coefficients and zero slip, its 64 clocks age
  normally. These analytic paths use the corner and end, with the
  monotone ramp bound between. At 16 µs on 30/6 the largest
  coefficient increase was .001415, clocks 64 → 64, peak travel
  10.695007 µm and fracture gain .015918 J/m. On 82/70 these were
  .001692, 64 → 80, 11.934918 µm and .013360 J/m. Both agree with
  18B to 8.34e−12 ℓ on the traces and 3.37e−15 J/m on the gain.
  A comparison first multiplied that old energy by four again.
  Its .047754 J/m discrepancy is exactly three old gains. The 18B
  evaluator already applies the full-box factor. The tiny release
  on 82/70 is distinct from finite passage.

## Flat reproduction

Verified SHA-256 chains of the four native prefixes against the 18G
register. Continued with the original quadrant driver from 40 to 44 µs.
Reflected the two displacement components with opposite parities,
pressure odd in both coordinates, phase and station fields even.
The full unsplit solve used no reduction. Grid 3 starts with 400
positive coefficients, support through $1.33333\ell$, 8 columns,
obstacle energy 113.41361638 J/m and relaxed energy 113.40834482 J/m.
Compared both stages of every step with equal clock masks and
individual histories. Through step 401 maxima were 1.24e−14 in phase,
9.03e−19 m in displacement correction, 1.62e−6 Pa in centered pressure,
1.44e−18 s in time and birth, 7.77e−14 s in age, 1.69e−18 m in slip
and travel, 4.29e−17 in local variation, 8.76e−5 Pa in resistance
and 1.16e−11 m/s in rate. The gauge shift is applied before comparison.
See `flat` for paired stored energies and `flat_max` for field maxima.
The sampled energies agree to 4e−11 J/m. On all endpoints and both tips
the largest trace difference was 5.69e−14 ℓ and the largest finite
passage bracket discrepancy was 1.44e−12 µs (`flat_passage`).

| µs | Full .020 tip / ℓ | First positive slip, µm |
|---:|---:|---:|
| 16 | 1.606864 | 38.517710 |
| 24 | 1.834226 | 44.885483 |
| 40 | 2.485345 | 73.197739 |
| 44 | 2.713621 | 86.834298 |

All four straight grids reproduce the quoted upper times and step counts
at 1.75, 2.25 and 2.50 ℓ and miss 2.75 ℓ by 44 µs. The full grid 3
work defect summed to +.00222537 J/m. The largest identity gap was
1.302e−11 J/m and the wall reaction discrepancy 3.36e−12 J/m.
Smallest exterior reaction divided by physical mass was .017854.
There were no physical rejections on the full flat path.

## Formation, retries and sparse corrections

The minimum normalized reaction runs over every allowed intact row at
both stages. A negative trial brackets loss of admissibility with
all stations of the old columns solved again at each proposed time.
Accept the lower state only, with the pending column mask. A tie must
attain the minimum on both sides to 1e−12 in normalized units. Test
the full outgoing obstacle problem and individual birth ledger. The
bracket is a numerical uncertainty interval. At some upper ends the
individual tied reactions have mixed signs of order 1e−14, even when
the minimum has crossed. `release` retains these signs. For the first
and last primary entries probe both sides at up to .001 of the proposal
from the identical parent. The four tied flat rows then all change sign.

For this independent test hold the station forces fixed, zero on the
candidate. For a one-sided unit coefficient v let ΔF denote the change
in F, $w=Z-Rf/G$, $b=B^TW\Delta Fw$ and
$K_t=K-B^TW(F+\Delta F)B$. Completing the square after re-equilibration
gives the exact energy change
$t\Gamma'v+t^2v^T\Gamma''v/2-G(w^TW\Delta Fw+b^TK_t^{-1}b)/2$.
Use forward quotients at 2e−6, 1e−6 and 5e−7 with two extrapolations.
Require agreement within 1e−10 normalized and opposite signs.
The last flat bracket at 43.75006693 µs used 32 probes. Its wider
independent signs are +.000383 and −.000269. No capacity cutoff.

Cold replay reproduces the first bracket, outgoing fields and clocks.
Discard a converged released trial and split its duration. Compare
each half after cold restore with an independent in-memory solve and
repeat the physical audit. A changed birth age must fail restoration.
Reaching a time target by resuming from the preceding native target
exercises the same production of intermediate records. On an audit
failure the driver saves both the failing trial and parent and stops.

SuperLU solves the baseline. The optional sparse UMFPACK route has
separate symbolic and factor timing. Both apply a residual correction.
On the displayed centrally symmetric geometry the admissible
corrections under central inversion have odd Cartesian displacements,
even scalar pressure, phase and station reactions. Project the
bordered system by those lifts only for symmetric free and station
masks. Normalize paired reaction columns by √2 so their negative
identity block is unchanged. Keep the central pressure freedom and
zero odd central correction. Fall back to full corrections after five
iterations or for asymmetry. Never restrict the residual, tie search,
accepted history or diagnostics. Repeating flat step 200 from its
native parent took 1.93, 1.15 and .62 CPU s with SuperLU, UMFPACK
and restricted UMFPACK. Largest phase difference 2.41e−17 over the
three replay intervals. The first released step used full corrections.
See `linear-3_f_0`. These comparisons test this branch of equilibria,
without proving uniqueness against symmetry-breaking perturbations.

## Reading the observations

`sections19.py` visits both ends in order from zero, splits at all grid
and analytic joins, and includes both traces on faces and isolated
contacts. On $z=0$ the transverse coordinate ρ is monotone on each
piece (differentiate its implicit equation). Restrict the biquadratic
to the rectangle enclosing the two endpoints in (ξ, ρ). A lower bound
from all nine Bernstein controls certifies the whole segment. Otherwise
bisect left first, stopping at a failed first point or an unresolved
length of $10^{-11}\ell$. This is a conservative connected trace.
Compare with the independent quadratic roots where the reference lies
on the mesh line. Test a manufactured interior gap and a downward jump
on all nine charts. A positive-cell island fails the stage check.
At sampled endpoints duplicate the DG faces and label four-connected
threshold sets on 8 then 16 subdivisions per element. Report Cartesian
extents of the component seeded at the origin and counts. This latter
sampling has finite resolution and cannot exclude arbitrarily small
detached level sets.

A formation record gives the lower accepted clock (birth) and first
endpoint with the new live stations. A finite crossing uses the previous
and first passing accepted endpoints. Missing upper times are censored
at the last observation. Report both the first outward native station
and piecewise linear interpolation to the exact marker with zero slip
and travel on unformed labels. Keep the level curves on the actual
guide. A section length uses the integral of g, distinct from a
Cartesian contour extent. For slip registration interpolate d and
station histories between bracketing endpoints at the target on the
first positive station, then repeat the observations. Report the
bracket index and fraction. These interpolated states do not enter
equilibrium or history. Integrate travel piecewise linearly in ξ over
the clipped strike interval, verify by Gauss integration and give the
arclength-weighted alternative.

`windows19.py` intersects each physical Cartesian window with the chart.
Split ξ at all edges, edge intersections, guide joins and inverse images
of the corners. At each ξ intersect the resulting y interval with
the strip limits and each cell in ρ. For these inputs horizontal edges
remain strictly monotone in x by the determinant bound and
$|p y_\xi|\le .0064$. Integrate with the physical determinant
independently at orders 6 and 12 in both coordinates. Obtain area
and first moment of **added phase**, with a common physical window.
Linear physical density $1+y/(4\ell)$ has mass $3\ell^2$ and centroid
$.75\ell$. Its interpolant first failed a 1e−9 m² exact-mass test by
2.36e−8 m² at flat β = 1. Physical y on this shifted grid contains the
quintic Y, outside Q2 in ξ. Exact physical linear moments then passed
to roundoff and the interpolation errors remain in `observation`.
The even test interpolates $\exp[-(x/\ell)^2/12-(y/\ell)^2/3]$ into
DGQ2 through the same observation pipeline.

At fixed Cartesian x intersect all DG faces, invert the physical
map, retain jumps and linearly locate the .020 edges of the interval
containing the sampled maximum. Take the lower trace where x lies on
a flat strike face. Report all interval counts and missing contours,
ridge location and width. Compare 32 and 96 subdivisions per clipped
piece and a manufactured 1 mm center with 50 mm width. The ridge is
a sampled maximum and can jump across nearly equal peaks. In `stress`,
take actual Cartesian projections at the closest normal quadrature
level to the section foot, averaging equidistant levels. The signed
z column gives one of these offsets in mm. Subtract the centered
pressure from the normal deviatoric stress to obtain tensile-positive
normal stress. The absolute local shear centroid uses $|A|\,dz/J$,
without identifying it with a phase ridge or changing the prescribed
6 MPa effective compression.

## Short curved gate and the first failed search

The full positive bend reached 8, 16 and 24 µs with .020 positions
1.223863, 1.605531 and 1.829079 ℓ, .002 positions 1.583045, 2.051003
and 2.236835 ℓ and initial-station slips 25.142479, 38.517672 and
44.882470 µm. Both tips passed the warning condition at 1.75 ℓ.
At ξ = 1.802761 ℓ the signed slip at 24 µs was 2.632238 µm.
The .002 position was still short of 2.25 ℓ. The analogous flat
values were 2.676739 µm and 2.254578 ℓ. Two rows tie at the bent
first release instead of four. Cold replay passed including split
and mismatched clock refusal. The largest reduced vs full phase
difference over steps 89, 175, 200 was 2.23e−17. The independent
comparison and the full residual are both required.

Step 314 of the positive bend rejected a 125 ns proposal ending at
33.375 µs. See `retry-3_p_0` and `search-3_p_0`. Rerunning from the
native parent reproduced the exact exception, including row 3971
(column 9). The raw unaccepted state is retained separately. Newton
met a cycle in the endpoint phase constraints with a .54036 J/m
row residual after 60 iterations. Its last four first-correction
free set sizes recur as 1428, 1840, 1842 and 1456. The full,
unprojected search from that parent also cycled in the early
iterations. A diagnostic trace stopped after 51 corrections.
The accepted parent in that column had peak coefficient 3.263e−7,
slip at most 2.786e−12 m and GC from 3.96e−13 to 9.687e−10 m.
The largest value was already above the 9.313e−10 m search switch,
leaving widely disparate station scales in an unrestricted pivot.
The endpoint repeatedly released and reclamped rows in that column.
This localizes the failure without proving the threshold caused it.
The discarded attempt cost 400 corrections. The same accepted parent
gave two 62.5 ns steps with phase residual ratios .04191 and .14573
and work errors 1.04e−16 and 2.61e−14 J/m. The retry changes
integration resolution locally. Keep its effect distinct from
entry localization accuracy. No row tolerance changed.

`support19.py` inverts the map at the displaced ridge and at the
guide and gives the offset relative to the resolved .020 width.
It independently forms dz from the transverse metric and checks
U, spring energy, the conjugate product fU and
$G(A^2-2ZA)/2+H\tau^2/(2G)=F[(Rf)^2-(GZ)^2]/(2G)$.
Line densities integrate with J dz. `line` also reports the unweighted
normal phase centroid, the physical one, the spring and absolute
inventory centroids, and the result of deliberately dropping the
slip metric on the same A. No part of that diagnostic changes state.

## Reintegration versus solving

`integration19.py` reevaluates fixed grid-3 fields at 16, 40 and
44 µs on flat and positive charts. When ξ stations change, integrate
only history-free terms against $1+\frac12\cos(\xi/\ell)$ and the
elastic and phase forms. This includes splitting the flat rule.
When only transverse order changes, keep every force at its native
label. The largest inventory mismatch at order six is 3.20e−15 m,
above the 1e−15 solve tolerance. The corresponding maximum change in
normalized phase rows is 4.53e−8. A tighter Newton solve at 8 × 4
cannot remove this change of operator.

To test this directly, `equilibrate19.py` solves the constrained
endpoint again using 4, 6 and 8 normal points, identical prescribed
U, identical preceding midpoint obstacle and full mixed and phase
equilibrium. There is no trajectory or new history in this probe.
The worst inventory residual falls to 2.25e−21 m and the maximum
phase ratio is .261 or less. All station masks persist. The maximum
changes from the native solutions are 6.17e−10 in phase, 1.44e−14 m
in displacement, .0186 Pa in pressure, .00274 Pa in resistance and
2.43e−8 J/m in spring energy. For the positive bend at 44 µs,
normal orders six and eight give phase changes of 6.079995e−10
and 6.079982e−10, respectively. These fixed-U comparisons isolate
integration error and do not bound its accumulation through events.

## Grid 4 recovery and bounded searches

The first grid-4 worker exited with signal 15 just after step 107,
without a solver exception. The last complete audit block ended at
step 100. Retained the seven additional snapshots separately, restored
step 100 including the pending formation, and compared all 27 entries
in each file with `numpy.array_equal`. All matched (`resume`).
The interruption adds about 20 wall seconds outside the retained
cost record. Its cause is unknown.

A second expensive nonlinear search occurred on grid 4, β = 0,
positive α, step 269, target 27.625 µs. At 27.5 µs the newly activated
column 13 had GC between 2.30e−14 and 5.64e−11 m, peak phase
2.53e−8, maximum slip 1.62e−13 m. The last failed endpoint correction
after 60 iterations reported 1.414 J/m at row 7218, in the opposite
column 34. The search crosses into a regime where several phase
bounds compete at tiny capacity. The split succeeded.

Repeated stagnation triggered the cost review. `cycles19.py` checks
an earlier *rejection* against the original exhausted proposals on
both grids. After five iterations only full-domain corrections are
used. Require three consecutive copies of a sequence of period 1–6
with identical free masks, iterate changes below 1e−13 in d and
the packed displacement and scaled pressure, and maximum normalized
free residuals agreeing within 1e−8 relative while still over one
million times tolerance. Grid 3 has period four and reaches this
test after 17 endpoint iterations (114 total corrections including
midpoint). Grid 4 has period six after 23 iterations (218 corrections).
Fresh replays gave exactly identical fields on both accepted halves
for both grids. See `cycle-3_p_0` and `cycle-4_p_0`. This check
only rejects to the original duration split. No acceptance gate,
station law, tolerance, initial state or proposal time changed.
The initial grid-3 pair and grid-4 positive used exhaustion. Subsequent
inversion runs enable the bounded search. The ordinary full-domain
path retains the original limit.
