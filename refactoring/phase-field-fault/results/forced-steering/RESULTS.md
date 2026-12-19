# Scientific review · Stage 19C

## Flank advance

Each row below starts from the very same accepted state for the three
loads on that discretization. F is half the difference between outward
connected .020 extents at physical y=+18.75 and −18.75 mm. B is the
change of F since 28 µs. A positive value always favors the upper
flank. The rows refer to the two physical ends, before applying any
reflection. All lengths in the next two tables are mm.

**Grid 3 at 40 µs.** Each ordered pair is upper and lower advance since
28 µs. The signs in the column headings give P in MPa.

| Guide, end | −2 advances | 0 advances | +2 advances | B− | B0 | B+ | F− | F0 | F+ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| Flat left | 19.665, 35.803 | 32.330, 32.330 | 35.803, 19.665 | −8.069 | 0 | 8.069 | −8.069 | 0 | 8.069 |
| Flat right | 19.665, 35.803 | 32.330, 32.330 | 35.803, 19.665 | −8.069 | 0 | 8.069 | −8.069 | 0 | 8.069 |
| Positive left | 18.749, 32.893 | 30.883, 30.352 | 34.693, 18.414 | −7.072 | .266 | 8.139 | −6.449 | .889 | 8.762 |
| Positive right | 18.414, 34.693 | 30.352, 30.883 | 32.893, 18.749 | −8.139 | −.266 | 7.072 | −8.762 | −.889 | 6.449 |
| Negative left | 18.414, 34.693 | 30.352, 30.883 | 32.893, 18.749 | −8.139 | −.266 | 7.072 | −8.762 | −.889 | 6.449 |
| Negative right | 18.749, 32.893 | 30.883, 30.352 | 34.693, 18.414 | −7.072 | .266 | 8.139 | −6.449 | .889 | 8.762 |

Both flanks move outward. Most of the separation comes from the
slower flank. On the rising right branch +2 adds 2.542 mm of upper
advance and removes 12.134 mm of lower advance relative to neutral.
B(0) was negative and F was already −.623107 mm at 28 µs. B(+2)
and F(+2) are both positive. This reverses the incremental preference
and overcomes the accumulated lower lead. At the opposite end
the assisting sign is −2. The reflected negative guide reproduces
both comparisons with the appropriate interchange. It has a direct
signed pair on grid 3 only. The extra warped negative case tests
reflection of one branch. Symmetric tips do not increase the evidence.

**Positive guide, right, 40 µs.** Form all differences before changing
grid or warp. Odd is (B+ − B−)/2 and common is (B+ + B−)/2 − B0.
The last columns subtract B0 from each signed branch.

| Control | B− | B0 | B+ | Odd | Common | Δ+ | Δ− |
|---|---:|---:|---:|---:|---:|---:|---:|
| Grid 3 | −8.13917 | −.26555 | 7.07206 | 7.60561 | −.26800 | 7.33761 | −7.87362 |
| Grid 4 | −8.25033 | −.23702 | 7.25657 | 7.75345 | −.25986 | 7.49359 | −8.01331 |
| Grid 3 half step | −8.13929 | −.26553 | 7.07216 | 7.60572 | −.26803 | 7.33770 | −7.87375 |
| 10 × 6 | −8.13917 | −.26555 | 7.07206 | 7.60561 | −.26800 | 7.33761 | −7.87362 |
| β=+1 | −8.14508 | −.25774 | 7.07441 | 7.60975 | −.27760 | 7.33215 | −7.88734 |
| β=−1 | −8.15239 | −.28030 | 7.07315 | 7.61277 | −.25932 | 7.35345 | −7.87209 |

The flat odd responses are 8.06857, 8.24579 and 8.06876 mm on grid 3,
grid 4 and half step. The flat common change is below 1e−12 mm
there. Subtracting these matched flat contrasts gives a bend interaction
of −.49234 to −.46295 mm (threshold .09252). The rising guide reduces
the response modestly. The neutral bend alone changes B by −.26555
to −.23702 mm on these three controls. The interaction for the positive
load relative to neutral is −.75220 to −.73095 mm. For negative load
it is +.19495 to +.23248 mm. The *absolute* difference between bent
and flat B(−2) is too small to resolve. There are no forced flat q or
warped repeats. This limits the interaction comparison.

## What clears the uncertainty test

The test is strict. For each signed quantity in mm require agreement
of signs and minimum magnitude above twice the sum of the observed
full range, maximum false signal on any neutral flat, and maximum
propagated observation error. Exclude uncertified or unsupported
comparisons. Require matched controls and verified mirrors. This is
an empirical check within the tested family. It supplies no continuum
error bound. All entries below use the right end. The opposite end
has the same odd responses and the reflected absolute decisions.

| Observable at 40 µs | Controls | Observed range (mm) | Threshold (mm) | Decision |
|---|---|---:|---:|---|
| Flat B odd | Main three | 8.069 to 8.246 | .388 | Positive |
| Rising B odd | All six | 7.606 to 7.753 | .329 | Positive |
| Rising B common | All six | −.278 to −.259 | .070 | Negative |
| Rising B(0) | All six | −.280 to −.237 | .120 | Negative |
| Rising B(+2) | All six | 7.072 to 7.257 | .403 | Positive |
| Rising B(−2) | All six | −8.250 to −8.139 | .256 | Negative |
| Rising B change from 0 to +2 | All six | 7.332 to 7.494 | .357 | Positive |
| Rising B change from 0 to −2 | All six | −8.013 to −7.872 | .316 | Negative |
| Rising F(0) | All six | −.907 to −.878 | .091 | Negative |
| Rising F(+2) | All six | 6.446 to 6.604 | .347 | Positive |
| Rising F(−2) | All six | −8.903 to −8.762 | .315 | Negative |
| Flat secant odd | Main three | 1.273 to 1.340 | .146 | Positive |
| Rising secant odd | All six | 1.322 to 1.395 | .157 | Positive |
| Rising secant at 0 | All six | −.099 to −.025 | .158 | Open |
| Rising secant at +2 | All six | 1.222 to 1.302 | .170 | Positive |
| Rising secant at −2 | All six | −1.488 to −1.411 | .164 | Negative |

The neutral flat contributions are .016873 mm for B, .016150 for F
and .005222 for the secant. The first two include warped cases.
For example the rising odd B budget uses .14783 mm full variation
and 2.02e−8 mm observation error in addition to the false signal.
The corresponding secant uses .07307 and .000272 mm. The calculation
uses unrounded entries.

All nine combinations of .20, .30, .40 ℓ heights and .010, .020,
.040 levels give positive odd B on both the flat and rising right.
The rising responses span 4.875–11.067 mm. The positive load leaves
F positive in all nine. The neutral right B sign passes at .020 and
.040 but remains open at .010 at all heights. The .002 neutral
increment even changes sign across controls. Keep that edge descriptive.
A missing neutral sign limits claims of a *reversal* at that observer.

## Movement and tilt of the band

Use C(2.25) − C(2.00) at 40 µs, divided by 15.625 mm before
taking the arctangent. The independent variable increases outward
on either end. Right-end Cartesian centers on the rising guide are
−35.321 and −36.741 mm at −2, −3.832 and −3.884 mm at zero,
25.482 and 26.705 mm at +2. At the outer cut the respective widths
are 102.991, 86.327 and 86.705 mm. Translation is large. The
change of secant rules out rigid translation alone.

| Grid 3 right | Secant −2, 0, +2 (mm) | Angle −2, 0, +2 (°) | +2 minus −2 (°) | +2 minus 0, −2 minus 0 (°) |
|---|---|---|---:|---|
| Flat | −1.273, 0, 1.273 | −4.658, 0, 4.658 | 9.316 | 4.658, −4.658 |
| Rising | −1.420, −.052, 1.223 | −5.194, −.190, 4.476 | 9.670 | 4.666, −5.004 |
| Falling | −1.223, .052, 1.420 | −4.476, .190, 5.194 | 9.670 | 5.004, −4.666 |

The rising secant changes by +1.261 to +1.362 mm from neutral for
+2, and −1.427 to −1.330 mm for −2 (thresholds .214 and .205).
The two forced slopes have opposite signs. The sign of the small
unforced tilt remains unresolved, so claiming an absolute tilt
reversal *from neutral* would overstate the evidence.

At +2 the rising-guide rightmost point is near (152.892, 27.997) mm
and the leftmost near (−157.473, 37.436) mm. Horizontal isolation
errors are under .00071 mm. Accepting all competitors within .005 mm
of the extreme gives y ranges 27.065–28.936 and 36.473–38.400 mm.
At −2 the extremes reflect through the origin. The neutral right
has y between −4.425 and −2.441 mm. The flat +2 extremes have
|x|≈157.812 mm and y between 32.157 and 33.954 mm. These ranges
are geometric ambiguities on one mesh. The apex has no decision role.

## Why the sign changes

The intact mode adds .698975 MPa upper minus lower at ξ=2.254255 ℓ
on the rising right, almost canceling the old .675084 MPa return
contrast. This is a directly imposed preference before phase adjusts.
The frozen +2 prediction at the first station in the table below
still favors the lower half. Live evolution changes that outcome.

At 40 µs write $E=GZ-f/J^2$, $W=H'/[2G(1+H)^2]$. Compare means of
$WE^2/K_f$ over the lower and upper half from zero to .5 ℓ, using
equal normal distances. Positive differences favor the lower side.
Right end, positive guide, grid 3.

| ξ/ℓ | Frozen +2 | Live −2 | Neutral | Live +2 | Live +2 mean Δd lower, upper in 10⁻⁴ |
|---:|---:|---:|---:|---:|---|
| 2.006618 | .009584 | .177571 | .028462 | −.116793 | 1.914, 3.445 |
| 2.254255 | −.000448 | .124343 | .016266 | −.088537 | 1.431, 2.658 |
| 2.412411 | −.006701 | .094419 | .008991 | −.074452 | 1.078, 2.132 |
| 2.530572 | −.010573 | .075089 | .004540 | −.065268 | .817, 1.738 |

For an exact difference, multiply the W difference by the average
of E² and add the average W times the E sum times the E difference.
At 2.254255 ℓ and +2 the lower minus upper terms are −.059642 from
W, −.043033 from shear strain, −.002412 from projected diagonal
strain and +.016550 from return. At z=−.25 and +.25 ℓ the respective
projected shear contributions are 81.114 and 83.028 MPa, diagonals
+.140 and +.246 MPa, returns 7.982 and 8.692 MPa. Both sets of nine
AT1 coefficients move. The largest absolute reaction divided by row
mass is below 2e−16 there. The point increments are .0001423 and
.0002691. Reversing to −2 gives .0002883 and .0001419.

A second split compares each physical point to its neutral state
before differencing the halves. Of the −.104803 change, −.016767 is
the analytic perturbation, −.027420 the induced displacement correction,
+.001177 the change in negative return and −.061793 the W change.
The latter includes phase feedback. This product identity does
not establish causality. Matched physical endpoint times are used.
Where actual midpoint times differ, the stage-specific neutral
subtraction is missing and the underlying values are retained.

## Motion and material identity

On the rising right at +2 and 40 µs, the fixed Cartesian window gives
y=26.021 mm for phase relative to preparation and 30.965 mm for
phase relative to 28 µs. For the latter the guide, window, curvature
and odd contributions are 1.061, −2.338, −2.999 and 35.242 mm.
With complete normals and equal weight the corresponding two heights
are 29.729 and 34.221 mm. With physical area weights they are 27.859
and 32.463 mm. The exact moving foot at ξ/ℓ=2.12673 has an offset
+33.838 mm along the normal and Cartesian height +34.499 mm for the
new phase. Its registration depends on the guide.

**Matched material stations, full normals.** At the same end and time
the equal-weight new damage and cumulative absolute shear-motion
centroids are 34.220 and 33.938 mm. Phase since preparation and |A|
give 29.729 and 29.626 mm. The two latest half changes have centroids
38.249 and 38.509 mm. The rising right load-odd responses across
all six controls are 35.885–35.979 mm for new phase, 35.950–36.030
for cumulative motion and 41.136–42.085 for the last increment.
The empirical thresholds are .264, .233 and 3.510 mm. Slip weighting
preserves these signs. Across **all** ±2 cases at 40 µs the equal-weight
difference between cumulative and new-phase centers is at most .416 mm.
For the last increment versus new phase it reaches 7.489 mm.
Integrating absolute A instead of signed A changes the inventory by
less than 1e−19 m at these samples. Cancellation between the last two
half changes removes less than 1.4e−7 of the normal-band absolute motion
with either equal or slip weights.

On the 2.254255 ℓ material station the .020 interval on the normal is
90.789 mm wide and centered at z=29.779 mm. New phase and cumulative
motion have z=32.521 and 32.349 mm, latest motion 37.007 mm. The
fractions of cumulative and latest motion inside are .814 and .769.
Across ±2 runs both tips at the 2.25 ℓ probes have cumulative centers
within .48% of one local width of new phase. Latest motion can differ
by 8.2% there and 17.2% at 2.40 ℓ. Only six of 42 observations at
the first outward stations for 2.50 ℓ have a .020 width at 40 µs.
A center normalized by a vanishing width has no stable interpretation.

These stations were already clocked at 28 µs. The 2.254255 ℓ example
retains its 10.52446 µs birth. Separate full-domain integration with
weight ds dz/J isolates labels formed later. On the rising right at
+2 the 16 new labels beyond 2.67 ℓ have sampled d up to .00960 and
peak slip .9063 µm at 40 µs. Their new damage and motion have heights
36.01 and 36.14 mm. They contribute .00789 mm² of absolute motion
against 2.90536 mm² on the 72 original right labels. Across all 42
signed end observations at ±2 the peak sampled phase on new labels
is .00633–.01181. Motion on this weak tail is outside the .020 band.
The largest separation of its phase-gain and absolute-motion centroids
is .139 mm. Active shear follows the moving
damage in the main window. There is no pointwise locking to a contour
or unique path implied by this alignment.

## Progress and competing transverse growth

All strong branches pass the 2.25 ℓ joint test by 37.25 µs. Every
strong path continued past 40 passes 2.50 ℓ by 43 µs **before** its
exterior stop. The seven bounded controls are censored for the latter.
For each end require the connected .020 guide trace, slip ≥.01 µm
and travel ≥1 µm jointly, using both outward and interpolated stations.
On grid 3 the rising right neutral passes in (35.750,35.875] and
(41.125,41.250] µs. At +2 these become (36.875,37.000] and
(42.625,42.750], and at −2 (37.125,37.250] and (42.875,43.000].
The axial delay coexists with the upper-flank advance.

The grid 3 right reaches mean flank extent 2.30 ℓ at 37.672 µs
neutral and 39.184 µs at +2. Its B values at that registration
are −.258 and +6.679 mm. At 70 µm core slip, reached at 38.960
and 38.042 µs respectively, they are −.275 and +6.161 mm.
The six-control odd B remains positive with either registration
(6.949–7.135 mm, threshold .500, and 6.427–6.613, threshold .526).
The flat odd responses are 6.951–7.157 and 6.771–6.953 mm.
Registration only interpolates observations.

**The two-end 19B test for preferential longitudinal extension fails
at ±2.** Compare each outward end with its corresponding signed
transverse radius. The upper radius grows strongly for positive load.
On grid 3 from 28 to 40 µs the flat .020 right increments along and
across are .447 and .512 ℓ. On the positive guide these are .423 and
.512 ℓ on the right, .417 and zero on the left. The neutral guide
gives .492 and .041 ℓ on each end. Reversing P exchanges ends.
The affected .020 side has longitudinal excess −.090 to −.086 ℓ
across the six controls. Even the connected Cartesian estimate at
subdivision 16 gives −.020 to −.019 ℓ. On the flat this Cartesian
excess is positive but only .042–.047 ℓ. None clears twice the larger
of .05 ℓ, the measured spread and any subdivision error. At .002 the
guide trace excess spans −.012 to +.004 ℓ on the affected side.
The .020 rising right excess at +1 is only .089 ℓ on grid 3.
Axial passage, admissibility and load sensitivity therefore do not
establish sustained predominantly longitudinal propagation.

## The lower dose and 44 µs

All six ±1 MPa branches reach 44 µs and pass both joint tests. The
minimum retained exterior margin is .009947. The table gives the
right end. Lengths are in mm. Use 2.40 versus 2.00 ℓ for this
secant, a 25 mm baseline. Do not interpret the change of baseline
from 40 µs as a time derivative.

| Control | B−, B0, B+ | F−, F0, F+ | Odd B | Common B | ΔB+, ΔB− | Angles −1, 0, +1 (°) |
|---|---|---|---:|---:|---|---|
| Flat grid 3 | −7.077, 0, 7.077 | −7.077, 0, 7.077 | 7.077 | 0 | 7.077, −7.077 | −1.994, 0, 1.994 |
| Rising grid 3 | −7.111, −.160, 6.362 | −7.734, −.783, 5.739 | 6.737 | −.215 | 6.522, −6.951 | −1.639, .848, 3.152 |
| Rising grid 4 | −7.095, −.105, 6.395 | −7.748, −.758, 5.742 | 6.745 | −.245 | 6.500, −6.990 | −1.523, .825, 3.128 |

Grid 3 rise at 44 µs has upper and lower advances of 45.227 and
32.504 mm at +1 and 33.614 and 47.836 mm at −1, against 43.383
and 43.703 mm at zero. The secant changes by +2.304° and −2.487°
relative to neutral, a 4.791° swing. On grid 4 the corresponding
changes are +2.303° and −2.348°, swing 4.651°. At 40 µs the grid 3
odd B at ±1 is 5.436 mm on flat sections, 5.152 mm on the bend,
and 5.212 mm on the grid 4 bend. Doubling the load increases the
observed separation by less than a factor of two.

The late response is **preliminary**. At 44 µs the two rising grids
give odd B well above their .085 mm empirical threshold. Even within
that pair the neutral B fails the .177 mm threshold. The .020
longitudinal excess on grid 4 at +1 is .095 ℓ, also short of .100 ℓ.
The flat repeat, half step, high-order, warp and negative bend dose
checks are deferred under the local budget. The dry array identifies
each job. No lower-dose observation replaces a failed ±2 sample.
