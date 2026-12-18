# Stage 19A–B · Passage through a prescribed bend

**The stationary operator passes. The finite slipping region grows through
the prescribed bend and extends preferentially late in the hold. The
damage signal points away from the guide. Physical deflection and a turn
of the front remain unresolved.** There is no independently selected
direction in these equations. All conclusions concern this displacement
controlled 0.75 × 0.50 m specimen at its assigned rate, $N=6$ MPa
and explicit one-second age. All times include the 8 µs ramp.

## 1. Mechanics and baseline

The material sections have unique owners even outside the damaged region.
The $1/J$ slip measure pairs with the $1/J^2$ return and the
$1/J^3$ capacity. The wrong unweighted return fails the curved power
test by .827%. The correct pairing agrees to 4.1e−15 relative.
No extra transverse traction constraint or assumed localization shape
entered the solve. This verifies the discrete candidate. The test
cannot select the physical friction velocity.

Grid 3 in the full rectangle reproduces the earlier reflected disk,
including initial support, all station clocks, finite thresholds,
individual fields and integrated stored energies. At 44 µs its .020
position is 2.713621 ℓ and first positive slip is 86.8343 µm.
All quoted old upper times through 2.50 ℓ were recovered. No entry
in the empty slab or at seeded rest. The 30/6 seed changes slightly
with no new sections. The 82/70 control produces additional clocks
with almost no change of the finite contour. Details and initial
discrepancies are in VERIFICATION.md.

## 2. Finite passage

Entries are upper **accepted endpoint** times in µs. Every listed
crossing requires a connected .020 trace from the center, 10 nm
signed slip and 1 µm travel at the first outward station. The two
ends and both independent signs agree on these times. Full brackets
and misses for individual conditions are in `passages.csv`.

| Grid | 1.75 ℓ | 2.25 ℓ | 2.40 ℓ | 2.50 ℓ | Flat at 2.50 ℓ |
|---|---:|---:|---:|---:|---:|
| 3 | 21.125 | 35.875 | 39.125 | 41.250 | 40.375 |
| 4 | 20.875 | 35.375 | 38.625 | 40.750 | 39.875 |
| 3h | 21.125 | 35.875 | 39.0625 | 41.1875 | 40.3125 |
| 4s | 20.875 | 35.375 | 38.625 | 40.625 | 39.750 |

Both the 40 µs target at 2.25 ℓ and 44 µs target at 2.50 ℓ pass.
The next check at 2.75 ℓ misses. No extrapolation beyond 44 µs.
Every bent 2.50 ℓ upper time is .875 µs later than its corresponding
flat upper time. The matched brackets are disjoint. This delay
concerns the specified endpoint observer.
At 2.50 ℓ on grid 3 the next station is at 2.530572 ℓ. Its clock
starts at 20.975558 µs and its first accepted slip is only
$7.15\times10^{-33}$ µm. 10 nm arrives in (25.500, 25.625] µs,
.002 in (31.625, 31.750], travel in (38.250, 38.375] and .020 in
(41.125, 41.250]. At the joint crossing slip is 1.927 µm there
and 2.206 µm at the interpolated exact marker. The exact-marker
test gives the same bracket. On grid 4 the outward station moves to
2.504964 ℓ and the bracket to (40.625, 40.750]. A station changing
with the rule is a distinct observer. Formation time alone would
overstate the advance.

At 44 µs the positive grid-3 trace reaches projected 2.65327 ℓ,
arclength 2.65458 ℓ and a separately sampled Cartesian component
extent 2.65596 ℓ. Grid 4 gives 2.68026, 2.68166 and 2.68181.
The outward travel at 2.50 ℓ is 3.339 and 3.971 µm, respectively,
with positive net slip. The corresponding fixed-x .020 widths are
75.44 and 81.37 mm. Shifted grid 4s gives projected 2.68255 ℓ,
arc 2.68396 ℓ and Cartesian extent 2.68190 ℓ, with 3.872 µm travel at
2.51500 ℓ and 81.86 mm width at 2.50 ℓ. The preparations end at
1.33333 ℓ on 3, 1.25 ℓ on 4 and 1.38462 ℓ on 4s.
These markers were initially intact. No
intervening gap or retreat was found after joint passage. Cell
support remained connected and both samplings found a single
threshold component. Exterior layers were untouched. Positive exterior
reactions do not exclude earlier wall influence.

## 3. Preferential extension and registration

The criterion uses the increment in connected longitudinal length
minus the increment across the center, 28 to 40 µs. Require every
side to exceed twice the larger of .05 ℓ and the observed spread.
The Cartesian check additionally includes its subdivision sensitivity.
The leading grid-3 .002 trace grows .45984 ℓ along and less than
.00001 ℓ across. At .020 it grows .49179 ℓ along and .04068 ℓ
across. Grid 4 differences are .49744 and .45834 ℓ.
The 16 bent tip records across signs, grids and ends all exceed the
.100 ℓ criterion. The smallest projected differences are .45984 and
.45111 ℓ, with full spreads .03760 and .00723 ℓ. Cartesian differences
are at least .46639 and .45934 ℓ. Subdivision changes and the arc
alternative leave the decision unchanged.
This preference is late. For example, from 8 to 16 µs grid-3
.020 grows .382 along and .412 across. See `direction.csv`
for both sides, projected distance, arc and Cartesian components.

At equal time the bend has smaller finite extent and less travel in
the window than its matched flat case. At 40 µs the grid-3
phase gain integral is 109.73 mm² and mean travel 4.652 µm,
8.63 mm² and .443 µm below flat. At 44 µs these deficits are
14.34 mm² and .774 µm. Grid 4 deficits are 9.21 mm² and .476 µm
at 40 µs. The following compares the same signed slip at the first
positive station. Δ is bent minus flat. Areas are integrated phase,
not the area of a threshold set.

| Grid | Core µm | Time µs | Δ time µs | .020 / ℓ | Δ .020 / ℓ | Δ gain mm² | Δ mean travel µm |
|---|---:|---:|---:|---:|---:|---:|---:|
| 3 | 60 | 34.956 | .03184 | 2.21198 | −.02377 | −4.17 | −.204 |
| 3 | 65 | 37.093 | .03895 | 2.30730 | −.03004 | −5.65 | −.283 |
| 3 | 70 | 38.960 | .04532 | 2.39562 | −.03408 | −6.98 | −.356 |
| 4 | 60 | 34.424 | .02974 | 2.21161 | −.02194 | −3.85 | −.191 |
| 4 | 65 | 36.569 | .03671 | 2.30458 | −.02917 | −5.51 | −.277 |
| 4 | 70 | 38.441 | .04307 | 2.39222 | −.03450 | −6.94 | −.357 |

No core-slip registration was missed. These are observations on the
accepted paths. They do not prescribe the tips or loading.

## 4. Signed response and the limits of the inference

The right window has negative added-phase height for positive α
and positive height for negative α. On the left the signs reverse.
Grid-3 40 µs gives −4.155286 and +4.155286 mm. The paired common
shift is less than $10^{-12}$ mm and the matched flat value is
zero to that precision. Both denominators are 109.726 mm², far
from zero. On grid 4 they are 117.091 mm². These signs oppose
the positive guide's upward displacement on the right.

| Right half-difference, mm | 40 µs | 44 µs | At 70 µm |
|---|---:|---:|---:|
| 3 | −4.15529 | −4.32416 | −4.17394 |
| 4 | −4.23753 | −4.31658 | −4.20763 |
| 3h | −4.15525 | −4.32416 | −4.17394 |
| 4s | −4.26987 | −4.27610 | −4.20063 |

The contour and local shear give different information. At 40 µs and
x = 2.25 ℓ on grid 3 the guide is +1.087 mm, .020 midpoint −3.884 mm,
sampled ridge −3.472 mm. Grid 4 gives −4.005 and −3.581 mm for
the latter two. At x = 2.50 ℓ no .020 interval exists yet at 40 µs.
At 44 µs the grid-3 interval is [−41.30, +34.15] mm, midpoint
−3.574 mm. The guide at +2.116 mm is 5.15 mm from the sampled ridge,
6.83% of full local width. The phase on the guide is 99.13% of its
local peak. On grid 4 the separation is 6.60% of width. At the
next grid-3 material station the absolute shear inventory centroid
is **+1.959 mm**. Thus even the direction of the height change
depends on which physical quantity is measured.

The Cartesian ridge at 2.50 ℓ on grid 3 maps uniquely to ξ = 2.49398 ℓ,
z = −5.141 mm. The normal through the outward station has a spring
energy of 122.55 J/m² and the integrated signed return is 26.44 J/m².
The direct local density and its condensed form agree to 1e−9 J/m²
or better at the checked sections. Dropping the slip metric would
give 3.339221 instead of 3.338528 µm there. The actual metric,
inventory, work and fixed-label storage checks all pass. A displaced
maximum inside this broad support gives no basis for reassigning
established clocks or changing the cut.

For example at 40 µs on grid 3 near ξ = 2.530572 ℓ the positive
bend gives $T=81.8723$ MPa, $\tau=75.0840$ MPa, normal deviatoric
stress −12.3312 MPa, centered pressure +.19475 MPa and tensile-positive
normal stress −12.5260 MPa. The negative bend reverses the normal
stress and pressure while retaining signed slip and shear. These
values use the nearest quadrature offset −.814 mm for positive α.
The separate prescribed effective N stays at +6 MPa. There is no
closed-contact inference.

### Uncertainty test

For each registration and tip compute $D_y=(Y_+-Y_-)/2$ at fixed β.
Reverse left signs to compare the same orientation. Require coherence
and compare the smallest absolute value with twice the sum of the
observed range, largest absolute flat shift, integration or sampling
change and manufactured bias. See `pairs.csv` for individual flat
differences and `steering.csv` for each term. Across all four
β = 0 grids at 40 µs the range is .114623 mm, flat β = 0 contributes
less than $4\times10^{-13}$ mm, the order change less than
$3\times10^{-15}$ mm and the even observer .000569 mm or less.
This gives a partial double-error estimate .23039 mm. The analogous
partial thresholds are .09726 mm at 44 µs and .06853 mm at 70 µm.
At x = 2.25 ℓ
the corresponding .020 midpoint range is .12050 mm, sampling
.000321 mm, manufactured error .001176 mm and partial threshold
.24399 mm. The sampled ridge can move by one subdivision. No
subdivision-based ridge test is promoted to a turning criterion.

**The transverse-grid controls are indispensable.** An even
interpolated scalar on a flat β = +1 grid gives a false height of
−.000568 mm, with opposite bias on β = −1. This tests observation
only. It does not measure steering of the *evolving solution*. A
mirror pair can share an orientation-dependent discretization error.
The missing dynamic β = ±1 range and false flat shift cannot be set
to zero. The completeness flag remains false. Neither the observed
opposite centroid shift nor the opposite contour shift qualifies as
resolved deflection.

## 5. Numerical uncertainty

The 3h versus 3 bracket at 2.50 ℓ narrows to (41.125, 41.1875] µs
inside (41.125, 41.250]. At fixed 44 µs the .020 tip changes by
.00002035 ℓ, first-station slip by .000976 µm and mean travel by
.00032 µm. At 40 µs centroid change is .0000341 mm. Signed
cumulative work defect on the positive branch falls from .002220 to
.000538 J/m. The much smaller algebraic identity gap passes on both
grids. One half-step pair is a sensitivity estimate, without a
temporal order claim. Localized event brackets do not measure the
accumulated integration error. In particular the two nominal paths
split one otherwise ordinary proposal near tiny capacity, while
3h required no retry. Details, exact failing rows and cold replay
are in VERIFICATION.md. The larger changes between grids 3 and 4
also include disk sampling and material station positions. The
shift from 4 to 4s changes the projected late tip by .00230 ℓ and
the 40 µs centroid by .03235 mm.

Across all eight bent histories, the largest phase residual ratio
was .95909, projection 3.06e−13, mixed residual 1.86e−18,
inventory error 3.70e−19 m, age error 5.43e−20 s and law error
3.96e−7 Pa. The largest half-travel fraction was .27908 and the
weakening bound .16178. The smallest positive capacity was
9.17e−51 m/Pa and minimum normalized exterior reaction .01574.
The maximum absolute-motion excess over signed net motion on a
stage was 3.92 nm. Maximum work-identity gap was 1.302e−11 J/m,
wall-work discrepancy 3.26e−12 J/m. Every accepted stage passed.
All four independent signed pairs passed reflection. Across all
recorded stages the largest birth discrepancy was 1.52e−14 s,
phase difference 1.41e−10, slip difference 4.02e−14 m, age
difference 1.51e−9 s, resistance difference .04224 Pa and
gauge-corrected pressure difference .00351 Pa. These maxima include
slightly different localized times. At the common reporting times
the largest opposite-normal-stress discrepancy in the deviatoric
field was below 9e−7 Pa.

## Cost and scope

One CPU was available. Each job used a single thread and no MPI.
The full flat calculation's first entry at step 88 took 31.59 s wall,
12 probes, 334 corrections, 236752 KiB peak RSS and 14.71 MB of
checkpoints. At that point three times the observed rate for 500 steps
gave about 539 s per grid 3. At 16 µs, 173 steps had cost 162.61 CPU s
and 276.58 shared wall seconds, with 112.07 CPU s in factorization.
Allowing for later fill raised the full-box planning figures to
1000 CPU s for grid 3 and 3000 for grid 4. A full matrix exceeded
the local target. The baseline actually used 752.46 CPU s.
The verified reduction lowered these costs. See `budgets.csv` and
`cost.csv` for measured build, assembly, symbolic analysis, factor,
backsolve, peak memory and storage. SuperLU only exposes combined
factor time here. `factors.csv` provides separate measurements on
representative identical matrices.

| Run | Steps | Probes | Retries | Corrections | CPU s | Wall s | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full flat 3 | 401 | 102 | 0 | 4079 | 752 | 1058 | 260 |
| 3 + | 401 | 43 | 1 | 4094 | 436 | 510 | 390 |
| 3 − | 401 | 40 | 1 | 4091 | 356 | 391 | 391 |
| 4 + | 404 | 95 | 1 | 5198 | 902 | 1041 | 541 |
| 4 − | 404 | 95 | 1 | 4828 | 752 | 766 | 534 |
| 3h + | 787 | 42 | 0 | 6433 | 510 | 535 | 386 |
| 3h − | 787 | 37 | 0 | 6408 | 524 | 548 | 390 |
| 4s + | 403 | 110 | 0 | 4639 | 854 | 1740 | 571 |
| 4s − | 403 | 110 | 0 | 4628 | 848 | 1730 | 581 |

Times include unsuccessful Newton corrections and bracket probes.
They exclude separate diagnostics, postprocessing and the interrupted
tail on grid 4. Concurrent elapsed times overlap. The grid-3 positive
used full corrections through 24 µs. Grid-4 positive used the original
iteration limit. Their timings alone cannot measure a sign effect.
No accepted step count approached the 750/1500 stop. Costs of the
repeated failed searches motivated a separately verified rejection test.

Including the two seeded controls the full-domain trajectories took
4795 accepted steps and 6045 CPU seconds with 1.91 GB of native
records. Four failed attempts were retried. The final 4s pair shared
one CPU. The last solve finished at 02:14 local time after the 00:13
start, about two hours including verification work between runs.

The server array and its dry run are in RUN.md. For a comparable CPU
allow one single-thread worker per task, 2 GiB RAM, 1 GiB scratch per
run, about 30 minutes for nominal grid 3 or 3h, 60 minutes for the
larger or high-order runs with UMFPACK. These are planning margins,
not guaranteed runtimes. Allow more for an unprofiled solver or CPU.
No allocation was used. The additional split-flat history, 10 × 6
evolving histories, shifted transverse parameterizations and their
finer repeats were withheld for cost. Static integration tests,
constrained endpoint re-solves and all nine manufactured charts
are complete. A full evolving quadrature comparison remains open.

## Review figures and recommendation

~~~text
refactoring/phase-field-fault/results/prescribed-curved-growth/data/contours.png
refactoring/phase-field-fault/results/prescribed-curved-growth/data/histories.png
refactoring/phase-field-fault/results/prescribed-curved-growth/data/steering.png
~~~

1. **Contours.** Grid 3 at 44 µs. Equal physical scale in panel A.
   B enlarges the right tip. C compares actual d at fixed x.
   Dashed guides are inputs. The faint vertical line locates the cut.
2. **Histories.** Right tip and first station past 2.50 ℓ on grid 3.
   The two signs overlap. Bracket ticks are native accepted endpoints,
   including the first recorded formation interval.
3. **Steering.** Right window at 40 µs. A shows signed added-phase
   heights. B separates guide heights and .020 midpoint observations.
   Empty positions indicate missing contours. C uses a manufactured
   even scalar in µm, distinct from the dynamic response in mm.

**Recommendation.** Keep fixed material sections for the next
numerical control. Finish the two shifted flat runs and both signed
bends at each β, then repeat the most sensitive comparison on grid 4.
Include the split-flat and refined quadrature comparison before
interpreting the opposite sign. The current signal is large compared
with sampling error but has no qualified dynamic grid-bias bound.
Do not move the guide onto the ridge. An independently biased and
reversed load is a later direction-selection test. Leave online
extension, new directions, evolving-cut history, production choices
and granite for separate review.
