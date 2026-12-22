# Numerical evidence for Stage 20C.10

See the one-page decision, methods, commands, decisions and independent
review in this directory. All times below are physical microseconds.
Distances are per side from the centre unless marked as penetration into
a bend. Each side uses its own DG coefficients and section histories.
The two sides round alike unless reported separately.

## Starting conditions and controls

The 2,461 files of 20C.9 and its 114-file and 98-file predecessors
passed their manifest checks. Reproduction covered 21,356 stages,
16 additional matched suffix stages, 16,254 time comparisons and
the original figure. The old relaxed seed still fails the half-margin
test with 18 disagreeing held signs. Both physical KKT tests there
pass. The separate startup, temporal, loading, original and coupled
failures remain in the preflight records. In 20C.9 the nominal
coarse/fine comparison failed the absolute speed target at 2,729 of
2,876 observations and the force target at 100. The present hold
inherits those histories.

Reconstructing the twelve nominal ramp blocks from 7.40 to 8.00
reproduced every field in the original 772 stage records, all
station histories, both sets of reaction signs and every surviving
full checkpoint. For both time grids the hold starts from the
complete committed FE pair with pending permission and cumulative
work read separately. A deliberately straddling pair failed. The
last ramp pair recomputed exactly on coarse, and the first three
pairs after discarding a longer trial reproduced on each grid.
The separate native continuation starts from the serialized ASPECT
state at 7.40. Its inherited state import is the corrected 20C.7
FE solution at 5.71875. There is no new transfer of an FE solution
to ASPECT here.

### Locations at the stop

The nominal 0.020 component ends at 76.50814 mm and its transverse
radius is 69.89753 mm. The 0.010 component ends at 86.00545 mm.
The discrete seed support ends at 83.33333 mm and the bend starts at
93.75000 mm. Positive capacity at 8.00 already covers 125.696 mm
per side. Confusing that extent with the phase or travel front would
substantially change the answer.

| Travel since 5.75 or birth | Last s (mm) | Next s (mm) | Passing length (mm) | Length in bend (mm) |
|---|---:|---:|---:|---:|
| 10 nm | 108.0372 | 110.8485 | 109.3231 | 15.5731 |
| 100 nm | 99.5682 | 101.5533 | 100.6453 | 6.8953 |
| 1 µm | 81.2153 | 82.9197 | 82.2789 | 0 |

Both time grids give these same samples. For example, the last 10 nm
sample is 14.2872 mm into the bend, while its occupied length in the
bend is 15.5731 mm. All fresh increments are zero at the corner.

## First microsecond of the hold

| Time | Longitudinal 0.020 (mm) | Radius 0.020 (mm) | Longitudinal 0.010 (mm) | Fresh 10 nm length in bend (mm) | Max fresh signed bend slip (µm) | Bend friction (J/m) |
|---|---:|---:|---:|---:|---:|---:|
| 8.05 | 76.94210 | 70.16035 | 86.58905 | 10.64077 | 0.02947 | 0.001534 |
| 8.50 | 80.11561 | 72.48077 | 90.39837 | 25.33941 | 0.25325 | 0.014544 |
| 9.00 | 82.65730 | 74.81862 | 93.23794 | 26.69955 | 0.47284 | 0.027565 |

These are the nested 36 × 24 observations. At 9.00 the interpolated
entrance travel is 0.798 µm and signed slip exceeds 10 nm. Neither
the lifetime travel nor the connected 0.020 test passes there yet.
On this grid retaining the incoming ramp velocity at the first
hold step would have added 3.163 J/m to the internal partial
work (weight α) and 3.818 J/m to the accepted work (weight β).
These are alternative time levels of the same step. On the
longer first native step the errors would have been 5.399 and
6.518 J/m. Leaving the ramp on throughout the first microsecond
would have added 11,796 J/m. All actual hold increments are zero.

### Early timing challenges

| Window | Nominal spacing (ns) | Successive peak traction gaps (Pa) | Absolute rate failures at last split | Shifted versus nested shifted peak (Pa) |
|---|---:|---:|---:|---:|
| 8.000000–8.004688 | 1.5625 | 1,212 / 1,039 / 804 | 24/24 | 975 |
| 8.028125–8.037500 | 1.5625 | 11,145 / 6,302 / 3,454 | 39/48 | 2,121 |
| 8.525000–8.650000 | 25 | 20,642 / 24,467 / 13,709 | 40/40 | 21,534 |

All three windows repeat the original pairs before splitting.
The first has no change of row motion. The displaced and regular
grids in these windows share only the final time. Within each
partition, its nested child samples both the internal stages and the
endpoints. At the stop the last regular split meets 822 Pa while
the displaced split fails. In the last window the third comparison
counts two excess row changes on each clock. The shifted comparison
counts four on each. A single end-to-end error would miss these.

From 8.00 to 9.00 the two full histories have 175 common stage
times. All fail the absolute rate target and 22 fail traction.
The largest traction gap is 20,641.55 Pa at 8.589644661 on
section 894, x = −126.41947 mm. Its nominal capacity is
5.66 × 10⁻²⁷ m/Pa and signed slip 3.85 × 10⁻¹⁹ m. Speeds of
1.079 and 1.387 × 10⁻¹¹ m/s are tiny in absolute units. In
the logarithmic regime their ratio gives a large traction change.
Direct substitution in signed resistance, first varying V and then
age, gives −20,641.55 Pa and −7.24 × 10⁻⁷ Pa respectively. The
common-parent replay isolates essentially the same disparity. Its
peak moves to an earlier time and then to a different station as
the clocks are split. These tests do not establish a convergence
order. They include all positive capacities.

The early paired histories give the same decisions at every
common bend station for all three travel thresholds and all three
origins. The later comparisons below test whether that early
agreement persists.

### Late ramp searches

| Unsplit block | FE low (µs) | Keys | FE / ASPECT probes | Native stage clocks different | Native equal prefix values | Equal cold restart values |
|---|---:|---:|---:|---:|---:|---:|
| 41 | 7.752534653338054 | 264 | 3 / 3 | 0 of 66 | 12,519,482 | 985,538 |
| 43 | 7.872703044634386 | 24 | 10 / 10 | 2 of 66 | 5,738,040 | 1,177,202 |

The rejected full proposal starts each count. Both independent
searches use the original unsplit target list. At 7.8734375 µs
the FE and native endpoint minima are −0.00094278391089964746
and −0.00094278391089862873. Their next trial times differ by one
binary64 increment, 1.694065895 × 10⁻²¹ s. This is the first
difference in proposals. The final low, and the internal stage
following that low, differ by this amount. The signs, tied rows,
section identities and all other accepted times agree. The two
solvers start the fixed-clock comparison at the end of pair 14
with their own fields. Prescribing ASPECT's times in FE over the
remaining 38 stages gives maximum differences of 5.274 × 10⁻¹⁵
m/s and 3.983 × 10⁻⁷ Pa, without a change of support, motion
or held signs. Independent localization and fixed-time agreement
are separate results. The search tables preserve all proposals,
including the high probes.

## Entering the bends during the hold

At 13.00 the nominal nested 0.020 component reaches 94.34377 mm.
It has advanced 17.836 mm from the stop. The radius across the
centre is 89.12779 mm, a gain of 19.230 mm. During this early
part of the hold, transverse widening actually exceeds longitudinal
gain. The guide-specific evidence for advance is the connected
trace entering each bend together with fresh motion there. The
five longitudinal positions for phase levels from 0.010 to 0.020
in steps of 0.0025 are 105.358, 102.203, 99.365, 96.762 and
94.344 mm.

At the entrance signed slip already meets the 20B requirement at
the stop. Interpolated lifetime travel first reaches 1 µm in
(9.47929, 9.50000] on the nested grid. The first outward station
passes in (9.55000, 9.57929]. The connected phase is last, giving
joint passage in (12.70000, 12.72929]. The minimum incident
trace at that first passing endpoint is 0.02001997. Lifetime
interpolated and outward travel there are 2.1625 and 2.1183 µm.
Coarse gives (12.70000, 12.75000] for joint passage. These are
brackets on the respective discrete histories.

| Test at 13.00, nested | Last s (mm) | Next s (mm) | Weighted length (mm) | Length in bend (mm) |
|---|---:|---:|---:|---:|
| 10 nm, either travel origin | 132.322 | 132.405 | 132.362 | 38.612 |
| 100 nm, either travel origin | 121.280 | 121.391 | 121.336 | 27.586 |
| 1 µm since 5.75 or birth | 104.568 | 104.593 | 104.581 | 10.831 |
| 1 µm since 8.00 or birth | 104.363 | 104.377 | 104.372 | 10.622 |
| 20B joint, sampled stations | 94.067 | 95.341 | 94.555 | 0.805 |

All these passing sets have a single component per side. The
weight of the last station can extend past the continuous front.
The nearest newly born right-side section passing 10 nm, key
1472 at s = 125.721 mm, has a birth clock of 8.067578. It first
passes between 12.479289 and 12.491421 including internal samples.
At 13.00 the later-born sections in each bend contribute 6.666 mm
above 10 nm of **positive signed slip**, with a maximum of
23.291 nm. The 42 passing stations dissipate 0.000562 J/m in
friction. All 156 later births together dissipate 0.000792 J/m
out of the total 0.129669 J/m for that bend. Both nominal
grids agree on the length.
Most frictional work in those first five microseconds still comes
from the earlier sections.

### First time-step failure

The original fine request from 11.2792893219 to 11.30 hits the
60-iteration Newton limit at g = 11.2914213562. The failure
folder retains the exact accepted prefix, parent, proposed clocks,
exception and iteration trace. Inspect the free rows **before**
the pivot. The exception prints a small phase residual after the
crossing rows were excluded. At iterations 59 and 60 row 3786 has
reactions −0.223283 and +0.011616, against a 6.9444 × 10⁻¹³
row tolerance. The increment over its lower bound alternates
between zero and about 2.139 × 10⁻¹⁸. The pre-pivot set alternates
between 810 and 806 rows, changing 3780, 3783, 3992 and 3995.
Momentum is already below 3 × 10⁻²⁴ in both iterations. This is a
failure of the nonlinear phase solve.

The same incoming pair passes both physical stages for requests
ending at γ, 1/2 and 1/4 of the attempted duration. The respective
maximum reconstructed KKT ratios are 0.37914, 0.56884 and 0.00142
or less. Replay from 11 with only the original internal time as
an additional endpoint reproduces the preceding 22 stage records
and entire parent before passing 11.30 and every subsequent nominal
request through 13. This demonstrates recovery on these requests.
The susceptibility to switching remains. No iteration limit,
classification or physical tolerance was changed.

## Mesh, sampling and birth

The matched preparation solves the relaxed obstacle independently
on each mesh. In this part only, the nominal preparation uses the
same request schedule as the finer one. The 36 × 24 preparation
gives 82.65745 mm at 9, within 0.00016 mm of the nested continuation
from the 20C.9 archive. The corresponding 48 × 32 result moves
the front a further 0.399 mm. With only two meshes this is an
observed difference, with no continuum error bound.

| Independent load from rest | Grant time (µs) | First outgoing dt (ns) | Positive / granted at g | At half dt | At quarter dt |
|---|---:|---:|---:|---:|---:|
| 36 × 24, order 6 | 5.737496581 | 12.5034 | 172/196 | 196/196 | 196/196 |
| 48 × 32, order 6 | 7.016444205 | 14.8058 | 204/228 | 204/228 | 228/228 |
| 48 × 32, order 8 | 7.016444205 | 14.8058 | 272/304 | 272/304 | 304/304 |
| 48 × 32, order 6, nested | 7.016444795 | 8.3331 | 204/228 | 228/228 | 228/228 |

These are **failed first observations**. The permission is the
union of reachable sections from tied virgin cells. The equations
can leave an allowed section unused. The additional 20C.9
observation requires every permission to be used. Each original
attempt fails this stronger test. Re-solving the denied proposal,
low and high restores the same permission. Independently checking
both stages confirms exactly zero compliance, inventory, slip
and age on the omitted keys and no birth clock. On the finer mesh
the tied rows are 6641 and 7182. At the extra target their
motion can be as small as 8 × 10⁻³⁵. The location of *any*
positive coefficient is an especially sensitive measurement.
The 0.020 trace and slip thresholds are distinct tests.

All four principal paths use one additional target a sixteenth
of the way from that low to the next request. For each, every
halving from a quarter through 1/512 consumes the whole set.
Each path retains the original requested times and passes the
stronger test without assigning history at zero compliance.

At 8 the 1 µm samples appear to change from inside to outside
the seed on mesh refinement. The first difference is already in
the **discrete support of the original obstacle**. It ends at
83.333 mm on the nominal mesh and 78.125 on the finer one.
The last 1 µm travel samples lie at 81.215 and 81.832 mm.
Using either fixed edge on both meshes yields the same verdict.
Neither sample is in a bend. See the first-hit records at the
two physical edges and the bend in the early crossing table.

At 9, the 48 × 32 six- and eight-point curved rules put the
0.020 front at 83.05648729 mm, within 8 × 10⁻¹⁴ m of each other.
Their fresh 10 nm sample brackets are [119.9466,119.9877] and
[119.9424,119.9672] mm with 26.2123 and 26.2017 mm of passing
weight into either bend. The interpolated entrance travels differ
by 0.280 nm. Raising the order changes the stations themselves.
Close agreement in phase cannot remove uncertainty in the outermost
passing sample.

### A second nonlinear limit

On the 48 × 32 six-point history, hold block 14 stops **after**
14 accepted pairs, at 10.650000. It had just located a new
grant at 10.502794. At g = 10.679289 the pre-pivot row count
alternates between 1,394 and 1,390. Rows 6768, 6771, 7052 and
7055 change classification. At iterations 59 and 60 the largest
free reactions are −0.0507981 at 6774 and +0.00984937 at 7049,
with a limit of 5.20833 × 10⁻¹³. The latter increment over the
obstacle is only 9.17 × 10⁻²⁵. The solved momentum residual is
below 3 × 10⁻²⁴. Neither kinematic smallness nor the post-pivot
norm in the exception is sufficient evidence of convergence.

| Request modification | Outcome with original predictor |
|---|---|
| End at γ, 1/2, 1/4 or 1/8 of 50 ns | 60-iteration limit |
| First 1/32 of 50 ns | Both stages pass, KKT ratios 0.000662 and 0.405435 |
| Then to original 10.70 | Newton limit |
| Continue at 1.5625 ns | Three accepted, fourth fails at g = 10.655603 |
| Bisect the preceding interval | Pass both incoming pairs, fail to reach 10.70 |
| 100 ns from 10.60 | Fail in first pair, g = 10.658579 |

These failures concern a very small but nonzero capacity. A
shorter interval can change the outcome without resolving the
difficulty. The original schedule and the cost of all the probes
remain in the archive.

The nested-from-rest clock also fails after 10.65, at the
internal stage 10.667157. On the original 50 ns request the
initial iterate halfway between the two alternating states
fails, as does the secant fraction 0.837596. The reaction of
row 6774 along the segment is very nonlinear. Its zero is only
0.042419339 of the way from iterate 59 to 60. Using the two
fields at this point as the initial guess permits the full pair
to converge in six factorizations after 19 scalar probes. The
failed proposal cost 85 factorizations. Each subsequent target
to 11 passes with the original predictor. An independent repeat
from 10 reproduces the exact parent and all preceding stage
records. This is a diagnostic on the independent FE route. It
demonstrates sensitivity of the nonlinear solve to the initial
guess. It does not prove uniqueness or qualify a production
retry strategy.

The independent nested history also needs a new guess at e
after g first passes. Preserve this additional failed attempt
as 14b. At g and e the scalar fractions are 0.958411 and
0.083276 respectively, from 19 and 15 probes. Each is
measured from its own iterate 59. The two fresh starting
iterates already meet the full Newton criteria on the last
replay. There are zero additional factorizations after the
85 and 90 on the failed attempts. The following checks use
the independent physical reassembly.

| Mesh48 recovered stage | KKT ratio (<1) | Momentum residual | Smallest C (m/Pa) | Minimum virgin reaction |
|---|---:|---:|---:|---:|
| Original g | 0.000811 | 1.37e−22 | 7.77e−46 | 0.004395 |
| Original e | 0.000775 | 1.37e−22 | 1.27e−45 | 0.004665 |
| Nested g | 0.000916 | 1.37e−22 | 4.72e−46 | 0.004258 |
| Nested e | 0.000770 | 1.37e−22 | 5.38e−46 | 0.004399 |

The capacity minimum is over the full live set. Virgin
reactions are divided by their positive row measures. The
small endpoint residuals apply only to the recovered solutions.

## Earlier material activation on the nominal mesh

There is a substantial timing disagreement **before** the hold.
At 6.75 the nominal bend already has sliding sections. On the
finer mesh the first bend grant still lies ahead. The 10 nm
crossing of the first bend sample therefore depends strongly on
the discretization. Here and in the next table travel starts at
5.75 or later birth, and internal stages are included.

| Independently prepared case | First bend 10 nm | First bend 100 nm | 10 nm at 95 mm | 10 nm at 100 mm |
|---|---:|---:|---:|---:|
| 36 × 24, six | (6.32165, 6.32813] | (7.35290, 7.35938] | (6.39303, 6.39472] | (6.98438, 6.99353] |
| 48 × 32, six | (7.25915, 7.26563] | (7.62500, 7.63034] | (7.27237, 7.27715] | (7.35290, 7.35938] |
| 48 × 32, eight | (7.25915, 7.26563] | (7.61853, 7.62500] | (7.27237, 7.27715] | (7.35290, 7.35938] |
| 48 × 32, six nested | (7.26294, 7.26563] | (7.62500, 7.63034] | (7.27478, 7.27622] | (7.35290, 7.35669] |

The two fixed positions are |x|, interpolated between two
stations in the bend. They remove the change in location of the
first sample. The different grant times still affect the answer.
The finer mesh delays the early 10 nm observation even though
it later leads the nominal mesh in connected 0.020 entry.
Neither a universal delay nor a qualification of bend-entry
timing follows from this comparison.

## Where the observations overlap

At the first passing endpoint of the 48 × 32 hold the minimum
of the four traces touching the entrance has risen from 0.01995533
to 0.02007713. Both the ordinary and all-incident observations
give (12.55, 12.60]. At 13 the contour reaches 94.71186 mm.
The difference from the nested nominal front is 0.36809 mm,
much larger than the 0.000085 mm nominal clock difference at
the same time. The apparent lead in the endpoint brackets is
0.10–0.20 µs compared with the nominal coarse clock. This is
an observed resolution effect. A two-grid comparison does not
supply an error bar on the continuum front.

The nested 48 × 32 replay first passes in (12.550, 12.579289].
Its 0.020 front at 13 is 94.71161 mm with a transverse
radius of 89.40114 mm. The front difference between clocks
is 0.00024 mm. At the 0.010 level the connected trace is already
at the entrance in (9.029289, 9.050]. With the same mechanical
thresholds the 0.010 diagnostic first passes jointly in
(9.450, 9.479289]. Earlier passage at a lower observation
threshold does not change the 20B result.

At 13 each finer bend has 39.52593 mm of fresh signed slip at
least 10 nm. Of these, 8.28459 mm are on 112 later births. They
contribute 0.00114947 J/m of the 0.00127692 J/m dissipated on
all 234 later births there. On **both meshes** the later births
are still ahead of the 0.020 front.

The nominal second marker has |x| = 125.000000 mm and
s = 125.003978 mm. Both clocks pass there by 29.375.
The closest later births are another 0.717 mm along the guide.
Their first joint passage on accepted endpoints occurs in
(29.625, 29.750] on coarse and (29.625, 29.6982233] on nested.
The nested minimum guide phase there rises from 0.01991394 to
0.02008369 and signed slip reaches 2.317949 µm. At 31 the
nested connected length is 128.74459 mm, a 52.23646 mm gain.
The central transverse radius is 109.74413 mm, a 39.84660 mm
gain. At this later time the longitudinal gain exceeds the
widening. Of 70.50327 mm in each bend above 10 nm of fresh
signed slip, 38.55741 mm belong to later births. Only
3.11970 mm of those later births simultaneously satisfy all
three joint tests. This overlap is the most direct observation
of continued damage and slip on new sections.

## Elastic supply and work

All entries are J/m, integrated over the complete specimen
per unit out-of-plane thickness, from the stop to the time
shown. Supply columns use the signs defined in METHODS.
Added wall work is exactly zero at g and e throughout.
Keep the numerical supply N separate even when very small.

| Path | Time | Bulk release | Spring gain | AT1 gain | Friction | Radiation | O | N |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Nominal nested | 9 | 30.825015 | 18.066823 | 7.130622 | 1.790307 | 3.837273 | −1.85e−16 | +1.003e−5 |
| Native | 13 | 101.984576 | 54.709418 | 32.892395 | 5.862236 | 8.520664 | −1.08e−14 | +1.366e−4 |
| Nominal coarse | 13 | 101.984576 | 54.709418 | 32.892395 | 5.862236 | 8.520664 | −5.95e−16 | +1.366e−4 |
| Nominal nested | 13 | 101.984014 | 54.709150 | 32.892160 | 5.862211 | 8.520532 | −9.52e−17 | +3.862e−5 |
| 48 × 32 | 13 | 103.428151 | 55.700124 | 33.001620 | 5.947071 | 8.779529 | −1.20e−15 | +1.926e−4 |
| 48 × 32 nested | 13 | 103.428605 | 55.700763 | 33.001070 | 5.947144 | 8.779681 | −9.81e−16 | +5.329e−5 |
| Native with independent search | 31 | 386.224258 | 170.998322 | 170.947737 | 21.982173 | 22.296278 | −5.54e−14 | +2.514e−4 |
| Nominal coarse | 31 | 386.224258 | 170.998322 | 170.947737 | 21.982173 | 22.296278 | −1.19e−14 | +2.514e−4 |
| Nominal nested | 31 | 386.220263 | 170.996906 | 170.945651 | 21.981991 | 22.295788 | −6.21e−15 | +7.261e−5 |
| Nominal coarse | 44 | 921.661954 | 334.819259 | 448.981481 | 52.782353 | 85.079548 | −2.05e−14 | +6.870e−4 |
| Nominal nested | 44 | 921.649237 | 334.815706 | 448.974952 | 52.781731 | 85.077041 | −1.85e−14 | +1.928e−4 |

The nested volume resultant conjugate to the imposed shear
strain decreases from 30.69470 to 30.37980 MJ/m. Setting it
to zero would be wrong. The nested numerical contribution is
0.21 parts per million of the release to 44. Its absolute sum
is also 0.000193 J/m. The largest partial or endpoint
reconstruction discrepancy is 1.28 × 10⁻¹³ J/m or less on
that path. Changing from the coarse to the nested clock reduces
the signed numerical supply by a factor of 3.56. The release
differs by 0.01272 J/m between clocks. There is no unexplained
supply comparable to the physical terms.

## Markers and the end of the observation

The following are accepted endpoint brackets for the nominal
36 × 24 histories. Both halves give the same times. The first
outward station and the linear interpolation give the same
joint brackets here. Requiring all incident point traces also
gives these brackets. Passing persists at all later endpoints.
The values at first passage use the interpolation in x on
the nested history.

| Marker (absolute x/ℓ) | s (mm) | First outward s (mm) | Coarse bracket (µs) | Nested bracket (µs) | Travel (µm) | Min phase |
|---:|---:|---:|---:|---:|---:|---:|
| 1.50 | 93.7500 | 94.0672 | (12.700, 12.750] | (12.700, 12.72929] | 2.1625 | 0.0200200 |
| 2.00 | 125.0040 | 125.0273 | (29.250, 29.375] | (29.32322, 29.375] | 2.3221 | 0.0200855 |
| 2.25 | 140.6451 | 140.6473 | (35.750, 35.875] | (35.750, 35.82322] | 2.2227 | 0.0200037 |
| 2.50 | 156.3041 | 156.3970 | (41.125, 41.250] | (41.125, 41.19822] | 2.1701 | 0.0202206 |

Level sensitivity is larger than the width of these brackets.
For 0.010, 0.0125, 0.015, 0.0175 and 0.020 the first accepted
nested entrance **phase** passes occur at 9.12929, 9.85000,
10.72929, 11.67929 and 12.72929. The corresponding final
distances are 176.952, 173.776, 170.932, 168.333 and
165.932 mm. At 0.010 the 1 µm travel requirement delays
joint entry to 9.50. At the last marker, testing 0.010
would give joint passage by 37.75. The reported 20B calculation
retains 0.020.

| Observation at 44, nested | Last s (mm) | Next s (mm) | Weighted length (mm) | Length in bend (mm) |
|---|---:|---:|---:|---:|
| 10 nm | 204.3226 | 204.5953 | 204.4706 | 110.7206 |
| 100 nm | 195.6325 | 195.6785 | 195.6535 | 101.9035 |
| 1 µm | 175.7345 | 175.8314 | 175.7716 | 82.0216 |
| Joint | 165.8346 | 166.0991 | 165.9669 | 72.2169 |

Each has one connected set of passing samples per side. The
three travel origins give the same final brackets and lengths.
They differ earlier. For the joint observation at 44 the
passing set in each bend consists of 246 already active and
**297 later-born stations**. Their respective weights are
31.946 and 40.271 mm. On the latter subset alone the fresh
frictional work is 1.39336 J/m per bend. The largest fresh
bend slip is 30.3848 µm. The peak bend rate initially falls
from 0.6194 m/s at the stop to 0.3425 at 13 and then reaches
2.3070 at 44. These instantaneous numbers describe sampled
solutions whose rate tolerances across time grids fail.

The longitudinal gain is 89.424 mm at 44, compared with
43.379 mm of transverse gain. The nested contour has moved
72.182 mm into each bend. The observation stops at the
specified ceiling. It cannot predict traversal to the far end,
permanent arrest or the response of an otherwise matched straight
specimen.

### Reading the figure

**Sliding and connected damage after the walls stop.** The
two columns give the left and right bends independently.
The top panels compare the connected distances along the
guide with the transverse radius through the centre. Red
circles mark the first accepted joint passage in the nested
nominal FE experiment, labelled by |x|/ℓ. The dashed finer
mesh curve ends at 13 µs. The lower panels show the same
36 × 24 nested history against physical time and distance
from the centre. The white travel curves are outermost
station samples. The white phase curve comes from the
absolute 0.020 contour, superposed on **increases** in phase.
The red dashed line marks the bend entrance. The grey dotted
line marks the edge of the discrete seed support.

The raster uses the nearest observed stage and station for
display only. The logarithmic colour floors are 0.001 µm
for slip and travel, 10⁻⁵ m/s for rate, 0.01 J/m² for local
frictional work and 10⁻⁵ for phase increase. Light grey in
a logarithmic panel includes values below this display range.
It cannot identify zero capacity or exclude a tiny reversal.
Every gate, comparison and integral uses the actual values.
The figure and its source tables are regenerated together by
the review command in RUN.

## One failed native match during the hold

The 7.40–8.00 ramp and prescribed-time hold through **27**
pass the joint native comparison. In the 27–29 block both
solvers reach 29. The comparison fails at step 13, endpoint
28.594595315582997. This is the low inserted into the
28.500–28.625 request. The problem is on one of the two
tied virgin rows, 3014 and 4761. The following ratios use
the smaller positive mass-normalized held margin as denominator.

| Test at the prescribed low | Result | Limit | Outcome |
|---|---:|---:|---|
| Solved rows, worst on 4761 | 1.935032 | <0.5 | Fail |
| Independently assembled, 4761 | 1.939614 | <0.5 | Fail |
| Substitute FE traction in native rows | 0.0002804 | <0.5 | Pass |
| Substitute native traction in FE rows | 0.0008242 | <0.5 | Pass |
| KKT ratios, native / FE at low endpoint | 0.02010 / 0.00847 | <1 | Pass |
| Disagreeing held signs, motion, section membership | 0 / 0 / 0 | 0 | Pass |

The minimum solved low margin is 3.3783 × 10⁻¹³ for ASPECT
and 1.8212 × 10⁻¹³ for FE. The worst **ratio** requires the
same row on both sides. Dividing the two independent minima
would give a different number. The high margins are negative,
about −1.893 × 10⁻⁸. The endpoint bracket is about
1.25 × 10⁻¹³ s wide. The maximum absolute rate and traction
gaps anywhere in these 34 shared stages are 4.85 × 10⁻¹² m/s
and 0.0001854 Pa. They do not invalidate the failed ratio.

On row 4761 itself ASPECT gives 5.34520 × 10⁻¹³ and FE
1.82117 × 10⁻¹³. The positive normalized row tolerance is
2.4 × 10⁻¹³. At zero phase in this cell the two terms of
the independent variation are each about 0.7837183. The
native minus FE difference in the surface contribution is
+3.475 × 10⁻¹³. In the driving contribution it is
−5.51 × 10⁻¹⁵. Their difference accounts for the assembled
reaction gap of +3.53 × 10⁻¹³. The solved and reassembled
values on this row differ by less than 4.4 × 10⁻¹⁶ in each
code. This locates the discrepancy in the small remainder
of the phase equation, mainly in the surface contribution.
The fixed-field traction substitutions alone cannot explain it.

The cold native restart at the low reproduces 2,470,034 values
and adds no work discrepancy. For an independent time proposal,
restart at 27 and give ASPECT only the 16 nominal endpoints.
The unsplit endpoint has a negative virgin reaction of
−0.004611. ASPECT recovers the **same 24 grants** on the
same two tied rows. The incoming state and first twelve pairs
give 10,570,248 equal serialized values. Three of the 34 stage
clocks differ after that. The independent low and high are
1.029992 × 10⁻¹⁸ s later. At its own low the native minimum
solved reaction is 1.81933 × 10⁻¹³. These are not equal-time
comparisons. The three calculations agree on which sections
are permitted. None of this converts the prescribed low into
a passing comparison.

### Decisive interval in private ASPECT

After the independent search the private simulator restarts
from its own committed 29 µs state and reaches 31. The hold
contains 330 accepted physical pairs. No FE state enters this
restart. The codes share all 32 observation times in the
29–31 block. Their newly granted stations retain the birth
difference from the preceding search.

The second marker passes in (29.250, 29.375] and the first
joint passage on later births occurs in (29.625, 29.750] at
accepted endpoints on each side. The first internal passing
sample is at 29.698223. At 31 the connected distance is
128.74506 mm per side. Exactly 22 later births in each bend
pass jointly with total weight 3.119702 mm. Their fresh signed
slips are 2.30031–2.76983 µm, minimum incident phase is
0.0200391 and frictional loss is 0.0422810 J/m per bend.
These observations support overlap even with an independently
localized late formation. They do not establish the accuracy
of its reaction margin.

## Why the late force score fails

The largest nominal gap is 3.476103 MPa at the 40.500
endpoint on key 287. It lies at x = −208.0547 mm,
s = −208.2445 mm in signed coordinates. Key 2084 is the
opposite-side counterpart. The implicated sections are
outside even the final 10 nm travel front. The original
clocks inserted their preceding lows at 39.969851660 and
39.970104775. This shifts the birth clocks by 0.253 ns.
Support agrees. There are two, four and two opposite signs at
40.375, 40.448223 and 40.500, respectively, counting stations.
At the largest absolute traction gap itself both rates are
positive.

| At 40.500, key 287 | Original | Nested from same 40 µs state | Nested from 8 µs |
|---|---:|---:|---:|
| DG coefficient 3644 | 9.02410e−8 | 1.86540e−20 | 1.81648e−20 |
| C (m/Pa) | 2.37302e−24 | 4.90534e−37 | 4.77671e−37 |
| D (m) | 1.99096e−16 | 4.11558e−29 | 4.00765e−29 |
| Slip (m) | 1.89444e−16 | 4.08650e−29 | 3.97941e−29 |
| V (m/s) | 5.17443e−9 | 2.27397e−27 | 2.22977e−27 |
| f (MPa) | 4.067297 | 0.592807 | 0.591194 |

A fresh replay of the five pairs from 40 to 40.625 repeats
the original states. Changing the clocks alone accounts for
3,474,489.86 Pa of the difference at this station. Changing
the incoming history at fixed nested times accounts for the
remaining 1,613.40 Pa. In the separate resistance-law split,
the rate contribution is 3,476,103.26108 Pa and the age
contribution is +0.000006 Pa. The local rate gap is even below
10⁻⁸ m/s. Near zero an absolute speed tolerance alone misses
a large change in signed logarithmic resistance.

Reassembly at both stages of all three pairs checks the
original equations and shows how the rate changed. Attribute
the compliance at each point to the contributions Nᵢdᵢ in d,
evaluating F/d by its regular expression at zero. Only row
3644 contributes on this cut. The entire reflected compliance
comes from row 4131. The original endpoint moves that row
from essentially zero. Both nested calculations hold it.
Reconstructing f as (D − slip)/C and substituting the measured
rate and age in the signed law independently reproduce the
tractions. The issue affects the discrete evolution of damage
in an almost virgin cell.

The union of the stations with a reversal or at least
0.1 MPa difference in the original window has 28 keys and
a combined weight of 2.57914 mm. On the four completed
histories, including the displaced partition, their greatest
final travel is below 1.76 × 10⁻¹³ m. Their combined friction
and radiation are 4.93–5.05 × 10⁻¹⁰ J/m, compared with
5.6997–5.6999 J/m for the specimen. The power has the
correct sign even on the reversing samples. Small dissipation
on these sections does not establish accuracy of the local
reaction or guarantee that a later grant is insensitive.

### Limits of additional refinement near the reversal

The displaced six-pair calculation reaches 40.625. Its only
common time with the original five-pair partition is that final
endpoint. The gap there is 2,105 Pa and 2.8202 × 10⁻⁴ m/s.
The nested five-pair comparison has ten common times, seven
traction failures and ten rate failures. Two excess changes of
row motion appear on each clock.

Two further attempts hit the original Newton limit. The failed
requests and accepted prefixes are separate from the completed
windows. Fresh attempts from each parent reproduce the failures.

| Partition | Completed pairs | Parent (µs) | Request (µs) | Failed stage (µs) | Alternating free counts | Changing rows |
|---|---:|---:|---:|---:|---:|---:|
| Second regular split | 7 | 40.2285534 | 40.2500000 | e at 40.2500000 | 1600 / 1590 | 10 |
| First displaced split | 5 | 40.2607233 | 40.3125000 | g at 40.2910534 | 1604 / 1592 | 12 |

On the regular split the final two pre-pivot maxima are on
rows 3644 and 4131. The reactions are −0.16748 and +0.003014
against a tolerance of 6.9444 × 10⁻¹³. On the displaced
split both maxima are on 3644. These are precisely the two
coefficients identified in the compliance decomposition at 40.5.
This connects the difficulty to phase motion close to the new
sliding front. It does not show that the admissible physical
solution is unique.

From the regular parent the γ, half and quarter requests all
pass both stages with maximum KKT ratios of 0.00191, 0.33224
and 0.00995 respectively. From the displaced parent all three
fail again, each consuming 86 factorizations. No such trial
advances the parent. The evidence does not justify treating
step reduction as a reliable remedy.

## Temporal accuracy of the hold

For each clock pair the second grid independently locates its
formations. Compare exact common physical times, including
original internal stages, without interpolation. Each entry
under failures counts **times**. The last column counts excess
**row transitions** within common spans, on first / second grid.
Smooth means no row changes motion on either grid during the span.

| Grid, part | Common | Traction ≥822 Pa | Rate ≥10⁻⁸ m/s | Largest Δf (Pa) | Largest ΔV (m/s) | Motion differs | Net differs | Extra transitions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 36, all | 831 | 296 | 831 | 3,476,103 | 0.00102046 | 21 | 14 | 44 / 60 |
| 36, g | 407 | 155 | 407 | 280,226 | 0.00102046 | 10 | 8 | 18 / 32 |
| 36, e | 424 | 141 | 424 | 3,476,103 | 0.00096088 | 11 | 6 | 26 / 28 |
| 36, smooth | 414 | 94 | 414 | 484,924 | 0.00055217 | 0 | 0 | 0 / 0 |
| 36, switching | 417 | 202 | 417 | 3,476,103 | 0.00102046 | 21 | 14 | 44 / 60 |
| 48, all | 238 | 104 | 238 | 66,220 | 0.00099524 | 12 | 6 | 20 / 44 |
| 48, g | 116 | 56 | 116 | 56,626 | 0.00099524 | 8 | 5 | 10 / 24 |
| 48, e | 122 | 48 | 122 | 66,220 | 0.00073878 | 4 | 1 | 10 / 20 |
| 48, smooth | 69 | 19 | 69 | 35,163 | 0.00041242 | 0 | 0 | 0 / 0 |
| 48, switching | 169 | 85 | 169 | 66,220 | 0.00099524 | 12 | 6 | 20 / 44 |

Both seed-relative variants also fail at every common time.
At the common observations material membership agrees on each
mesh. The positive phase coefficient mask differs at 33 of
the 238 finer-grid times, and at none on the nominal mesh.
The largest birth-clock differences are 1.5071 ns and 0.3085 ns.
The maximum full-field travel differences are 0.62731 and
0.39190 nm, with phase differences 2.4011 × 10⁻⁶ and
8.5433 × 10⁻⁷ respectively.

On the nominal grid the half-margin test fails at 21 times
for either reconstruction and 16 times on rows held throughout
the span. The corresponding counts on the finer grid are
five and four. Maximum solved ratios are 8.4944 and 4.3065.
There are no held-sign disagreements. Substituting the other
traction field fails the margin test at 10 and 12 times in
the two directions on the nominal mesh. Four and three times
respectively have a sign reversal in the substitution.
The finer grid has one failure in each direction and one
reversal in the first. These adverse results preclude a
pointwise timing qualification.

### How the clock affects individual observations

The 831 shared times on the nominal grids give 406,992
station-time comparisons per bend and per threshold. For
travel since 5.75 or birth, the 10 nm, 100 nm and 1 µm
decisions differ once, twice and three times per bend.
The respective largest ratios of gap to smaller threshold
distance occur at 23.94822, 26.07322 and 41.250. Fresh and
lifetime travel give the same mismatch counts. The largest
nominal bend travel gap is 0.526 nm or less. On the finer
six-point grids there are no mismatches in 101,646 comparisons
per side and threshold. There are none in the 261,672
common-time comparisons of the continued native and original
FE histories per side and threshold. These counts do not
include noncommon times.

An example of a **mesh-dependent miss** occurs at |x| = 100 mm.
On the matched 36 × 24 preparation the adjacent compliances
at 6.75 µs are 1.163 × 10⁻¹⁶ and 3.760 × 10⁻¹⁷ m/Pa.
On the finer preparation both are still zero. The table uses
travel since 5.75 µs or later birth and the same interpolation
in physical x at both times. Clocks include g and e.

| Preparation | At 6.75 (nm) | At 8 (nm) | First 100 nm bracket (µs) |
|---|---:|---:|---|
| Nominal 36 × 24 | 6.3692 | 96.2345 | Not reached |
| Matched 36 × 24 | 6.3692 | 96.2325 | Not reached |
| 48 × 32, six | 0 | 123.1961 | (7.921875, 7.931028] |
| 48 × 32, eight | 0 | 122.0566 | (7.931028, 7.937500] |
| 48 × 32, six nested | 0 | 123.1971 | (7.927237, 7.931028] |

A reversal of the ordering of small travel signals before
the stop coexists with agreement about subsequent connected
entry. The first difference is in support and grant timing
during loading. The fully independent quadrature-order control
ends at 9 µs. It does not test later passage at higher order.

### Moving the observation times

All windows below begin at the same **physical parent within
each row**, with that parent's own stage pair, permission and
ledger. Every original schedule is first replayed exactly.
Compare the last regular subdivision with the separately
displaced and subdivided partition. The two latter schedules
do not have a fixed ratio of step sizes.

| Test | Original endpoints (µs) | Second nested (µs) | Displaced (µs) | Nested displaced (µs) |
|---|---:|---:|---:|---:|
| Entrance | (12.70, 12.75] | (12.71716, 12.72929] | (12.675, 12.725] | (12.70429, 12.725] |
| 2 | (29.25, 29.375] | (29.32322, 29.35355] | (29.3125, 29.4375] | (29.3125, 29.38572] |
| First later birth passing jointly | (29.625, 29.75] | (29.625, 29.66789] | (29.5625, 29.6875] | (29.63572, 29.6875] |
| 2.5 | (41.125, 41.25] | (41.125, 41.16789] | (41.0625, 41.1875] | (41.0625, 41.13572] |

Brackets overlap for each event, on each side. The successive
maximum traction differences for the two regular subdivisions
are 14.57 and 8.88 kPa near entry, 2.16 and 5.51 kPa near the
second marker and 25.40 and 33.63 kPa near the outer marker.
All displaced-versus-nested-displaced partitions also fail
the force and absolute rate tests. Near the outer marker the
second regular split has two excess switches on each grid.
Agreement on the event over these intervals gives no observed
order of local convergence.

The first nominal bend disagreement on travel since 5.75 µs
occurs at 23.948223 on right key 1627 and its counterpart.
The two values are 10.01392 and 9.998997 nm. At the 1 µm
level a late example is key 1774 at 41.25 with 1000.020
and 999.951 nm. These small, resolved changes of classification
are retained even though the common end observations agree.

## Coverage, cost and physical checks

All runs were local, with at most two single-thread jobs,
one rank per private ASPECT process and disk scratch. UMFPACK
is direct. There are no Krylov iterations. Durations below
are elapsed seconds summed over blocks, including overlap
between jobs. FE includes its physical audit. ASPECT records
the executable duration and the independent audit separately
where available. These are measured costs of the instrumented
experiments, including output. They exclude setup, the initial
build and generation of the final tables.

**Steps** count committed endpoints in this path. **Pairs**
include attempts and localization probes counted by that solver.
**Rejects** count vetoed outer proposals, separate from bracket
probes and separately retained nonlinear failures. A prescribed
native low need not reject a long proposal. **Factors** count
direct factorizations. For the native path the additional
correction count comes from the executable. The FE counter is
the factor count for the Newton corrections. Memory is the
maximum recorded process high-water mark in KiB.

| Path, interval (µs) | Steps / pairs | Accepted Δt (ns) | Rejects / formations | Factors | Native corrections | Seconds | KiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| ASPECT ramp 7.40–8 | 386 / 388 | 0.5903–1.5625 | 0 / 2 | 2153 | 2135 | 1943.1 | 810444 |
| ASPECT unsplit ramp controls | 66 / 77 | 0.5903–1.5625 | 2 / 2 | 652 | 641 | 596.9 | 812108 |
| ASPECT hold 8–31, own late search | 330 / 344 | 1.5625–125 | 1 / 10 | 2047 | 1979 | 2898.9 | 981900 |
| ASPECT failed match 27–29 | 17 / 18 | 30.405–125 | 0 / 1 | 99 | 95 | 190.2 | 963796 |
| FE 36 original 8–44 | 441 / 566 | 0.1667–125 | 17 / 17 | 3529 | | 2007.8 | 1082496 |
| FE 36 nested 8–44 | 866 / 984 | 0.5826–73.2233 | 17 / 17 | 5317 | | 3041.1 | 1082496 |
| FE 36 matched preparation 8–9 | 43 / 52 | 7.4270–25 | 1 / 1 | 246 | | 77.9 | 988420 |
| FE 48 six 8–13 | 128 / 179 | 0.7983–50 | 6 / 6 | 1359 | | 802.6 | 1763984 |
| FE 48 six nested 8–13 | 250 / 300 | 0.4898–29.2893 | 6 / 6 | 1963 | | 1278.3 | 1765108 |
| FE 48 eight 8–9 | 45 / 70 | 0.7983–25 | 3 / 3 | 526 | | 344.4 | 2885048 |

At the pilot stop of 8.05 the original and nested FE runs cost
39.37 and 78.23 s. The native run took 129.69 s on the original
clock. Through 13 the cumulative costs are 363.28, 638.53
and 1139.92 s. Through 31 they are 998.86, 1642.67 and
2898.91 s, respectively. The native hold has 365.15 s of
additional recorded independent audit time. The independently
searched block does not separately meter its Python audit.
The prescribed native comparison passes 594 hold stages
through 27 before the separate failed interval. The subsequent
32 observations on the 29–31 interval give maximum gaps of
1.3814 × 10⁻⁶ Pa and 1.1311 × 10⁻¹³ m/s, retaining the
nonzero birth-time difference.

Independent loading from rest to 8 on 36 matched, 48 six,
48 eight and 48 six nested cost 382.0, 750.2, 1101.7 and
1356.2 s. Each includes an initial unconsumed permission.
The overlapping and failed attempts have their own records.
The separate failed-prefix group costs 1185.0 s and 2187
factorizations. The two late cycle diagnoses add their own
shorter probes, including three unsuccessful 86-factor
solves. The 14 native restart controls account for another
59 accepted steps, 60 pairs, 395 factors and 531.8 s. The
independent nominal FE ramp reconstruction costs 552.2 s,
401 pairs and 2236 factors. The tables distinguish these
from the histories used to infer advance.

A cold native restart from the archived stop repeated 1,191,960
serialized values, eight factorizations, 11.61 s and 808772
KiB. The independent FE restart from 8.05 repeated its first
post-stop formation and eight stage records, using ten pairs,
50 factors and 13.05 s. It checks the incoming permission and
work separately.

### Physical checks over every recorded accepted stage

The reduction contains 186 blocks and 8,702 stage records
including repeated controls and accepted prefixes. It counts
4,351 completed steps, 5,013 pairs and 29,659 factorizations
in those blocks. Sixteen paths contain failed requests. The
failed native comparison is additional and has a completed
physical solve. Each unsuccessful request stops at the last
accepted parent. Three probes publish no step. Independent
reassembly checks 60 selected stage records, including both
recovered finer-grid pairs, the peak-force pairs and the
native continuation. The failed low and both surrounding
brackets are reassembled separately.

| Maximum observed | Value | Limit |
|---|---:|---:|
| True relative native linear residual | 1.741e−13 | 8e−13 |
| Momentum / divergence | 1.469e−18 / 1.626e−22 | 1e−13 each |
| Pressure gauge (Pa) | 8.234e−10 | 1e−5 |
| Assembled / solved phase KKT ratio | 0.95796 / 0.95791 | 1 each |
| Phase projection | 3.039e−13 | 5e−10 |
| Relative compliance | 9.9372e−12 | 1e−11 |
| Relative section equation | 4.794e−12 | 1e−11 |
| Signed law (Pa) | 1.819e−12 | 1e−4 |
| Age residual (s) | 2.169e−19 | 1e−13 |
| Slip / travel residual (m) | 6.605e−24 each | 1e−15 |
| Section inventory (m) | 3.682e−19 | 1e−15 |
| Stage excursion | 0.15287 | ≤0.43 |
| Polarized work identity (J/m) | 1.794e−11 | 1e−9 |

All accepted histories have positive effective slope. No
irreversibility, age, permission or fixed-wall check failed on
an accepted stage. Among 130 saved block endpoints and their
incoming internal stages, the two connected-front calculations
differ by at most 6.061 × 10⁻¹³ m. Both manufactured face
losses and the interior crossing test passed. Reintegrating
the 44 µs nested hold gives maximum discrepancies of
2.09 × 10⁻²³ m in signed slip or travel and 2.58 × 10⁻¹⁶ J/m²
in either local loss. The cumulative global account agrees
within 2.66 × 10⁻¹⁵ J/m.

### Compliance close to its limit

The largest relative discrepancy of the native section
compliance is 9.9371152 × 10⁻¹² at g = 18.6982233047 µs,
on key 726, x = −149.95397 mm. This uses 99.37% of the
unchanged 10⁻¹¹ limit. The velocity here is 3.50 × 10⁻¹⁷ m/s.
The only contributing coefficient on this cut is DG row
3023 in cell 335. Re-evaluate the section on the same binary
box edges in 65-digit arithmetic. For this contribution
d = d₃₀₂₃ u²v² in the cell's reference coordinates. At 6,
12 and 20 Gauss points per curved normal segment the
high-precision values agree to better than 10⁻²² relatively.

| Evaluation | C (m/Pa) or change relative to 65-digit reference |
|---|---:|
| Native | 9.006597760859657 × 10⁻³¹ m/Pa |
| Independently reconstructed | 9.006597760770157 × 10⁻³¹ m/Pa |
| 65-digit reference | 9.006597760770151 × 10⁻³¹ m/Pa |
| Substitute native u | +6.3371 × 10⁻¹² |
| Substitute native v | +2.3752 × 10⁻¹² |
| Substitute native area weight | +1.2256 × 10⁻¹² |

Using all three exported inputs together, with the same
Jacobian convention, reproduces native C to 1.46 × 10⁻¹⁶
relatively. The separate geometry substitutions explain this
near-limit case. Increasing the order on this same normal
does not materially change C. This local quadrature check
cannot establish that an independently evolved higher-order
history passes the later markers.

## Rechecking the evidence

Starting from the retained package in fresh disk scratch
recovers all 85 decoded tables, the annotated image byte for
byte, the 60 reassembled stages and the failed row comparison.
Of the two unsplit late ramp controls, the first matches all
three proposal times. The second reproduces differences in
six of ten proposed endpoint times (attempts 2, 3, 4, 7, 9
and 10), but only two of 66 accepted stage times differ.
The independent endpoint and text-ledger audit
covers the later extension as detailed in the review. A second
cold check from the published archive takes 10.49 s for two
native steps and 11.57 s for the FE formation replay. It gives
the same serialized native values, FE stages and event as
the first check.

Passing these archive checks means that the adverse numerical
results can also be reproduced. In particular the failed
prescribed-time comparison, time-grid scores and unsuccessful
Newton attempts remain open. The present evidence supports
continued advance over the observed interval. A quantitative
propagation speed needs further numerical qualification and
a curvature attribution needs a matched straight calculation.
