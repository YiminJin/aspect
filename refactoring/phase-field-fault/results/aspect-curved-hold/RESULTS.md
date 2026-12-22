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
For the first hold pair, retaining even just the incoming ramp
velocity would have added 3.163 J/m on this grid. Leaving it on
through 9.00 would have added 11,796 J/m. Both actual increments
are exactly zero.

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
23.291 nm. They dissipate 0.000792 J/m in friction out of
0.129669 J/m for that bend. Both nominal grids agree on the length.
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
