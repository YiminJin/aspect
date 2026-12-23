# Stage 20C.11 · Numerical record

The two meshes use 36 × 24 and 48 × 32 Q2/Q1 cells, respectively.
The prescribed curve, nominal seed radius (78.125 mm), length
scale (62.5 mm), constitutive data, irreversible phase bounds and
82 MPa wall lift are those of 20C.10. The seed is built on each
grid. Its discrete support, the quadrature subdivision, the
material keys and the set of cells touched by a section depend
on that grid. The two clocks on each grid start from their own
fully evolved histories. The local 40 µs comparison alone shares
an identical accepted starting pair across partitions.

## Which nonlinear solves failed?

Nine accepted pairs from the nominal 39 µs endpoint reproduced
the saved 40 µs parent. The three successful controls matched
all 5, 10 and 6 pairs of their original windows. The regular
20-pair path first completed 7 pairs and the shifted 12-pair path
completed 5. Their next requested endpoints were 40.250000 and
40.312500 µs. The complete pre-pivot traces match 66 and 60
previously saved entries, including the 6 converged or iterating
g records before the first e failure. The finer 10.7 µs and
nominal-grid 11.3 µs requests each match 60 such records.
The earlier nested trial has a saved scalar-seed record instead.

The signed row on the last iteration **before** a pivot need
not be the largest residual printed by the exception. Bound
crossings inside the same iteration can change the tested free
set and reassemble before the iteration limit. For example at
11.291421 µs the mixed maximum changes from 1.8482e−24 at
factor 85 to 9.2199e−24 after the crossing solves at factor 87.
The last pre-pivot phase ratio on row 3786 is 1.67e10. On the
two original late failures the mixed maxima are 5.17e−24 and
5.89e−24 but the phase ratios are 4.34e9 (4131) and 2.74e11
(3644). Accepting based on equilibrium alone would be unsafe.

### Identical clocks

The old scalar-only rescue succeeded at 11.291421 µs. Applied
unchanged to the two late requests, it exhausted another Newton
budget in each case. The pilot spent 94 + 97 and 85 + 91
factorizations, respectively, with **zero** accepted pairs.
The subsequent test also tried decreasing a norm of both mixed
and constrained phase defects, within the existing row space,
to obtain a new starting point. The table counts full direct
factorizations, including bound crossings. Each request runs
both stages again before acceptance.

| Grid and path | Failed stage (µs) | Row chosen for seed | Scalar probes | Factors on failed pair(s) | Factors for new guess | Factors in final pair |
|---|---:|---:|---:|---:|---:|---:|
| 48 nominal | g 10.679289 | 6774 | 19 | 85 | 0 | 6 |
| 48 nested | g 10.667157, e 10.679289 | 6774 twice | 19 + 15 | 85 + 90 | 0 | 0 |
| 36 nested | g 11.291421 | 3786 | 13 | 87 | 0 | 5 |
| 36 regular, 20 pairs | e 40.250000 | 3644 | 11 | 94 | 4 | 13 |
| 36 regular, next pair | g 40.275126 | 3644 | 12 | 86 | 10 | 6 |
| 36 shifted, 12 pairs | g 40.291053 | 3644 | 12 | 85 | 8 | 7 |
| 48 nested, last block | e 43.698223 | 7245 | 16 | 92 + 92 | 0 | 8 |

The zero in the final column means that both fresh evaluations
already satisfied the coupled equations. The recovered nested
request still cost 175 factorizations. Each full stage checks
the actual mixed fields, material state, all signed reaction
tests and work before the pair becomes a parent. Every limit
stays in the records. The regular prefix was also stopped by a
recorder exception after the first limit. Its restart used
the last accepted pair and repeated the entire failed request.
On the new 48 × 32 nested clock the original e cycle also
repeats on a cold start. The last row charges both failures.
The same-time recovery then permits all five remaining endpoint
requests through 44 µs without another limit.

The scalar bracket for the 40.25 µs endpoint spans reactions
−0.167481 and +0.00301354 on row 3644. The next g bracket is
−0.181757 to +0.00511324. The shifted g bracket goes from
+0.00459714 to −0.190009. These variations are unnormalized
phase residuals, in J/m. The stored tables also report the
lower obstacle, tolerance and value of the trial coefficient.
No sign was assigned to obtain a pivot.

### What changes when only the starting point changes?

The following costs count all factorizations on **one**
request each. Start with the usual extrapolation and largest
bracket, try the opposite bracket orientation and another
bracketed row, then start from incoming fields instead. The
40.292893 µs request uses the verified 40.25 µs repeat as
its parent. For the other five the parents come from the
original failed windows.

| Target (µs) | Normal | Opposite | Incoming |
|---|---:|---:|---:|
| 10.700000 | 91 | 91 | 165 |
| 10.679289 | 175 | 175 | 162 |
| 11.300000 | 92 | 92 | **187 refused** |
| 40.250000 | 111 | 111 | 186 |
| 40.312500 | 100 | 100 | 132 |
| 40.292893 | 102 | 102 | 140 |

The two earlier 48-grid cases use row 7049 in the reverse
orientation. The 36-grid early case uses 3989. All three
late cases use 4131. These three give zero differences in
all compared quantities for that reversal. Incoming fields
can trigger additional Newton cycles even on a step for
which extrapolation succeeds. Four ordinary neighboring
steps take 17, 11, 14 and 10 factorizations on the original
start and 59, 168, 88 and 69 on the incoming start. The
second of these needs both g and e interventions.

Of the 17 additional challenges (including the one change
to the search direction explained in REVIEW), 16 pass both
physical stages. Among their 32 observations, the maximum
differences from their own controls are

| Quantity | Maximum |
|---|---:|
| Absolute rate | 1.612e−16 m/s |
| Absolute traction | 2.044e−5 Pa |
| Change in phase | 2.585e−17 |
| Absolute compliance | 6.311e−30 m/Pa |
| Travel | 6.618e−24 m |
| Age | 2.060e−18 s |
| Integrated station friction | 5.329e−19 J/m |
| Integrated station radiation | 2.616e−18 J/m |
| Held reaction or force substitution ratio | 4.031e−10 |

The times, formation identities, movement and held signs
match on all of them. Four relative changes of very small compliances
require more care, as shown in REVIEW. These trials find
no materially different admissible branch at a fixed
request. They do expose a refused retry at precisely the
same time. Withholding the failed trajectory is essential.
A finite set of initial guesses cannot prove uniqueness.

### Time partition sensitivity

Integration effects appear before the first large traction
gap. For 10 and 20 regular pairs the very first shared time
at 40.042893 µs already misses the rate comparison, by
1.756e−6 m/s against the 1e−8 target. The traction gap is
15.68 Pa. The first seven shared times keep this gap below
45 Pa. It jumps to 3.339 MPa on section 289 at 40.25 µs.
For 5 and 10 regular pairs the first shared observation at
40.073223 µs has a 4.437e−6 m/s rate gap and 38.46 Pa
traction gap. Their first traction failure also occurs at
40.25 µs, on 288. The shifted partitions first fail the
traction target at 40.260723 µs.

At 40.25 µs the change in a coefficient since the preceding
common sample differs on rows 3644 and 4131 between the first
two regular partitions, even though the instantaneous end masks
agree. At 40.50 µs those rows move on the 5-pair clock while
the 10- and 20-pair clocks still hold them. This coincides with a
large traction discrepancy on sections 287 and 2084. Both rows
move by the common 40.573223 µs observation. The two half-bends
are measured separately.

| Section 287 at 40.50 µs | Traction (MPa) | Signed V (m/s) | Slip (m) | Compliance (m/Pa) |
|---|---:|---:|---:|---:|
| Regular 5 | 4.0673 | 5.174e−9 | 1.894e−16 | 2.373e−24 |
| Regular 10 | 0.5928 | 2.27e−27 | 4.09e−29 | 4.91e−37 |
| Regular 20 | 0.6902 | 7.43e−27 | 1.12e−28 | 1.34e−36 |

The tiny denominators are positive physical quadrature sums.
The station law still applies. A small slip discrepancy divided
by a very small compliance can coexist with a large stress
difference. There is no justification here for discarding
sections according to that denominator. At 40.625 µs all five
paths agree on membership and motion, yet the largest difference
between them is still 5.929e−4 m/s and 4.253 kPa. Comparing
the 20-pair regular clock with the 12-pair shifted clock gives
3.237e−5 m/s and about 284 Pa.

### Five independent continuations

From 40.625 to 44 µs the requested grid has 27 times separated
by 0.125 µs. Localizing two permissions adds two endpoints to
each run. Each continuation solves 48 pair proposals including
the localization trials. The 29 accepted pairs use the run's
own entering fields, slip, age, eligibility and work. For this
comparison even a sub-picosecond clock difference remains a
different time.

| Window partition | First low (µs) | Second low (µs) |
|---|---:|---:|
| Regular 5 | 41.460934874 | 43.751201096 |
| Regular 10 | 41.460947058 | 43.751207027 |
| Regular 20 | 41.460951387 | 43.751208863 |
| Shifted 6 | 41.460936906 | 43.751201830 |
| Shifted 12 | 41.460951319 | 43.751208076 |

Rows 3320 and 4455 grant sections 270–275 and 2096–2101.
Rows 2996 and 4779 grant 264–269 and 2102–2107. All five
paths agree on both sets, with low spreads of 16.513 and
7.767 ps. These spreads measure partition dependence, distinct
from the low/high uncertainty of any individual local search.
On the second veto, the original proposal to 43.875 µs already
has a negative virgin margin at g. Its e is also inadmissible.
Neither stage contributes to the trajectory. Both g signs
of the short localized witnesses must be nonnegative.

## Which physical observations survive refinement?

The comparison uses the same nominal endpoint requests on the
two grids. Each run inserts its own permission lows. The contour
coordinate is arclength along a single bend. The marker abscissae
are Cartesian, in multiples of ℓ. Transverse radius is measured
from the centre along x = 0, using the smaller of the two DG
traces. Lengths and work below describe one side unless specified.

| Physical clock (µs) | 36 guide at 0.020 (mm) | 48 guide (mm) | 36 transverse (mm) | 48 transverse (mm) |
|---:|---:|---:|---:|---:|
| 8 | 76.508 | 76.714 | 69.898 | 69.874 |
| 31 | 128.745 | 129.697 | 109.744 | 109.740 |
| 44 | 165.933 | 167.618 | 113.277 | 113.599 |

The longitudinal gains are 89.425 and 90.904 mm. The radii
grow by 43.379 and 43.726 mm. At 44 µs the between-grid spread
is 1.685 mm along the guide, 0.323 mm across. Reducing the
contour threshold to 0.010 moves the guide result to 176.952
and 178.563 mm and the transverse result to 120.817 and
121.091 mm. The choice of level is important even where both
discretizations give the same qualitative conclusion.

### Threshold and face sensitivity

The first joint endpoint at 2.5ℓ includes the two fixed slip
and travel conditions even when the phase threshold changes.
Here the guide and transverse distances are at 44 µs, in mm.
The last columns give µs from the start of the experiment.

| Level | Guide 36 | Guide 48 | Transverse 36 | Transverse 48 | First joint 36 | First joint 48 |
|---|---:|---:|---:|---:|---:|---:|
| 0.0100 | 176.952 | 178.563 | 120.817 | 121.091 | 37.750 | 37.375 |
| 0.0125 | 173.777 | 175.417 | 118.655 | 118.941 | 38.625 | 38.125 |
| 0.0150 | 170.933 | 172.587 | 116.710 | 117.009 | 39.625 | 39.09244 |
| 0.0175 | 168.334 | 170.005 | 114.930 | 115.241 | 40.375 | 40.000 |
| 0.0200 | 165.933 | 167.618 | 113.277 | 113.599 | 41.250 | 40.750 |

For the positive transverse ray the 0.020 radii seen from
the two incident columns at 44 µs are 113.276604 and
113.276639 mm on the 36 grid and 113.599315 and 113.599323
mm on the 48 grid. The incident traces on the 48 grid at
+2.5ℓ are 0.034303546 and 0.034303904. At +1.5ℓ there are
four values in [0.17324571, 0.17324844]. The reflected ray
uses its own field and labels. The face and marker tables keep
the individual values and both choices of station sampling.

### Fixed positions and fresh sliding

These are the first accepted endpoint brackets for the 20B
joint test in µs. The last two columns give independent linear
interpolation of fresh travel at 44 µs in µm on the nominal
time grids. At those markers it equals signed fresh slip to
the precision shown.

| Position | 36 nominal | 36 nested | 48 nominal | 48 nested | Fresh 36 | Fresh 48 |
|---|---|---|---|---|---:|---:|
| 1.5ℓ | (12.70, 12.75] | (12.70, 12.72929] | (12.55, 12.60] | (12.55, 12.57929] | 30.581 | 31.726 |
| 2ℓ | (29.25, 29.375] | (29.32322, 29.375] | (28.875, 29.00] | (28.94822, 29.00] | 13.567 | 14.292 |
| 2.25ℓ | (35.75, 35.875] | (35.75, 35.82322] | (35.25, 35.375] | (35.32322, 35.375] | 7.691 | 8.202 |
| 2.5ℓ | (41.125, 41.25] | (41.125, 41.19822] | (40.625, 40.75] | (40.625, 40.69822] | 3.702 | 4.037 |

At 2.5ℓ the nominal time brackets imply an earlier passage
on the 48 × 32 grid by between 0.375 and 0.625 µs. The final
interpolated rates there are 0.6643 and 0.7040 m/s with
tractions of 8.048 and 8.188 MPa. The finer marker lies on a
grid face. The smaller incident phase is 0.020370 at its
first joint endpoint and 0.034304 by 44 µs. Already-live
material at the stop could never, on its own, prove later
birth. The following counts test the later-born population
directly.

| At 44 µs, one bend | 36 × 24 | 48 × 32 |
|---|---:|---:|
| Later-born sections meeting joint test | 297 | 554 |
| Their physical length (mm) | 40.271 | 42.627 |
| Their minimum slip (µm) | 2.111 | 2.095 |
| Their friction loss (J/m) | 1.3934 | 1.5535 |
| All later births in bend, friction loss (J/m) | 1.5214 | 1.6787 |
| Total bend friction loss since wall stop (J/m) | 4.7601 | 4.9959 |

Endpoint resolution is distinct from passage on a g sample.
Including g, the 2.5ℓ crossing intervals narrow to
(41.125, 41.19822] and (40.625, 40.69822] µs on the
nominal clocks. Passage persists on the later samples in
each case. The first joint observation on any **later-born**
section appears in (29.625, 29.75] and (28.875, 29.00] µs.
At that endpoint two sections per side on the 36 grid cover
0.20056 mm. Seven per side on the 48 grid cover only 0.05644 mm.
The larger count initially represents less physical length.

## Why the large steps move

Count new arclength per side at a grant's low. The table lists
all groups longer than half a cell width. The remaining events
are in the figure and in each trajectory's formation table. The
half-cell cutoff only sorts the display. No physical or numerical
test uses it. Δs is the actual change in the connected 0.020
arclength from the preceding accepted endpoint. The first three
quantities in each record are in µs, mm and cell widths.

| Grid | Low (µs) | Added (mm) | Added / h | Tied cell starts at x (mm) | Δs (mm) |
|---|---:|---:|---:|---:|---:|
| 36 | 10.862565 | 18.516 | 0.889 | 125.000 | 0.03579 |
| 36 | 21.968558 | 16.519 | 0.793 | 145.833 | 0.15445 |
| 36 | 32.625167 | 15.810 | 0.759 | 166.667 | 0.00039 |
| 36 | 39.969852 | 17.534 | 0.842 | 187.500 | 0.28897 |
| 48 | 10.502794 | 13.937 | 0.892 | 125.000 | 0.00820 |
| 48 | 18.067889 | 11.739 | 0.751 | 140.625 | 0.11985 |
| 48 | 27.059976 | 10.779 | 0.690 | 156.250 | 0.11890 |
| 48 | 33.944555 | 10.652 | 0.682 | 171.875 | 0.17680 |
| 48 | 39.300347 | 12.161 | 0.778 | 187.500 | 0.15300 |
| 48 | 43.563315 | 13.742 | 0.880 | 203.125 | 0.21879 |

The listed cells on the positive bend begin at successive
vertical faces separated by exactly h. Reflected cells give
the same physical lengths on the other bend. The corner-based
projection of these cells, with previously covered intervals
removed, predicts the exact key sets for **all** 17 and 27 grants.
Its integrated added lengths differ from the summed section
weights by at most 7.88e−17 m. The fourth large 48-grid grant
occurs at 33.944555 µs. The 34.281927 µs low adds only 1.143 mm.
Reading a sparse running count confuses a permission with its
subsequent consumption.

Neither the whole-specimen nor the bend maximum of |V| nor
step-mean friction plus radiation power has a strict sampled
peak within ±0.25 µs of these ten groups. Individual markers do
show small extrema. On the nominal clock the 2ℓ speed peaks
locally near the first group on each grid. On the 48 grid
2.25ℓ and 2.5ℓ also show extrema near the second and third
groups. The respective neighborhood maxima are about 1.79,
1.13, 1.16 and 1.63 mm/s. The additional travel over the next
roughly 1 µs at these markers is 1.86, 4.15, 2.98 and 5.18 nm.

The six large fine-grid events survive time refinement at
10.502817, 18.068024, 27.060236, 33.944870, 39.300669 and
43.563579 µs. Independent recomputation of the three peak
signals from both clocks on both meshes confirms the zero
counts within ±0.25 µs. Widening the diagnostic window to
±0.5 µs includes one bend maximum for the first large group
on each 36-grid clock, at a distance of 0.367 µs. The
nearest corresponding 48-grid maximum is 0.603 µs away.
Even within ±1 µs, only the first group on each history
has any of these peaks, all in bend speed. Power is
averaged over a step and timed at its centre.

None of the newly permitted groups has a station above 10 nm
of travel at an observed endpoint in its first microsecond.
The last 48-grid group has only 0.437 µs of follow-up. Several
groups have substantial sliding later, including 7.30 mm of
the last nominal group above 10 nm by 2 µs after permission.
The evidence supports an eligibility change set by mesh
geometry. It does not resolve substep velocity pulses or
establish a physical burst at any such low.

## Accuracy after the recovery

On the original 36-grid full histories the absolute 10⁻⁸ m/s
test fails at all 831 shared hold times. The 822 Pa test fails
at 296 times. The worst traction gap is 3,476,103 Pa at 40.5 µs.
Changing an initial guess does not resolve this temporal
accuracy failure. The preserved accuracy tables also retain
the earlier seed-only tests, timing checks, near-entrance
comparisons and adverse results of the pilot controls.

The large differences are not confined to key 287. At 40.25 µs
section 289 differs by 3.433 MPa between 5 and 20 regular
pairs and by 3.339 MPa between 10 and 20. The larger absolute
rate there is only 2.36e−21 m/s. At 40.260723 µs the shifted
6 and 12 pair paths differ by 2.983 MPa on key 288. The
larger rate is 5.71e−22 m/s. The signed tractions on key 287
at 40.3125 µs even have opposite signs, −0.984 and +1.404 MPa
on those two partitions. These are different histories at
common times. Attributing them to multiple solutions of a
single nonlinear system would require a different experiment.

### Follow the discrepancy to the decision

For the part **after** 40.625 µs each comparison with the
regular 5-pair history contains 52 exactly shared observations.
The localized lows are different and so are the g times of
the immediately following pairs.

| Other incoming history | Max ΔV (m/s) | Max Δf (Pa) | Max held ratio | Max force substitution ratio |
|---|---:|---:|---:|---:|
| Regular 10 | 1.7221e−4 | 1369.8 | 0.01257 | 0.06087 |
| Regular 20 | 2.1323e−4 | 1670.2 | 0.01644 | 0.08013 |
| Shifted 6 | 1.0281e−4 | 885.5 | 0.00711 | 0.03117 |
| Shifted 12 | 2.0548e−4 | 1681.6 | 0.01559 | 0.07827 |

Each comparison fails the absolute rate target at 52 times
and traction at one. No matched time changes motion, net
growth, held sign, support or number of intervening switches.
All five give the same 2.5ℓ passage and both later grants.
At 44 µs the spread in connected reach is 27.11 nm and
in total frictional work is 4.33e−6 J/m. The spread in
friction plus radiation is 4.98e−5 J/m. All those spreads
condition on the common pre-window trajectory.

Across the complete 36 × 24 nominal and nested histories
the maximum discrepancy in cumulative travel is 0.6273 nm.
Small differences still change the length above 10, 100
and 1,000 nm at 1, 2 and 3 shared times, respectively.
Instantaneous motion differs at 21 times. No common endpoint
changes the four joint passage decisions. The nested time
grid gives narrower brackets. At 44 µs its 0.020 guide
arclength is 0.878 µm smaller. These statements quantify
observed variation. Two time grids do not bound the
continuum integration error.

### Failed half margins and their consequences

On the 36 × 24 histories, both versions of the held reaction
fail the 0.5 relative test at 21 times. The test still fails at 16 times
when restricted to rows held throughout the shared span. The worst instantaneous ratio is 8.49442 on
row 3645 at 39.573223 µs. It is held with the same sign in
both solutions. The next observed motion is at 39.698223
and 39.667893 µs, respectively. The final coefficients are
0.002664074 and 0.002663824. For each failed observation,
follow its maximizing row through the remaining physical
history. Fourteen of the 21 next-movement clocks differ.
All agree on whether there is subsequent motion, a tie or
a positive final coefficient. No actual held sign changes.

The one-way post-seed force substitutions fail their
half-margin limits 10 and 12 times. At four and three times
respectively the substituted field would actually reverse
a held sign. These fields have the other trajectory's force
but retain their own displacement, phase and history.
They would be dangerous as decisions inside the solver.
On six of the 12 maxima in the second direction one trajectory
is already moving where the other holds. The sign of a
nearly zero moving residual has a different meaning from
a disagreement between two held signs.

All 17 grants have the same keys and ties across the two
clocks. For every grant the two independently localized brackets
are disjoint. The maximum bracket width is
0.125 ps. At the nominal lows of 22.997547 and 33.243830 µs,
the nested path is earlier by 1.507083 and 1.405425 ns.
These violate the retained 1 ns birth-time target for 36
and 24 keys, respectively. The largest birth difference
over live keys therefore fails at 328 of 831 shared times.
Repeating a failure on later clocks does not create another
formation. No common observation changes support. Low/high
width alone cannot quantify temporal integration accuracy.

### Fine-grid time refinement and the row decisions

Across all 729 shared 48 × 32 times the rate test fails
729 times and the traction test fails 357 times. The largest
rate gap is 9.9524e−4 m/s. The largest traction gap is 0.425214
MPa at 39.448223 µs on section 3328. The maximum cumulative
travel change is 1.007 nm. The physical lengths above 10, 100
and 1,000 nm change at 2, 4 and 3 times, respectively. Over
the 491 shared samples in the **new** extension after 13 µs
the corresponding absolute rate and traction failure counts
are 491 and 253. The original 238 comparisons remain intact.

The maximum held ratio is 45.5963 on row 3673 at 32.823223 µs.
Both solutions hold it with the same sign. Its next motion is
at 32.875 and 32.853553 µs and its final values are 0.00628446
and 0.00628506. Both versions of the reaction fail at 32 times,
25 for the rows held throughout the common span. The maximizing
row has a different next-motion time in 24 of the 32 cases.
Neither actual sign, final support, subsequent tie membership
nor the existence of later motion changes. The two substituted
force tests fail at four and six times. The substituted field
would reverse a held sign at four and two times, respectively.
In three and four cases the maximizing row moves on one clock.

Rebuilding motion directly from each coefficient gives the
following numbers. A row observation is one differing row at
one common time. Net change covers the whole shared interval.
Instantaneous motion compares the stage with its own preceding
stage. These tests are sensitive to the placement of g.

| Grid | Different motion times | Row observations | Different net times | Row observations |
|---|---:|---:|---:|---:|
| 36 × 24 | 21 | 48 | 14 | 40 |
| 48 × 32 | 40 | 104 | 21 | 72 |

For example, between 27.25 and 27.323223 µs the nested clock
moves 32 coefficients that stay fixed on the nominal clock.
All 32 are held on both clocks at the common observation and
remain fixed through 44 µs. The largest additional increment
is 1.80438e−6 on row 10571. Its final phase differs by
1.80232e−6. Across all differing observations on both grids
the clocks agree about positive final support and whether any
subsequent motion occurs. A common instantaneous mask alone
would miss the accumulated difference.

All 27 fine-grid permissions retain the same memberships and
tie rows on the two clocks. Every low/high bracket is disjoint
from its counterpart. The largest low displacement is 0.68466 ns,
at the nominal 40.173074 µs grant. No fine-grid birth exceeds
the retained 1 ns target. This does not cancel either timing
failure on the other mesh.

### Passage versus instantaneous field accuracy

On the 48 × 32 nested history, 554 later-born sections per side
pass jointly at 44 µs. They cover the same 42.627 mm and lose
1.55344 J/m in friction. The final guide contour lies 1.304 µm
behind the nominal result and the transverse radius is 0.175 µm
larger. All four joint tests agree at the 379 common endpoints.
Their onset times are still intervals.

On those same 379 endpoint clocks the two **nominal meshes**
give 3, 3, 4 and 4 different joint decisions in order of
increasing marker distance. The maximum differences in
0.020 guide and transverse reach are 1.732 and 0.527 mm.
For 2.5ℓ, restricting the local fields to times after both
histories have passed, the spatial discrepancy reaches
0.04211 m/s and 157.6 kPa. The corresponding time comparison
on the finer mesh gives 3.7824e−5 m/s and 144.81 Pa. These
values refer to interpolation at the same Cartesian positions.
They cannot be interpreted as convergence of individual
material keys under spatial refinement.

### Where sliding matters

These maxima use the relative rates and common fresh-travel
supports defined in METHODS. Each ratio is dimensionless. The
pointwise and length-weighted maxima may occur at different
times and stations. An empty support is excluded, with the
available samples and weights recorded in the rate tables.

| Clock comparison | Shared times | ≥10 nm weighted | ≥10 nm point | ≥1 µm weighted | ≥1 µm point |
|---|---:|---:|---:|---:|---:|
| 36 nominal / nested | 831 | 7.53e−5 | 0.1004 | 1.70e−5 | 5.04e−4 |
| 48 nominal / nested | 729 | 6.63e−5 | 0.0802 | 4.53e−5 | 3.74e−4 |
| Regular 5 / 20 from 40 | 62 | 2.28e−5 | 0.0391 | 3.84e−6 | 5.68e−4 |
| Regular 10 / 20 from 40 | 72 | 5.97e−6 | 0.0185 | 8.58e−7 | 1.74e−4 |
| Regular 20 / shifted 12 from 40 | 53 | 1.57e−6 | 0.00123 | 4.49e−7 | 6.09e−5 |
| Shifted 6 / 12 from 40 | 64 | 1.39e−5 | 0.0357 | 3.88e−6 | 6.04e−4 |

The 20-pair and shifted 12-pair schedules share only the
40.625 µs endpoint inside the window. Their small discrepancy
there cannot rule out a different intervening peak.

## Hold energy

The table uses J/m of out-of-plane thickness for the **whole**
specimen from 8 to 44 µs. Release is −Δbulk. The signed
numerical supply plus obstacle contribution accounts for
demand in excess of release. The wall displacement is
constant. Changes in wall reaction do no work.

| History | Added wall | Release | Δspring | Δfracture | Friction | Radiation | Numerical supply |
|---|---:|---:|---:|---:|---:|---:|---:|
| 36 nominal | 0 | 921.662 | 334.819 | 448.981 | 52.782 | 85.080 | 0.000687 |
| 36 nested | 0 | 921.649 | 334.816 | 448.975 | 52.782 | 85.077 | 0.000193 |
| 48 nominal | 0 | 951.903 | 342.892 | 463.915 | 54.550 | 90.547 | 0.000758 |
| 48 nested | 0 | 951.886 | 342.888 | 463.905 | 54.549 | 90.544 | 0.000212 |

On the nominal fine grid the integrated obstacle contribution is
−2.55e−14 J/m and the maximum identity defect is 1.26e−13
J/m. Relative to the 36-grid nominal history the release is
3.28% larger and the radiation loss is 6.43% larger. A
common conclusion about advance is compatible with a
material spatial difference in the energy partition.
The 48 × 32 nested obstacle term is −1.40e−14 J/m, with a
maximum identity defect of 1.414e−13 J/m. The largest
whole-specimen differences between fine-grid clocks are
0.000858 J/m in friction and 0.003341 J/m in radiation.

## Private ASPECT · where the evidence stops

The one-rank binary used its own 31 µs restart and unsplit
target list. The full 31–33 µs block and the first 14 pairs
of the next block pass. The verified prefix ends at
**34.54714590643352 µs**. Its two tied rows 3329 and 4446
grant 12 sections per bend (1.46505 mm). This is a smaller
permission than the 32.625167 µs group. The 24 keys are
pending. Neither the new histories nor their losses belong
to this parent. Use its archived permission for a restart.

Through this low the native record contains 361 verified
hold pairs and 13 grants, including the terminal permission.
At the 711 exactly shared stages since the stop, the largest
native to FE discrepancies are 4.86e−12 m/s or less in
rate, 0.000186 Pa or less in traction and 3.16e−19 m or less
in accumulated travel. Different event times are absent from
this comparison. The earlier same-time low comparison remains
a separate failure.

| Verified native interval | Shared times | Max ΔV (m/s) | Max Δf (Pa) | Held or net-growth failures |
|---|---:|---:|---:|---:|
| 31 to 33 µs | 31 | 1.62e−13 | 6.81e−6 | 0 |
| 33 to the common 34.5 µs endpoint | 23 | 1.36e−13 | 6.43e−6 | 0 |

At the last verified low, each side reaches 137.2443 mm
longitudinally and 110.4374 mm transversely at 0.020.
The first two joint markers have passed. Neither of the
outer two has passed. Whole-specimen release since 8 µs is
486.2574 J/m. The increases in spring and fracture energy
are 205.0933 and 223.2454 J/m. Friction and radiation consume
27.6824 and 30.2367 J/m. Wall work is zero. The largest
normalized section-equation defect in this verified history
is 4.794e−12 or less. The maximum reassembled KKT ratio is
0.94163 and the maximum energy identity defect is below
1.63e−14 J/m.

### Four excluded pairs

The private process printed a normal exit at 35 µs. Independent
reassembly failed already at g of its 15th pair, on the request
to 34.625 µs. The test uses

\[
 \frac{|D-Cf-U|}{|D|+|Cf|+|U|}<10^{-11},
 \qquad
 \left|\frac{C_{\rm FE}}{C_{\rm native}}-1\right|<10^{-11}.
\]

The first failed stage is **34.5927517785585 µs**. The first
table uses the independently assembled moments at the native
fields. Work and state from this request cannot enter any
verified history.

| Key | C (m/Pa) | Signed rate (m/s) | f (MPa) | Residual (m) | Relative residual | Relative C gap |
|---|---:|---:|---:|---:|---:|---:|
| 420 | 8.1666e−38 | 3.0656e−22 | 1.56372 | −1.8200e−40 | 1.27840e−11 | 2.60353e−11 |
| 1950 | 2.5952e−34 | 9.6660e−19 | 2.22594 | +5.2438e−37 | 1.15916e−11 | 2.37925e−11 |

Both sections fail both tests on all eight dumped stages from
pairs 15–18. A single cold request from permission 14 gives
the same fields, reaction signs, pending set and work entries.
The refused pair and the subsequent three pairs are retained
only for diagnosis. Nothing here qualifies the native binary
at 35 µs or later. The independent FE histories have separate
origins and their own checks.
