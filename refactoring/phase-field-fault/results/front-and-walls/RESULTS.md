# What can be measured on this plane?

## A finite specimen with reproducible growth

Use the prescribed disk, half-box 6 × 4 ℓ and 8 µs ramp.
At equal signed near-axis slip the **60–70 µm** interval passes
for the connected .002 and .020 front positions, absolute travel
at 2.25 ℓ, mean absolute travel on 2–2.5 ℓ and integrated phase
gain on that strip through ±3 ℓ. Grid 3 on the original schedule
is the lowest-cost tested choice for this **specified specimen**.
The numbers below measure sensitivity to the tested discretizations.
There is no assumed asymptotic order.

| Core slip (µm) | Knots | Point travel | Mean travel | Phase gain | .002 s / r (ℓ) | .020 s / r (ℓ) |
|---:|---:|---:|---:|---:|:---|:---|
| 55–60 | 169 | 2.745% | 2.812% | 2.577% | .0264 / .0305 | .0138 / .0028 |
| 60–65 | 138 | 1.728% | 1.797% | 1.728% | .0377 / .0305 | .0160 / .0028 |
| 65–70 | 128 | 1.631% | 1.689% | 1.593% | .0203 / .0305 | .0169 / .0028 |

The three percentages are maximum ranges divided by the smallest
amplitude at a common slip, over all six histories. The lengths
are conservative enclosures rounded upward. The check covers
every interval between native endpoints for the original slip
observer. Alternative registration and the shortened step are
separate marker tests. The earlier interval fails at its left end.
At equal hold time +32 µs, point travel, mean travel and gain
vary by 10.85%, 10.35% and 9.99%. A precise fixed-time amplitude
prediction would require better control of timing.

### Separating mesh, alignment and preparation

Identical physical coordinates and positive supports within each
aligned mesh give the same relaxed disk under changes of half-box.
The prescribed disk is sampled anew on each mesh. At 70 µm the
actual obstacle relaxation and elapsed hold time matter.

| Grid | Relaxed end (ℓ) | Initial AT1 (J/m) | Hold (µs) | .020 s (ℓ) | Point (µm) | Mean (µm) | Gain (mm²) | Age at 2.25 ℓ (ms) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | 1.33333 | 113.408 | 30.9147 | 2.42970 | 4.10124 | 4.36070 | 101.941 | 16.838 |
| 4 | 1.25000 | 114.401 | 30.3977 | 2.42672 | 4.07006 | 4.32801 | 101.287 | 17.120 |
| 4s | 1.38462 | 114.514 | 30.3478 | 2.42620 | 4.06693 | 4.32115 | 101.147 | 17.279 |
| 5 | 1.40000 | 114.916 | 30.1571 | 2.42553 | 4.05517 | 4.31046 | 100.913 | 17.465 |

4s changes the strike spacing as well as alignment. The original
grid-3 to 4 comparison by itself would put local age within 2%.
The full range including the two halved histories and grid 5 is
3.77% at 70 µm. This excludes quantitative point age from the
claim above. See the separate clock measurements for what the
surviving birth value can explain.

![Two fronts and two fixed wake sections](data/refinement.png)

Positive half-lengths of connected axis components and normal
half-widths at fixed strike positions. The lower panels use the
smaller of the two DG widths and show the span when different.
An absent contour has no marker. For these samples .100 first
appears at 1.5 ℓ at the 65 µm marker and is absent at 1.75 ℓ
throughout. The .050 width at 1.75 ℓ is especially sensitive near
onset at 55 µm, spanning .173–.203 ℓ.

| s/ℓ | Core (µm) | Phase | Absolute travel (µm) | .050 width | .100 width |
|---:|---:|---:|---:|---:|---:|
| 1.50 | 55 | .08017 | 12.935 | .75074 | absent |
| 1.50 | 70 | .12323 | 21.353 | 1.02876 | .51399 |
| 1.75 | 55 | .05189 | 7.422 | .20341 | absent |
| 1.75 | 70 | .08833 | 13.848 | .79506 | absent |

These are nominal grid-3 normal half-widths in ℓ. At 70 µm,
across the six histories, .050 spans 1.0270–1.0288 and
.7927–.7951 ℓ, and .100 at 1.5 ℓ spans .5097–.5140 ℓ.
Along the axes the .050 strike / normal intercepts are
2.07386 / 1.52474 ℓ and .100 gives 1.66366 / 1.22254 ℓ.

### Connected passage and directional comparison

First accepted intervals in µs relative to the end of the ramp
on nominal grid 3, using both DG traces for phase and fixed-site
travel interpolation. A bracket includes integration and event
sampling effects. It is not an accuracy estimate.

| s/ℓ | .002 | .020 | 10 nm | 1 Dc |
|---:|:---|:---|:---|:---|
| 1.75 | .875–1 | 12.875–13 | 0–.125 | 6.875–7 |
| 2.25 | 15.750–15.875 | 27.125–27.250 | 7.375–7.500 | 22.875–23 |
| 2.40 | 19.500–19.625 | 30.250–30.375 | 15.500–15.625 | 26.625–26.750 |
| 2.50 | 22.875–23 | absent through 32 | 16.250–16.375 | 28.750–28.875 |

On grid 4 the two traces at 2.25 ℓ at first .002 passage are
.00201450 and .00201074. At 2.5 ℓ the .020 level is already
present by +31.625 µs on grid 5. Thus passage there by +32 µs
has no mesh-independent answer. The secondary relaxed-end-plus-one
site itself ranges from 2.25 to 2.40 ℓ, and its .002 passage right
endpoint from +14.875 to +19.625 µs. The main comparisons keep
the physical coordinate fixed.

For 55–70 µm nominal grid 3 gives $(\Delta s,\Delta r,D)$ of
(.31083, 0, .31083) ℓ and (.30239, .02510, .27730) ℓ for .002
and .020. On the six paths the respective minima .29783 and
.27691 exceed $2\max(.05,\mathrm{range}(D))=.100$ ℓ. The observed
ranges are .01301 and .00040 ℓ or less. The 800 µs comparison
at this size also passes, with four paths and minima .30680 and
.28571 ℓ. This establishes preferential growth along a **prescribed**
plane. It cannot predict a selected path.

## Separating event speed and slip distribution

For a rectangle with low and high W and H, W₀ and W₁ change W
at low and high H. H₀ and H₁ change H at low and high W.
Both is 11 − 00. I is W₁ − W₀. All changes here are signed, in
physical units. Positive move means moving that wall pair outward.
The machine-readable contrasts include the four raw measurements
and all six changes for each available comparison.

### 8 µs ramp, nominal grid 3

| W × H (ℓ) | Point at +32 µs (µm) | Hold at 70 µm (µs) | Point (µm) | Mean (µm) | Gain (mm²) | .020 s (ℓ) | Age (ms) |
|:---|---:|---:|---:|---:|---:|---:|---:|
| 6 × 4 | 4.82673 | 30.91472 | 4.10124 | 4.36070 | 101.941 | 2.42970 | 16.8382 |
| 8 × 4 | 5.77160 | 30.16190 | 4.36499 | 4.62141 | 107.564 | 2.45227 | 12.9453 |
| 6 × 6 | 5.54910 | 29.82203 | 3.98853 | 4.24912 | 99.486 | 2.42082 | 18.8421 |
| 8 × 6 | 6.71761 | 28.95691 | 4.20470 | 4.46282 | 104.119 | 2.43894 | 15.1898 |
| 9 × 6 | 7.15650 | 28.68720 | 4.28575 | 4.54292 | 105.849 | 2.44571 | 14.0123 |
| 12 × 6 | 7.73723 | 28.37105 | 4.39631 | 4.65212 | 108.200 | 2.45506 | 12.5393 |
| 9 × 8 | 7.62252 | 28.31992 | 4.30243 | 4.55948 | 106.206 | 2.44697 | 13.7816 |
| 12 × 8 | 8.42687 | 27.89504 | 4.43159 | 4.68706 | 108.953 | 2.45778 | 12.1114 |
| 14 × 8 | 8.68480 | 27.77200 | 4.47367 | 4.72861 | 109.846 | 2.46133 | 11.6142 |

Only the first numeric column matches hold time. The others match
70 µm core slip. Point and age refer to 2.25 ℓ. The small-box
rows reproduce the reported pilot values at the quoted precision.

**Differences in point travel, µm** on the two rectangles follow.
A + sign in the match column denotes time into the hold in µs.
The other matches give core slip in µm.

| Box | Match | W₀ | W₁ | H₀ | H₁ | Both | I |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Small | +16 | .04656 | .05755 | .03120 | .04219 | .08875 | .01099 |
| | +24 | .24235 | .31086 | .18797 | .25648 | .49883 | .06851 |
| | +32 | .94487 | 1.16850 | .72237 | .94600 | 1.89087 | .22363 |
| | 55 | .09508 | .07734 | −.03876 | −.05650 | .03858 | −.01774 |
| | 65 | .20462 | .16915 | −.08644 | −.12191 | .08271 | −.03547 |
| | 70 | .26375 | .21617 | −.11272 | −.16029 | .10346 | −.04757 |
| Large | +16 | .02894 | .03969 | .02304 | .03379 | .06274 | .01075 |
| | +24 | .15542 | .21786 | .12880 | .19124 | .34666 | .06244 |
| | +32 | .58072 | .80435 | .46602 | .68965 | 1.27037 | .22363 |
| | 55 | .04005 | .04721 | .00691 | .01408 | .05413 | .00717 |
| | 65 | .08529 | .09977 | .01364 | .02812 | .11341 | .01448 |
| | 70 | .11056 | .12916 | .01668 | .03527 | .14584 | .01860 |

![Paired and joint differences at equal time and equal slip](data/walls.png)

Bars give nominal grid 3. Black ticks repeat each contrast on grid 4.
Open circles repeat the small rectangle on grid 3 with halved steps
from preparation. Scales differ between panels.

**Additional differences at 70 µm** use the same corner order.

| Box | Field | W₀ | W₁ | H₀ | H₁ | Both | I |
|:---|:---|---:|---:|---:|---:|---:|---:|
| Small | Hold (µs) | −.753 | −.865 | −1.093 | −1.205 | −1.958 | −.112 |
| | Mean (µm) | .2607 | .2137 | −.1116 | −.1586 | .1021 | −.0470 |
| | Gain (mm²) | 5.623 | 4.633 | −2.455 | −3.445 | 2.178 | −.990 |
| | .020 s (ℓ) | .02257 | .01812 | −.00887 | −.01332 | .00925 | −.00445 |
| | Age (ms) | −3.893 | −3.652 | 2.004 | 2.244 | −1.648 | .241 |
| Large | Hold (µs) | −.316 | −.425 | −.367 | −.476 | −.792 | −.109 |
| | Mean (µm) | .1092 | .1276 | .0166 | .0349 | .1441 | .0184 |
| | Gain (mm²) | 2.352 | 2.747 | .357 | .753 | 3.104 | .396 |
| | .020 s (ℓ) | .00934 | .01080 | .00126 | .00272 | .01206 | .00146 |
| | Age (ms) | −1.473 | −1.670 | −.231 | −.428 | −1.901 | −.197 |

On the small rectangle the W₀, H₀ and joint changes in travel at
70 µm are +6.43%, −2.75% and +2.52% relative to 6 × 4. Moving
either pair makes the core reach 70 µm earlier. Increasing H alone
leaves **less** travel near the front at the same core slip, even
though it leaves more travel at the same elapsed time. The diagonal
partially cancels the two effects. The interaction also matters.

All six small-rectangle point contrasts at the six requested
markers keep their signs on grids 3, 4 and halved 3. Even the
smallest ratio of minimum magnitude to twice the observed range
is 4.10 or greater. At 70 µm the smallest W₀, H₀ and joint
magnitudes are .26191, .11272 and .10139 µm against twice-ranges
.00371, .00154 and .00420 µm or less. The matched-slip pattern
extends from 2 through 2.5 ℓ and to the strip quantities.
At +16 µs five contrasts at 2.4 and all six at 2.5 ℓ remain
unresolved. All six at each of these sites are positive and pass
at +24 and +32 µs.

### What changes on the larger rectangle?

The grid-4 point travels at 70 µm in the order 00, 10, 01, 11 are
4.25190, 4.36169, 4.26809 and 4.39630 µm. For this observable
all six signs at the six markers survive the grid repeat. The
smallest magnitude exceeds twice its paired change by a factor
of at least 5.18. The two positive H effects at 70 µm are small
but resolved. Repeating the comparison at **different wall positions**
has reversed these signs. The small-box cancellation is local to
that rectangle and loading protocol.

| Larger box, 70 µm | W₀ | W₁ | H₀ | H₁ | Both | I |
|:---|---:|---:|---:|---:|---:|---:|
| Minimum point change (µm) | .109792 | .128211 | .016189 | .034609 | .144400 | .018419 |
| Twice range (µm) | .001542 | .001898 | .000974 | .001330 | .002872 | .000356 |
| Maximum point change (%) | 2.582 | 3.004 | .389 | .802 | 3.403 | |
| Maximum mean change (%) | 2.407 | 2.803 | .365 | .751 | 3.173 | |
| Maximum gain change (%) | 2.222 | 2.587 | .337 | .696 | 2.933 | |

Each percentage uses its own starting corner. Both strike-wall
changes and the joint change exceed 2% for **all three quantities**.
The mesh and step ranges within each of the eight repeated 8 µs
specimens at 70 µm are at most 1.17%. The observed wall effect
survives integration over the strip. The positive signs for the
large rectangle extend across the seven point observers from 2
to 2.5 ℓ and both strip measures at 55, 60, 65 and 70 µm and at
+24 and +32 µs. At +16 µs W₀ and H₀ at 2.4 ℓ and all six
differences at 2.5 ℓ remain unresolved.

The fixed-aspect sequence 6 × 4 → 9 × 6 → 12 × 8 changes nominal
point travel by +.18451 then +.14584 µm. Extending only W to 14 at
H = 8 adds .04209 µm, about .95% relative to 12 × 8. This last
change has one mesh and supplies no independent H comparison.
It cannot establish a remote-wall limit.

**Locations have a different answer.** Over the four sampled core
slips the largest absolute one-direction or joint changes in the
larger rectangle on either mesh are .01736 / .00122 ℓ for .002
strike / normal, and .01235 / .00134 ℓ for .020, rounded up.
Even the small rectangle stays within .035 ℓ for these positions.
This qualifies the location criterion on the tested rectangles
at matched slip. The joint changes at +32 µs reach .08803 and
.07531 ℓ in strike on the larger rectangle. At fixed time even
the front locations fail the same screen there.

For the eight repeated 8 µs specimens the minimum D over all
paths is .29465 ℓ for .002 and .27365 ℓ for .020. The largest
within-specimen spreads are .01322 and .00044 ℓ or less, so each
threshold remains .100 ℓ. Moving walls on the larger rectangle
changes D by at most .00839 and .00523 ℓ for the single and joint
moves. All five of those .002 **change signs** remain unresolved.
The preference for growth along strike survives this ambiguity.
The .020 changes are positive there. The single 14 × 8 observation
gives .32030 and .29126 ℓ, with no second mesh.

### Slow ramp and censoring

For T = 800 µs the small rectangle on grid 3 gives the following
point differences in µm. No second full rectangle is available
at this ramp. The signs are provisional, including the tiny joint
changes around 65 µm.

| Match | W₀ | W₁ | H₀ | H₁ | Both | I |
|:---|---:|---:|---:|---:|---:|---:|
| +16 | 2.4632 | 3.3281 | 2.2181 | 3.0830 | 5.5462 | .8649 |
| +24 | — | — | — | 6.2539 | — | — |
| +32 | — | — | — | — | — | — |
| 55 | .06679 | .03565 | −.07005 | −.10119 | −.03440 | −.03114 |
| 65 | .17271 | .12396 | −.12014 | −.16888 | .00383 | −.04874 |
| 70 | .22854 | .16847 | −.14769 | −.20776 | .02078 | −.06007 |

At 70 µm the diagonal is only +.53%, while the two effects
from 6 × 4 are +5.79% and −3.74%. Moving both pairs together
would miss that dependence. Every slow path reaches 70 µm before
its first forbidden wall reaction. Only 8 × 4 and 8 × 6 reach
+24 µs. Blanks mean an unavailable corner. The terminal checks
are documented in the verification record.

## Work during the hold

Whole reflected specimen, J/m out of plane, nominal grid 3,
55–70 µm. Wall work is zero on these intervals. The residual is
input minus the storage changes and the two dissipations.

| T (µs) | Box | Δ bulk | Δ shear storage | Δ AT1 | Friction | Radiation | Residual |
|---:|:---|---:|---:|---:|---:|---:|---:|
| 8 | 6 × 4 | −235.245 | 76.026 | 122.547 | 13.476 | 23.196 | −2.41e−5 |
| 8 | 8 × 6 | −238.348 | 76.573 | 123.394 | 13.570 | 24.810 | −2.64e−5 |
| 8 | 12 × 8 | −242.337 | 77.563 | 124.921 | 13.743 | 26.110 | −2.92e−5 |
| 800 | 6 × 4 | −235.888 | 76.455 | 122.892 | 13.515 | 23.026 | −7.42e−5 |

The larger specimen has a different energy reservoir under the same
affine strain. These full-domain accounts cannot determine the flux
across the strip boundary. The measured local differences do not
by themselves separate physical finite-size effects from the choice
of exterior constraint.

**Next experiment.** Test an elastic exterior response against the
current affine displacement constraint at matched remote strain,
using the same prepared interior and the same 8 µs protocol.
Retain separate strike and normal expansions and compare the three
local measures over 60–70 µm. The small fixed specimen supplies
a low-cost control. The two larger-rectangle strike comparisons
are the sensitive test of whether the exterior treatment succeeds.
