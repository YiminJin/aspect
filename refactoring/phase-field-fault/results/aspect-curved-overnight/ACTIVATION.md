# Activation, stopping and what a retry buys

All clocks here are physical. The original pending test ends at
5.745437077642 µs after 7.8125 ns. The free tests run from 5.71875
to 5.75 µs. Pending permission and a new search from the free state
are different initial value problems. Tables use the phase row reaction
divided by its mass and the dimensionless phase increment. The
numerical method, kinetic law, original phase obstacles and gates
are given in the method record.

## The two disputed spans

At pending step 47 the interval ending at the internal stage runs
from 5.742919377446337 to 5.742923846642181 µs. The candidate gains
8.98807×10⁻³⁷ on 3689 while the reference has already stopped at
the latter clock. On a continuous fine branch through **both** clocks
the gain is 1.14127×10⁻³⁶. This is a real amplitude error with
movement on both paths. Free r8 step 104 runs from 5.7427978515625
to 5.742806789954187 µs at the internal stage. It misses the entire
2.20545×10⁻³⁶ on the continuous fine path. Its reaction is
6.83828×10⁻¹¹ against 6.59835×10⁻¹⁰. Both tips behave this way.
A positive increment establishes growth somewhere along its span.
A zero increment can conceal an earlier maximum inside the step.

Recompute the entire pair through 5.742927006840869 or
5.742813110351562 µs with a separate endpoint probe at the old
internal time. The figures below are for 3689 against the archived
aligned 256 control. The discrepancy is |ΔR| divided by the smaller
positive reaction. A dash denotes movement. Each rightmost number
uses an additional replay of the preceding pair with the same factor.

| Pieces | Pending, % | Free, % | Pending including predecessor, % | Free including predecessor, % |
|---:|---:|---:|---:|---:|
| 1 | — | 864.78 | — | 864.78 |
| 2 | 14.115 | 3.494 | 14.224 | 3.350 |
| 4 | 1.900 | 1.343 | 1.894 | 1.349 |
| 8 | 1.274 | 0.272 | 1.271 | 0.276 |

At four pieces the original **endpoint** errors fall to 0.272% and
0.038%. Without the preceding pair these two replays take 4.20
and 4.44 s, including their probes. The archive includes 4086, both
reference placements and tighter solves. This is a result about
one observation per path. It does not validate a general retry rule.

The 29 additional same-parent full-versus-halves tests include
12 unflagged probes. None has a status change seen only by the
halves. The unflagged maxima are 0.955 Pa and 2.11×10⁻¹¹ m/s or
less. Yet in the free stopping trial the full and split masks both
signal the change while only the split path records growth. A falling
positive held reaction cannot warn on a moving row. On the final
free pilot the first increment already vanishes, so a warning that
needs two positive increments across that boundary also fails.
The controller must retain earlier motion and be able to discard
the preceding interval. It keeps the separate capacity search.

## Reference timing and uncertainty

The independently placed local windows of the 512 paths have no
common endpoint in the measured region (release through stop plus
2 ps of buffer on either side). The maximum local spacings are
0.24933 ps pending and 0.24913 ps free. Each path brackets its own
overlap before combining the two placements or tips. All durations
in the following table are ps. The first column reuses 20C.5 for
pending and r8. For the two high inputs the half-ps controls are
new independent paths. The last column uses smaller uninterrupted
local steps and tenfold tighter solves. Only the middle column sets
the primary reference brackets.

| Parent | 256 placements | 512 placements | ≤0.0625 ps check |
|---|---:|---:|---:|
| Pending | 15.853–16.844 | 16.103–16.602 | 16.243–16.367 |
| r8 | 15.879–16.666 | 16.047–16.545 | 16.267–16.366 |
| 256* | 15.879–16.872 | 16.047–16.588 | 16.267–16.366 |
| Selective | 15.879–16.872 | 16.047–16.588 | 16.267–16.366 |

With the smallest spacing, the release and stop envelopes for the
two high inputs are 5.742785838–5.742785893 and
5.742802142–5.742802223 µs. The last positive increments range
from 7.36×10⁻⁴³ to 1.62×10⁻⁴⁰ across their placements. Each
reference records just the two releases and two stops in that
buffer. The spread in amplitudes is large. The ordering and
positive separation are much more stable. A reaction near or below
the nominal row tolerance cannot independently locate a switch.

### Why use a continuous branch

A difference of independently measured endpoints can be negative
when one endpoint belongs to a different integration history. Even
a positive difference can reflect changed earlier errors. For the
stop checks the same irreversible history traverses both clocks,
including all candidate boundaries under test on one grid. The
original point comparisons, including negative differences and the
unmatched counts, remain in the archive. No diagnostic path through
a candidate clock enters the reference bounds.

The 0.25 ps paths can themselves miss the last sliver. At the
aligned pending stop both finer linked branches gain 2.864×10⁻⁴¹
on the interval where the nominal reference holds. For the shifted
256* and selective controls these gains are 2.084×10⁻⁴¹ and
2.078×10⁻⁴¹. To test the pending case from a truly identical
parent, replay its single 0.24933 ps pair from
5.742922419231086 µs. One, two and four pieces each give zero.
Eight give 2.9861×10⁻⁴¹ at normal and 100-fold tighter solves.
At 16 and 32 the aligned results are 3.0576 and 3.0575×10⁻⁴¹.
Shifted 32 gives 3.0290×10⁻⁴¹. The first and eight-piece controls
take 5.87 s together, 21 factorizations. That growth is small
compared with the total phase of about 7.9×10⁻³³ but resolvable
at the stored precision. The linked and equal-parent magnitudes
need not coincide because of their different lead-in histories.

## What goes wrong in the controls

At nominal 64 on the aligned grid, four ordinary subdivisions with
the predecessor (g) or across a buffered uniform window (u) give
zero at the last span where a continuous reference grows. The
pending gain is 1.3054×10⁻⁴⁰ and the r8 gain is 2.3396×10⁻³⁸.
At r8 the two independently placed finer branches differ on this
gain by less than 7×10⁻⁴⁵. Both g and u nevertheless pass the
published force-substitution and coupled sample tests there.
Increasing g from four to eight also misses growth. Bin boundaries
and the stage within a pair matter as much as nominal resolution.

A single collective warning can use the slowing motion of the
coefficients identified on the scout pass. It moves one internal
observation, repeating the complete coupled pair. At pending 128 the first
unbounded extrapolation widened the overlap bracket to
[5.16, 26.07] ps. The
estimated horizon exceeded eleven local fine widths. Limiting
that horizon prospectively gives [14.70, 17.47] ps on this case.
On 17 of the original 18 four-piece pilots the horizon was already
inside this limit. Five repeated in-bound paths have identical key
histories. The out-of-bound repeat differs as expected.

On the selective parent with the bounded four-piece warning and
64 aligned subdivisions the first held samples look as follows.
Time is ps after 5.7428 µs. The first line illustrates a sampled
failure. Its positive increment starts at −2.14844 ps. Reference
reaction in this table is the actual stage or independent endpoint
probe. The linked gain is measured separately.

| Time, ps | R on 3689 | Reference R | Relative gap, % |
|---:|---:|---:|---:|
| 2.7161 | −4.49e−17 | 2.607e−11 | moving / held |
| 6.1559 | 4.102e−10 | 5.349e−10 | 30.39 |
| 7.9951 | 8.657e−10 | 8.629e−10 | 0.324 |
| 9.2957 | 1.105e−9 | 1.099e−9 | 0.476 |
| 11.5303 | 1.504e−9 | 1.509e−9 | 0.349 |
| 13.1104 | 1.798e−9 | 1.800e−9 | 0.124 |
| 7200 (final) | 2.0889080e−6 | 2.0889079e−6 | 0.0000053 |

The first interval gains 2.24549×10⁻³⁶ against a continuous
2.28298×10⁻³⁶. It captures movement, underestimating it by 1.64%.
At the same clock the reverse fixed-field substitution consumes
1.160 times the held reaction. The full solve evaluates the current
implicit signed resistance at **each** stage. It has no actual
force lag. Holding the other fields fixed while changing forces is
a sensitive perturbation of a small reaction. It answers a different
question from a complete coupled solve through that clock.

On the same input the 32 two-piece alternative underestimates the
last increment by 4.73%. With 64 two-piece subdivisions the deficit
drops to 1.78%. At 128 four-piece subdivisions it is 1.62% over
a shorter span. A quadratic maximum sampled at 9/8 of the estimated
remaining time has a fractional height error of 1/64. This suggests
why the **relative** error in the last increment can persist as its
absolute size shrinks. Agreement of the sign, ordering and subsequent
holds does not establish convergence of that relative error.

## Cost at the observed accuracy

One numerical thread, independent Python FE with UMFPACK. Wall time
includes observers, retries and block writes. Extra attempts include
the independent entry search where applicable. Peak RSS in MiB can
include an earlier test on the same worker. Work, losses and variation
are reported in the path and review tables. The numerical contribution
here is signed, with the convention in the method record.

| Parent and rule | Accepted | Extra | Factors | Wall s | Audit s | MiB | Numerical J/m |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pending old 64 | 69 | 5 | 454 | 79.8 | 19 | 1026 | −1.7e−12 |
| Pending group 64 × 4 | 81 | 12 | 537 | 92.9 | 22 | 961 | −1.7e−12 |
| Pending uniform 64 × 4 | 85 | 12 | 554 | 93.0 | 22 | 981 | −1.7e−12 |
| Pending warning 32 × 2 | 38 | 9 | 300 | 51.0 | 11 | 964 | 1.0e−14 |
| Pending warning 64 × 4 | 81 | 12 | 537 | 95.7 | 22 | 1012 | −1.7e−12 |
| Pending aligned 512 | 663 | 0 | 2349 | 559.2 | 178 | 988 | −2.2e−12 |
| r8 old 64 | 136 | 12 | 568 | 122.9 | 36 | 1026 | 1.0e−11 |
| r8 group 64 × 4 | 155 | 28 | 678 | 144.8 | 40 | 977 | 9.7e−12 |
| r8 uniform 64 × 4 | 162 | 28 | 697 | 149.0 | 41 | 981 | 9.7e−12 |
| r8 warning 32 × 2 | 80 | 27 | 468 | 89.7 | 22 | 984 | 3.6e−11 |
| r8 warning 64 × 4 | 154 | 28 | 674 | 142.7 | 40 | 1012 | 9.7e−12 |
| r8 aligned 512 incl. recovery | 1268 | 26 | 3937 | 1000.2 | 338 | 994 | 8.4e−13 |
| Selective old 64 | 136 | 12 | 568 | 119.6 | 34 | 991 | 1.0e−11 |
| Selective warning 32 × 2 | 80 | 27 | 468 | 88.4 | 21 | 987 | 3.6e−11 |
| Selective warning 32 × 4 | 90 | 27 | 498 | 95.1 | 23 | 983 | 3.6e−11 |
| Selective warning 64 × 4 | 154 | 29 | 676 | 143.1 | 40 | 1112 | 9.7e−12 |
| Selective warning 128 × 4 | 286 | 31 | 1148 | 247.5 | 73 | 1112 | 3.0e−12 |
| Selective aligned 512 | 1268 | 5 | 3836 | 877.9 | 294 | 998 | 8.4e−13 |

Pending and selective free physical losses are respectively 0.042672
and 0.170602 J/m to six decimals. The r8 buffered uniform retry
costs more than the warning at equal nominal resolution and loses
growth on both tips. Its near equality of final energy with the
warning does not defend the missed interval. A uniform window also
has a valuable role as a timing reference. The fine references give
much narrower timing bounds for the additional cost.

## Verdicts at matched accuracy

The common comparison set has 24 entries. Use 64 aligned, 64 at
offset 0.41 and 128 aligned, each with four pieces on all four
parents, against two independently integrated references.

| Test over the continuation | Largest measured difference | Comparison |
|---|---:|---:|
| Origin | 5.80e−18 s | <1e−9 s |
| All-key force / all-key peak | 16.921 / 3.637 Pa | <822 Pa |
| All-key speed / all-key peak | 2.08e−10 / 1.32e−10 m/s | <1e−8 m/s |
| Newborn speed | 7.50e−34 m/s | <1e−8 m/s |
| Established slip, either interval | 2.26e−9 relative | <0.01 |
| Other nearby held reactions | 2.41e−6 relative | <0.5 |
| Distant held reactions | 0.09051 relative upper bound | <0.5 |
| Fully post-stop reaction | 0.30387 relative | <0.5 |
| Age | 7.88e−12 s | diagnostic |
| Slip and travel | 1.39e−17 m | diagnostic |
| Phase | 6.82e−14 | diagnostic |
| External work | 1.67e−11 J/m | diagnostic |
| Friction and radiation | 1.99e−12 and 1.31e−11 J/m | diagnostic |

The original substitution and the sampled coupled test each pass
**4 of 24**, on different subsets. Both pass pending 128. Only
the substitution passes pending 64 at 0.41. Only the coupled
test passes pending 64 aligned. Neither passes on the free cases
in this set. The interval assessment passes **24 of 24** on the
short paths at each rate scale. The full loading qualification
fails independently at every rate scale.

These 24 comparisons contain 17,168 measurements of the four
tip rows. All 40 fixed-field exceptions occur when substituting
candidate newborn forces into reference fields. The largest effect
is +3.9953×10⁻¹² on a held +2.4111×10⁻¹² at 5.742922579187112 µs
on 3689, pending aligned 64 against shifted 512. This exceeds
the absolute half-margin test even though this particular change
increases the reaction. The largest fraction for the opposite
direction is 0.4541. The conservative bound on the remaining held
rows is 4.42×10⁻⁶. All 40 coupled exceptions are movement-status
differences on spans touching a transition. The two sets have 44
distinct records in their union. The largest ratio for an actual
pair of held reactions is 0.30387. These comparisons retain the
signed perturbations and do not change either stage equation.

The larger four-piece validation set adds the 32 grids, more 64
placements and the aligned original-parent 256 checks. It has
34 distinct trajectories against two references each. All 68
comparisons retain positive overlap, the expected sequence, a
nonzero final gain on both tips, admissible post-stop reactions and
passing interval checks. Every resolution sequence narrows the
overlap bracket and intersects the independent reference interval.
Across these 68 comparisons there are 18,592 matched candidate
stage observations. They include every internal and end stage
except the separately located low on each free pair of paths.
The two low states have their own physical checks and clock
comparisons. No missing sample is interpolated.

For the original 134 controller paths across both fine placements,
screening used 36,388 stage comparisons, with full coverage on the
primary aligned paths. The final independent observations bring
that count to 63,056. Each additional clock is the endpoint of
a fresh coupled solve from a previous reference state. Multiple
candidates can share the observation. All 156 remaining unmatched
clocks are the separate permission lows. For each of the three tests,
all 268 decisions are unchanged. The published results
above use this extended set. Archived screen results give the
counts and exceptions before adding those solves. Reference
against reference and other diagnostic cross-comparisons retain
their own measured coverage.

Across the two full 512 reference placements the force differences
are 0.554 Pa pending, 0.745 Pa on r8 and at most 1.129 Pa on the
high inputs at their compared clocks. Speed differs by at most
3.08×10⁻¹⁴ m/s. The 750 same-parent tighter stage repetitions
show zero movement changes. The maximum differences in phase,
increment and reaction on the tips are 1.08×10⁻⁴⁴, 7.21×10⁻⁴⁵ and
1.89×10⁻¹³. Tightening cannot remove the uncertainty due to where
a time grid samples the maximum.

### A cheaper rule and a change of decision

On the two original inputs and the four historic placements at 32
and 64, every rule has 32 comparisons (two reference paths for
each candidate). Passing counts expose both directions of the
change in verdict. All use the absolute speed test.

| Rule | Original stress test | Sampled coupled | Matched spans | Missed a positive gain |
|---|---:|---:|---:|---:|
| Published | 2 | 2 | 10 | 20 |
| Ordinary group × 4 | 18 | 14 | 20 | 12 |
| Buffered uniform × 4 | 18 | 14 | 20 | 12 |
| Bounded warning × 4 | 8 | 4 | 32 | 0 |

In the initial matrix there are 136 last positive
spans for the four-piece rule and 128 for the two-piece rule,
counting both tips against each placement at the finest linked
resolution available. The maximum relative deficit is 2.13% with
four pieces. With two it reaches 39.28% on the pending 64 path
at 0.41. Row 4086 gains 2.80544×10⁻³⁷ against 4.62031×10⁻³⁷ on both
linked controls there. Both rules always recover positive growth
in these tests, with maximum fully post-stop reaction ratios
0.319 and 0.335. There is no prescribed relative tolerance for the
last positive increment. The measured deficit and loss of narrowing
both favor four pieces. For the larger four-piece matrix the two
published tests pass 13 and 8 of 68 respectively, compared with
68 passes on the interval check. The two-piece matrix has 6, 2
and 64 passes out of 64 respectively before checking narrowing.

The two-piece cost experiment reveals an actual change of decision.
At 0.41 on r8 the nominal 32 overlap is [6.320, 19.844] ps. At 64
it becomes [3.160, 29.584] ps. First growth is present in both
observations. The second uncertainty is **larger**. At
5.742791137695313 µs on 64 the collective secants give a horizon
of 1.49835 fine widths, just inside the limit of 1.5. This triggers
the adjustment immediately. The same calculation at that time on
either higher input gives 1.51286. Those paths take the intervening
step and trigger at the next endpoint with a horizon of about 0.45047
fine widths. This accounts for the different stopping brackets.
The fixed warning uses no speed-error scale. Changing the incoming
history can affect a discrete decision even if the reference overlap
is stable. There is no correction to the limit fitted to this case.

### Identical clocks on the late suffix

On the independently evolved high parents, a subtraction of
separate endpoint probes gives an apparent −5.076×10⁻⁴⁰ phase
change at the first full hold. In the 128*/selective comparison
the corresponding difference is −5.106×10⁻⁴⁰. At the same clocks
the two actual sampled states have positive reactions.
To isolate the source, restore the selective state at the final
common endpoint before the last moving pair. Carry that one
history without interruption on the exact remaining grids of
128*, 256* and selective, including the original internal stages.
These are diagnostics after the independent comparisons. No
interpolated state enters a solve.

On every grid the first increment is positive at both tips and
all 69 remaining increments vanish through 5.75 µs. The self-replay
reproduces the stored forces, rates and increments. Against 256*
the maximum held reaction gap falls to 9.33×10⁻⁶ relative.
Over this same-grid suffix the maximum force gap is 0.07537 Pa
and the maximum speed gap is 4.3762×10⁻⁹ m/s. Against 128* they
are 0.07338 Pa and 1.8011×10⁻⁸ m/s. The three 35-pair replays
take 104 s and 609 factorizations. The negative subtraction was
a difference between diagnostics with different time histories.
There is no observed negative accepted increment.

## An individual stopping bracket can widen

In the previous comparison the uncertainty is the width of the
**duration of simultaneous movement**. Also inspect each transition
separately. At offset 0.41 the pending four-piece rule loses strict
narrowing of the stop bracket from 32 to 64. This is the only such
four-piece sequence in the original matrix. Repeat this placement
at 128 and 256 with the rule fixed. These two paths are supplementary
and do not enter the original 68 comparisons.

| Nominal pieces | Release width, ps | Stop width, ps | Overlap, ps | Predicted time remaining, ps | Last gain on 3689 | First R | Attempts / factors | Wall s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 2.235 | 4.117 | 13.024–19.376 | 2.144 | 5.507e−37 | 1.605e−10 | 61 / 356 | 62 |
| 64 | 0.790 | 4.999 | 13.351–19.140 | 2.603 | 8.117e−37 | 2.103e−10 | 101 / 567 | 98 |
| 128 | 0.395 | 1.770 | 15.259–17.424 | 0.922 | 1.020e−37 | 4.584e−11 | 161 / 897 | 151 |
| 256 | 0.198 | 1.074 | 15.736–17.007 | 0.559 | 3.755e−38 | 2.061e−11 | 293 / 1486 | 241 |

The warning fires from 5.742920293 µs on 32 and from
5.742919835 µs on 64. The latter clock is about 0.458 ps
**earlier**. The remaining time changes from 0.562 to 1.365
of the applicable fine spacing. The adjusted pair lasts
$9\tau/(8\gamma)$, so it is longer on the finer grid. These
pairs supply the last positive internal sample and the first
hold. This explains the width change without invoking force lag.
The release width decreases enough to offset that change for the
overlap. Both individual event intervals intersect their reference
bounds. Monotonic contraction of the duration alone cannot certify
monotonic contraction of the stopping time.

On actual continuous reference branches through these times the
128 and 256 gains on 3689 are 1.03659×10⁻³⁷ and 3.81542×10⁻³⁸.
At both placements the candidate deficits on the two tips are
at most 1.622% and 1.585%, respectively. The late refinements
restore a decreasing trend. The test requiring *every* individual
bracket to narrow still fails. For the two-piece alternative the
stop width increases on four sequences, r8 at 0.23 and 0.41 and
both refined free inputs at 0.41. The simultaneous interval
widens on just one of those sequences.

The additional paths use 294 and 552 actual candidate stages
against **each** fine placement. The maximum force gap decreases
from 6.687 to 2.482 Pa and the speed gap from 4.89×10⁻¹¹ to
9.82×10⁻¹² m/s. The largest fully post-stop relative reaction gap
drops from 0.1375 to 0.0444. The sampled coupled test passes at
both resolutions. The fixed-field test passes at 128 and **fails**
at 256. At 5.742922505005851 µs on 3689 the 256 increment is
positive inside the stop bracket. The aligned reference holds
at +6.285×10⁻¹³. Substituting the candidate forces contributes
−4.457×10⁻¹³, or 70.9% of that reaction. The shifted reference
gives 61.0%. These reactions are within ten nominal row tolerances.
The half-margin test is unchanged. Its failure at the finer
resolution is a further reason to distinguish it from an observed
loss of growth.
