# Numerical review for Stage 20C.9

[Research summary](EVIDENCE.md) · [equations and measurement](METHODS.md) ·
[replay](RUN.md) · [decisions](DECISIONS.md) · [checkpoint reviews](REVIEWS.md) ·
[recorded hashes](checksums.sha256)

## Preservation and provenance

All 114 files in the 20C.8 manifest and 98 in 20C.7 passed their
hash checks. The ordinary verifiers and the strict loaded test
passed. The original startup and temporal tests still exit with
failure separately. Eighteen startup held signs disagree on a
nearly balanced seed, with both physical KKT tests satisfied.
The old loading, original and coupled tests fail. The interval
and relaxed-scale checks pass. [Raw verifier output](data/inputs/baseline.txt)
and [the exact exit checks](baseline.sh) preserve those distinct
verdicts.

The two nominal 20C.8 grids retain a missed smooth successor
with a mixed error of 28.04 allowances. The two incoming histories
retain an error of 1.702 and their first four release estimates
differ by 6.17 ps. A correct no-switch prediction cannot certify
a smooth step. The new comparisons retain smooth spans separately.
The independent shifted input has not reversed the inference about
the bend. The conditional return to before 5.296875 µs to refine
the earlier forecast was therefore outside this experiment.
[The earlier tests](../aspect-curved-replay/EVIDENCE.md) still
limit the interpretation.

**Proposed times.** Here the unchanged 20C.8 regenerator gave
[180 nominal-32](data/inputs/python32_proposals.csv) and
[308 nominal-64](data/inputs/python64_proposals.csv) exact stage
matches, zero nonzero deltas. This is a local result. The supplied
independent rerun with Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0
failed the same exact check near 5.742806 µs on three stages per
grid, maximum absolute difference 9.07e−20 s. Those proposals
were unequal. Only the count and maximum were supplied for that
environment. On the prescribed suffix the author reported agreement.
No tolerance was added to the clock assertion.

The [earlier native search](../aspect-curved-replay/EVIDENCE.md)
is a separate test. Around 5.7374989434 µs the original free
ASPECT low minus the independent FE low was −1.6941e−21 s
on nominal 32 and −8.4703e−22 s on nominal 64. Those unequal
times remain part of the benchmark.

**Prescribed times.** The separate FE replay took each reference
end time as a request and independently recomputed the internal
clock, phase, gate, permission and histories. All 796 stages on
the two reference inputs and the shifted history were checked.
For 32 and 64 the two nominal paths also compare exact fields
to the entire recorded 20C.8 FE trajectory. The third path starts
at the archived shifted 20C.7 handoff. All 260 live rates, ages,
tractions, slips and travels differ between it and nominal 64 at
5.75 µs, as do 4,064 point-history entries. The 196 non-seed birth
times differ by approximately 7.91 fs. Neither path borrows an
internal stage, reaction or stored quantity from the other.

**Restart boundary.** The private ASPECT activation imported the
corrected 20C.7 FE state at knot 100 (5.71875 µs), reassembled
equilibrium with the incoming forces and advanced its own fields
and work ledger. The present experiment restores each native
5.75 µs checkpoint. Both [native pairs](data/inputs/restart.csv)
agree exactly with their earlier recorded data after deserialization.
The native–FE cumulative work gap at 5.75 µs is below 2.1e−14 J/m.
Uninterrupted native continuations traversed 41 and 67 pairs from
the still-pending first permission before reaching the split. They
agree with the cold states and two subsequent pairs, including
all work entries. The previous pending set was restored and used
once. Separate continuous FE replays through the same boundary
also recovered all three pairs at 5.75, both following pairs per
history and exact cumulative work. See the [split records](data/split).
These tests use the committed material state in the private
experiment. They do not enable production restart.

## Reaching the first curved station

The first non-seed station is still on the flat at |x| = 83.540 mm.
At 5.75 µs, the original 32 seed stations, eight new flat stations
and 90 bend stations on each **side** cover 83.3333, 10.4167 and
10.5218 mm respectively. The old count of 260 conceals this sampling
contrast. The first curved station is 1145 on the left and 1226 on
the right, at |s| = 94.067214 mm. A hit there has weight 0.804771 mm
but lies only 0.317214 mm past the join. The next station is at
95.341418 mm. Use the measured brackets even when the two tips
agree to many digits.

| Input and placement | Last below (µs) | First at or above (µs) | First stage | Peak bend travel at 6.40 µs / Dc |
|---|---:|---:|---|---:|
| Nominal 32, equal | 6.327477791 | 6.328125000 | end | 0.01227695405 |
| Nominal 64, nested | 6.327477791 | 6.327856917 | internal | 0.01227696803 |
| Shifted history, nested | 6.327477791 | 6.327856917 | internal | 0.01227696800 |
| Nominal 64 at 6.30, locally split | 6.327699878 | 6.327856917 | end | 0.01227695928 |

The last interval samples 0.00999897812 and 0.01000376935 Dc.
Its 0.157 ns width describes observation spacing. It is not an
integration error estimate. At the common time 6.327477791 µs
the rate difference at 1145 is 1.18e−8 m/s for coarse versus fine
and 1.08e−9 m/s for fine versus the local split. Corresponding
travel differences are 4.13e−10 and 1.21e−11 Dc. The first comparison
fails the new-section rate limit even here. At 6.40, the second
station reaches only about 0.0093824 Dc. The first crossing persists
on the same station until the next sample also crosses. The native coarse series has
95 consecutive observations above this level on both sides through
6.40. The next station marks a new position.

## Formation, release and time accuracy

The paired 3689/4086 rows resume moving near 5.869 µs. The
innermost bend station has already passed 1 µm/s by then.
At 5.869665291 µs key 1315 is already live. Its two capacities
are about 8.47e−36 and 7.91e−36 m/Pa. The two speeds are
1.037e−18 and 1.513e−18 m/s. The observed 31,044.06 Pa difference
agrees with σa times the log rate ratio within 4e−12 Pa. The
affected 170 stations above 822 Pa that instant cover only 3.864 mm
in total. Their maximum C times the force gap is 3.87e−21 m.
This local scale explains how sizeable traction errors can coexist
with very little travel. It does not excuse a failed force test.

Even from the same accepted 5.85 µs state the next split gives
a 22,647 Pa maximum at 1315. The fine/split peak speed difference
is 5.45e−6 m/s and their maximum bend-entry travel difference
is 8.85e−9 Dc. A different failure occurs on smooth steps. The
coarse/fine mixed score reaches 1,082 at 1218 around 5.886853 µs,
away from a motion switch. At 6.00625 µs a new 48,178 Pa gap at
1056 is followed by smooth rate discrepancies. See the
[force decomposition](data/summary/traction.csv), [scores](data/summary/scores.csv)
and [individual failures](data/summary/failures.csv.gz).

The next permission occurs **after** the 0.01 Dc crossing.
The low/high intersection at 3365 and 4410 authorizes 1050–1055
and 1316–1321, adding only 0.109251 mm per side. On the coarse
trajectory the vetoed endpoint gives −5.4421e−4 normalized.
The low and high give +4.8732e−14 and −1.9131e−13 with both
internal minima near +3.7860e−4. Even the negative high would
pass the ordinary KKT tolerance. The strict virgin sign excludes
it. Both tied rows are retained as near-zero holds at the low.
The FE low times are 6.394733534679 µs (coarse), 6.394733763521
(fine), 6.394733764468 (shifted) and 6.394734377667 (local split).
The differences are nonmonotone. None of these 12 new stations
reaches 2.1e−10 Dc by 6.40 µs. At 6.3953125 µs the large
12,637 Pa fine/split gap is on **old** key 1058.

### A held reaction with a resolved sign

For the four rows 2746, 2755, 5020 and 5029, the first joint issue
in this part of the trajectory is a different arrest time. At
6.5921875 µs the two paths both grew in the last shared span.
Only the coarse stage is still moving. At 6.818102791 µs both
are still held, just before reactivation. The physical tolerance,
2.4e−13 in normalized units, is far smaller than either margin.

| Path at 6.818102791 µs, row 2746 | Held d | Fracture derivative | Drive | Reaction |
|---|---:|---:|---:|---:|
| Coarse internal | 0.00006184683 | 0.34075842305 | 0.34074350957 | 1.491348e−5 |
| Fine end | 0.00006186236 | 0.34077197855 | 0.34074351089 | 2.846765e−5 |
| Shifted end | 0.00006186237 | 0.34077196950 | 0.34074348909 | 2.848040e−5 |
| Local split from fine at 6.80 | 0.00006186236 | 0.34077197855 | 0.34074351089 | 2.846765e−5 |

The first two rows give |Δr|/min(r) = 0.90885, above 0.5 for
both instantaneous and full-span holds. The discrepancy in the
fracture derivative is 1.356e−5 and that in the drive 1.33e−9.
The [cell sum](balance20.py) of the drive closes the balance within
1.64e−19 on the [release window](data/balance/release.csv).
The different release appears as actual and net motion at
6.81875 µs on the coarse grid, then as motion by 6.819286165 µs
on the finer one. Halving the local intervals only *after* arrest
changes the fine reaction at the shared time by under 2e−15.
The resulting 128 comparisons in 6.80–6.85 have no motion mismatch,
a maximum force gap 0.00539 Pa, original score 0.1234 and maximum
held ratio 1.89e−8. A small local error after arrest can preserve
an earlier error in the obstacle.

[Replaying 6.55–6.60](data/balance/arrest.csv) from exactly the fine
incoming state isolates placement. The last positive increment of
row 2746 occurs at 6.592187500 on equal clocks and 6.591919417 on
the fine ones. The first holds are observed at 6.593102791 and
6.592187500. Their respective frozen d values are 6.184682795e−5
and 6.186236022e−5. Changing the coarse history to the fine one
at the same equal step placement changes the former by 9.66e−14.
The next split shares the last moving observation with the fine
grid and yields 6.186236022e−5. The [half-offset check](data/balance/offset.csv)
gives 6.186114049e−5 and first records the hold at 6.592254521.
The offset changes d by 1.22e−9, compared with just 7.29e−17
for the nested split. The offset and fine paths have only the
6.60 endpoint in common. The original speed score of 0.357 there
cannot certify this interval. In fact, a split with 128 shared
times gives a maximum rate score of 1.639, still a failure.

## Independent native permission

The fixed replay had to check the negative side of its bracket.
At the prescribed 6.394733534678616 µs low on coarse clocks it
found +4.87028e−14 and at 6.394733536241115 µs it found
−1.46083e−9. Its [independent search](data/blocks/@free-coarse/13/events.csv)
started with the same committed native state at 6.35, **omitting**
the FE low from the requested endpoints. It rejected the original
proposal, found the same low and localized a different negative
probe of −1.91257e−13 at 6.394733534678872 µs. Only the latter
high is within the general physical tolerance. Both are inadmissible
by the entry sign. All 66 accepted stage clocks match in this
control. The [restart with the unconsumed permission](data/split/coarse13-permission29/split.csv)
restored the native material state at the accepted low. The 12 new
sections have zero capacity on the low, with positive capacity
and the prescribed onset age update in the next pair.

The coarse run to 6.40 used only native accepted fields after
restoring its 5.75 checkpoint. Across 834 native stages the
maximum differences from the FE calculation on the same clocks
were 8.59e−14 m/s, 8.55e−7 Pa, 1.91e−21 m in travel and 4.86e−17
in phase. The initial non-seed cohort and all additional keys
use their own times. The two implementations can agree on these
values even when **both** comparisons across timesteps fail.

### Capacity alone would give a false front

Use the signed law at the observed age, including radiation. The
[station cuts](data/summary/profiles.csv.gz) give these nominal-64
right-side samples. The opposite side makes the same transitions.
The last column is travel from the observation origin in Dc.

| t (µs) | Key | C (m/Pa) | V (m/s) | f (MPa) | f at +1 µm/s (MPa) | ΔL/Dc |
|---:|---:|---:|---:|---:|---:|---:|
| 5.80 | 1218 | 4.60e−35 | 1.14e−18 | 2.239 | 4.500 | 2.65e−21 |
| 5.80 | 1226 | 1.10e−35 | 2.74e−19 | 2.122 | 4.500 | 6.37e−22 |
| 5.90 | 1226 | 1.74e−18 | 0.00847 | 5.279 | 4.500 | 0.0000966 |
| 6.35 | 1226 | 1.78e−16 | 0.03093 | 5.479 | 4.499 | 0.010684 |
| 6.40 | 1227 | 1.55e−16 | 0.02943 | 5.469 | 4.499 | 0.009382 |
| 6.40 | 1321 | 1.80e−31 | 2.09e−15 | 2.857 | 4.500 | 1.04e−17 |

At 5.80 the first bend station is already live with positive C.
Its traction falls 2.38 MPa short of that reference resistance.
By 5.90 both capacity and the driving displacement have grown,
and its measured traction exceeds the resistance by 0.779 MPa.
At 6.40 the second station is sliding rapidly but has not yet
accumulated 0.01 Dc. On the youngest outer sample the deficit is
still 1.64 MPa. These small rates satisfy the section identity and
the signed law. There is no failed physical solve behind the
apparent quiet region. The 1 µm/s probe is diagnostic only.

### A larger travel probe before a third formation

The second and next stations also passed 0.01 Dc. By 6.90 the
four samples per side occupy a weight of 6.895307 mm. Their outer
sample is 5.818228 mm into a 156.452936 mm bend. This is 3.719%
of the curved arclength. Its tangent is only 0.09426° and its
height 3.253 µm. All four samples still belong to the first
six-point quadrature panel. Their persistence strengthens the
evidence for entry. It gives little leverage on substantial curvature.

The first samples to pass 0.1 Dc are again 1145 and 1226.
At the common time 7.358727791 µs they have crossed on both
sides, for all three incoming histories and for the local split
from the nominal 64 state at 7.35. The preceding times below are
7.357812500, 7.358348665, 7.358348665 and 7.358570752 µs,
respectively. The series remain above for 56, 109, 109 and 215
observations through 7.40. The maximum rate error at this shared
crossing time for fine versus local split is 0.0372 original
allowances. Their maximum traction difference is 0.00163 Pa.

The next tied low at rows 3041/4734 occurs at 7.385078575 µs
on the coarse grid, 7.385078695 on the fine grid, 7.385078698
on the shifted history and 7.385078724 in the local split. The
authorized keys are 1044–1049 and 1322–1327. The added weight
per side is 0.113615 mm. All cold formation controls reproduced
the first positive pair after veto. The higher travel level
preceded this birth by more than 26 ns. The two events must
remain distinct. By 7.384375 µs fine versus the local split has
a rate score of 212 on key 1229. At 7.385669417 µs their largest
force gap is 10,073 Pa on 1319, already present in the preceding
cohort. These two grids agree on movement at all 127 shared
observations of the block. Four force errors exceed 822 Pa.

## The two closely spaced late births

The [coarse veto](data/blocks/coarse/41/attempts.csv) at 7.753125 µs
has an internal virgin minimum of +5.04804e−5. At the endpoint
3777/3998 have −5.24165e−4 and 3680/4095 have −4.56613e−5.
This trial overshoots two possible additions. At the low and high,
only 3777/3998 tie among the 5,476 tested virgin rows. Their
independently reassembled minima are +6.98955e−14 and −1.38205e−9.
The new permission adds 132 stations on each side, from |s| near
104.5 to 125.0 mm. The 264 emerging keys occupy 20.496686 mm per side.
At the first internal stage the minimum new C is 8.40e−56 m/Pa
and peak new rate 1.01e−30 m/s. The remaining virgin minima at the
two stages are +4.85860e−4 and +4.91138e−4.

The [second veto](data/blocks/coarse/43/attempts.csv) has two
negative stage minima. Rows 3680/4095 now tie among 5,110 virgin
rows. Their low and high give +2.23061e−13 and −1.89192e−9. The
resulting 24 new keys occupy 0.704513 mm per side. Using all
negative rows at the first veto would have introduced these
sections roughly 120 ns too soon. Both positive lows are within
the physical tolerance and above the reassembly spread. This is
why a physical residual check and the strict gate are both needed.

| Coarse observation per side | Additional keys | Peak V (m/s) | Peak ΔL/Dc since birth | Frictional work (J/m) |
|---|---:|---:|---:|---:|
| Cohort 4 at 7.90 µs | 132 | 0.078285 | 0.001178 | 4.308e−5 |
| Cohort 5 at 7.90 µs | 12 | 4.442e−6 | 6.648e−8 | 3.500e−11 |

Each cohort has positive motion at this time. All 132 fourth-cohort
stations exceed the resistance at 1 µm/s by 0.136–1.255 MPa. Eight
of the twelve latest stations exceed it. Neither addition yet
contributes to the measured 0.01 length. Between 7.85 and 7.90
the number of bend samples at that level jumps from 6 to 23 per
side. Their weight increases from 9.394714 to 9.609566 mm.
The last two samples bracketing the level at 7.90 yield 0.0100542
and 0.0099465 Dc. All 23 hits are on the first cohort. See the
[original fields](data/blocks/coarse/43) and
[the vetoes and cold states](data/states/coarse).

### Endpoint and spatial uncertainty

At 8.00 µs, the two nominal grids have the following measurements
on each side. The same observations are found at the reflected
stations. The increments are measured from 5.75 or the later birth.
An occupied quadrature weight and a section coordinate answer
different questions. No interpolation between the entries is used.

| Level | Last keys (− / +) | Last / next absolute s (mm) | Last / next ΔL/Dc, nominal 64 | Weight in bend per side (mm) |
|---|---|---:|---:|---:|
| 0.01 | 988 / 1383 | 108.0372 / 110.8485 | 0.0119803 / 0.0083578 | 15.573087 |
| 0.1 | 1142 / 1229 | 99.5682 / 101.5533 | 0.106245 / 0.060222 | 6.895307 |
| 1 | 1155 / 1216 | 81.2153 / 82.9197 | 1.111623 / 0.991182 | 0 |

Subtracting 93.75 mm gives a last sampled 0.01 penetration of
14.287188 mm. The next sample is 2.811318 mm further along.
Nothing in the time refinements determines the continuous crossing
between them. At the last above-level sample the guide has risen
44.23 µm in magnitude and its tangent angle is 0.50615°. The
0.1 contour is closer to the join, with a distance of 5.818228 mm
and angle 0.09426°. Even the highest travel on the new flat,
0.94699 Dc, falls short of the 1 Dc probe. Every 1 Dc hit is
inside the original seed.

Of the 15.573087 mm of occupied bend weight on the positive side,
10.521787 mm belonged to the cohort already present at 5.75 µs.
The second and third cohorts contribute all their 0.109251 and
0.113615 mm. The fourth contributes 4.828433 of its 20.496686 mm.
The fifth contributes zero. Its maximum travel is 1.80e−6 Dc,
despite a maximum signed speed of 2.78e−5 m/s. The same decomposition
holds on the negative side. This separates increasing cumulative
slip on the initial extension from sliding on sections actually
formed during the experiment.

An independent review of the two nominal grids compared all 446
common times in 7.65–8.00 µs. All three levels have identical
station membership at those times. Four observations have different
instantaneous phase movement, 43 exceed 822 Pa and all 446 fail
the original 1e−8 m/s test. Thus no tolerance on velocity has been
used to infer agreement on travel.

On the right side, the count of bend stations above 0.01 grows
from 23 at 7.90 to 70 at 7.95 to 158 at 8.00. The last 56 belong
to cohort 4. Keys 1043/1328 are the first of this cohort to reach
the level. Their fine observation bracket is (7.964977791,
7.965356917] µs. The outermost sampled hits 988/1383 first pass
in (7.986852791, 7.987231917] µs on fine clocks, and by 7.987500
on coarse. They remain above for 34 and 17 observations respectively.
The adjacent 1382/1383 weights alone give 3.539674 mm or 73.31% of
that cohort's 4.828433 mm contribution. Key 1384, just beyond the
last hit, weighs another 3.112896 mm.

The endpoint margins above and below 0.01 are 0.00198028 and
0.00164222 Dc on 1383 and 1384. The measured coarse–fine changes
are only 5.29e−9 and 3.80e−9 Dc. Key 1383 had 0.000807585 at
7.90, 0.00492263 at 7.95 and 0.01198028 Dc at 8.00 on the finer
placement. As an independent sensitivity check, discard **all**
travel before 7.90 and integrate the observed absolute endpoint
rates using [left and right rectangles](data/summary/last_100ns.csv.gz).
The coarse values are 0.01109314 and 0.01125255 Dc at 1383 versus
0.00773957 and 0.00785095 at 1384. Both sums on both nominal grids
recover 56 hits on each side of cohort 4. The sums use endpoint
samples only. They make no assumption about the exact continuous
rate between these observations.

### Step placement versus incoming state in the last block

Use the fine checkpoint at 7.95 µs three times. Give it 32 equal
steps, 64 nested steps and then 128 steps by splitting each of the
64 at its internal clock. All are full TR-BDF2 solves. Separately,
keep the coarse checkpoint and run the original 32 steps. This
isolates placement and the uncertainty carried in the checkpoint.

| 7.95–8.00 µs comparison | Common stages | Largest rate error / absolute limit | Rate failures | Peak Δf (Pa) | Force failures | Δf at 8.00 (Pa) |
|---|---:|---:|---:|---:|---:|---:|
| Different incoming states, same equal steps | 64 | 198.31 | 64 | 10.39 | 0 | 1.546 |
| Same fine parent, equal vs nested | 64 | 787.59 | 64 | 21,876.62 | 4 | 925.73 |
| Same fine parent, nested vs further split | 128 | 388.19 | 128 | 8,398.44 | 2 | 7.034 |

At the shared 7.997790291 µs observation the two placements from
the same fine state disagree by 21,877 Pa at 900. The nested and
further split disagree by 8,398 Pa at the reflected key 1471.
The original matched placement with different incoming states
has only 10.39 Pa peak difference throughout this interval.
The large late force error can therefore arise within 50 ns.
Errors in the incoming states remain detectable in the rates.
All three contrasts have exact instantaneous and net movement
agreement at every common time. Neither the quiet movement
comparison nor a force check at the endpoint predicts the
largest errors within the block.

The further split gives the same final reach and a maximum
travel discrepancy of 1.18e−14 m among all stations at shared
times. At the two bracketing keys 1383 and 1384 the endpoint
travel changes by 4.75e−9 and 3.32e−9 Dc. The first observation
at or above 0.01 on 1383 moves from 7.987231917 to 7.987074878 µs
with the same preceding 7.986852791 observation. The corresponding
first observation on 1328 moves from 7.965356917 to 7.965199878.
For scale, a rate of 1e−10 m/s maintained over the entire 50 ns
would contribute only 5e−18 m. A small difference in cumulative
travel gives no bound on the pointwise traction error.

## Two distinct clocks on nominal 64

The 6.30–6.35 native block reproduces the FE first bend crossing at
both tips. The next block includes the second permission. All
130 native stages agree with the independent FE solution on its
prescribed times, with maximum force and speed differences
4.97e−7 Pa and 3.32e−15 m/s in this block. Restart with the
[unconsumed native permission](data/split/fine13-permission58/split.csv)
reproduces all 631,046 values and their signs through the next
two pairs. No new history is borrowed from the FE solver.

When the native search omits the prescribed low, the initial dump
and 57 completed pairs agree exactly, including signs, over
11,914,128 values. The next pair has **two unequal accepted
stage times**. At this scale the spacing of adjacent binary64 times
is 8.470329472543003e−22 s. The free search selects the earlier
neighbour at both stages. Both stages of pair 59 and all later
times agree exactly. Across the 128 equal times the maximum
force difference between native paths is 2.11e−7 Pa, speed
difference 8.44e−16 m/s and joint held ratio 5.34e−15. No row
differs in instantaneous movement or net growth. The age origins
of the 12 new keys retain the small time difference.

Pair 59 starts from different low times. Restricting the test to
the 126 observations with identical parent, internal and endpoint
times gives maxima of 8.88e−8 Pa, 6.08e−17 m/s and 7.18e−16 in
the joint held ratio. This additional test leaves all 128 common
observations in the original comparison.

| Pair 58 time (s) | FE times prescribed in ASPECT | Free native search |
|---|---:|---:|
| Internal stage | 6.3947054014021987e−6 | 6.3947054014021979e−6 |
| Low endpoint | 6.3947337635212409e−6 | 6.3947337635212401e−6 |
| Negative upper probe | 6.3947337641684495e−6 | 6.3947337641684486e−6 |

The [accepted clocks](data/blocks/@free-fine/13/clocks.csv) and
[probe data](data/blocks/@free-fine/13/events.csv) distinguish
the last row from an accepted stage. Raw native low minima
+1.64306e−13 and +1.65093e−13 both pass the unchanged strict
test. The corresponding high values −6.02997e−10 and
−6.02996e−10 are inadmissible. This is a new finding on this
installation. The author's earlier 5.742806 µs case is still
reported separately.

## Changing the incoming history

Both nominal 64 and shifted paths request the same step ends
after 5.75. They have 5,768 internal and final stages apiece.
Each new permission changes three actual times, the two stages
of its low and the internal clock of the next pair. These twelve
times differ by at most 2.82 fs between the paths. Compare all
5,756 exactly shared times. Each has identical support, phase
motion and travel-level membership. For each of 396, 88 and 62
stations over the whole guide that pass the three respective
probes, the first observed crossing time also agrees exactly.

At the first bend hit on 1145, nominal travel was 0.01000376934 Dc.
Subtract nominal from shifted on the same clock. The changes were
−2.65e−11 Dc in travel, −7.25e−11 m/s in rate and −0.000498 Pa
in force. By 8.00 µs the largest variation in measured travel
among bend stations was 9.75e−10 Dc, compared with 6.29e−7 Dc
over the entire fault. The measured 15.573087 and 6.895307 mm
weights and the absence of a 1 Dc bend sample persist. The
shifted control supports this qualitative observation despite
the different states and entry times.

The later [coarse permission](data/blocks/@coarse/33/events.csv)
at 7.385078575148323 µs provides another independent search. The
two native paths to 7.40 µs agree on all 66 times in the last
block and on 7,309,406 serialized values including sign bits.
Their low (+1.02007e−13), high (−2.09982e−9), grant (12 keys)
and the resulting histories match. A [cold restart after
the low](data/split/coarse33-permission23/split.csv) reproduces
653,222 native values including the pending obligation and two
further accepted pairs. Both paths already recorded the 0.1 hit
before the new permission.

### Independent search observations

Accepted stages alone would have missed a difference at the third
formation. [The ordered probe table](data/search/search.csv)
compares native minus FE. Each search starts from that solver's
own accepted state. Count the original rejected proposal and
all low and high trials. The native endpoint times are printed
by the solver. Internal times for *unaccepted* native trials
are reconstructed from the parent and endpoint using γ.
The accepted stage times also have explicit state dumps.

| Free search | Trials | Unequal endpoint proposals | Unequal internal times | Unequal accepted times |
|---|---:|---|---|---:|
| 32, second formation | 14 | none | none | 0 of 66 |
| 64, second formation | 6 | 5 and 6, −1 increment | 5 and 6, −1 increment | 2 of 130 |
| 32, third formation | 6 | 2, 3 and 4, +1 increment | 2 and 4, +1 increment | 0 of 66 |

Each nonzero entry has magnitude 8.470329472543003e−22 s.
The third search recovers the same low and high, after the three
different proposals. In the fine second search, only trial 5 is
accepted. Its upper witness on trial 6 is rejected. All three
free ASPECT versus FE formation times agree within 1 ps. Keep
the failures of exact equality. The comparison between temporal
grids uses the separate 1 ns limit below.

For the [fixed suffix](data/search/fixed_suffix.csv) restore the
independent parents at pair 57, give the FE solver only the native
accepted endpoint times and re-solve pairs 58–65. The 16 stages
have peak discrepancies 3.255e−15 m/s and 4.882e−7 Pa, identical
motion, permission, support and joint held signs. Both solutions
satisfy the physical and half-margin checks. This recovers code
agreement on the differing clocks without asserting equality of
the localization paths.

## Regional observations

Here are both sides at 8.00 µs on the nominal 64 history, rounded
after reduction. Δd is the largest increase from the 5.75 phase
on the normal quadrature. C and f give the range over the live
sections. θ is the age at this time. The table uses the full
signed traction including radiation. The phase observation and
membership use the fixed guide.

| Side and region | Live keys | Δd | C (m/Pa) | f (MPa) | θ (s) |
|---|---:|---:|---:|---:|---:|
| − seed | 32 | 0.015424 | 1.39e−14 to 4.07e−13 | 10.353 to 23.167 | 2.26e−7 to 0.36783 |
| − new flat | 8 | 0.012165 | 4.39e−15 to 1.31e−14 | 8.264 to 10.228 | 0.38791 to 0.72238 |
| − bend | 246 | 0.004349 | 3.50e−26 to 4.06e−15 | 3.745 to 8.171 | 0.73973 to 1.00000013 |
| + seed | 32 | 0.015424 | 1.39e−14 to 4.07e−13 | 10.353 to 23.167 | 2.26e−7 to 0.36783 |
| + new flat | 8 | 0.012165 | 4.39e−15 to 1.31e−14 | 8.264 to 10.228 | 0.38791 to 0.72238 |
| + bend | 246 | 0.004349 | 3.50e−26 to 4.06e−15 | 3.745 to 8.171 | 0.73973 to 1.00000013 |

The following speeds and slips are spatial maxima at that output.
U includes prior slip. ΔU, ΔL and the integrated frictional
work begin at 5.75 or later birth. All recorded live rates on
this trajectory are positive, hence ΔU and ΔL agree to the shown
precision. The stored rates retain their signs.

| Side and region | Peak V (m/s) | U (µm) | ΔU (µm) | ΔL/Dc | Friction (J/m) |
|---|---:|---:|---:|---:|---:|
| − seed | 4.48249 | 25.1429 | 9.67437 | 9.67437 | 1.90086 |
| − new flat | 1.11151 | 0.94699 | 0.94699 | 0.94699 | 0.035172 |
| − bend | 0.61938 | 0.30147 | 0.30147 | 0.30147 | 0.008542 |
| + seed | 4.48249 | 25.1429 | 9.67437 | 9.67437 | 1.90086 |
| + new flat | 1.11151 | 0.94699 | 0.94699 | 0.94699 | 0.035172 |
| + bend | 0.61938 | 0.30147 | 0.30147 | 0.30147 | 0.008542 |

[All successive regional outputs](data/summary/regions.csv)
also include minima, coordinates, signed rates, pre-existing
travel and the resistance diagnostic. At the bend the most weakly
loaded sections are still 0.755 MPa below the 1 µm/s comparison
at this late time. [Successive lengths and positions](data/summary/levels.csv)
and [changes of the reached set](data/summary/passages.csv)
include both sides. Individual block tables contain every stage.

## Physical checks and agreement on prescribed clocks

All 21,356 continuation stage records passed the local physical
checks, including both stages after every permission. This count
includes the local repeats and three free searches. It excludes
the earlier clocks up to the split. Across these accepted stages
the largest solved and independently rebuilt phase KKT ratios
are 0.95967 and 0.95962, both below 1. The maximum material
excursion is 0.002052 against 0.43, with minimum differential
slope 4.2214e6 Pa s/m. The smallest positive C is 9.79e−59 m/Pa.
The largest section equation ratio is 2.82e−12 against 1e−11.
Reintegration from the saved values gives an absolute signed-law
residual below 5.5e−12 Pa against 1e−4 Pa.

[Near-zero held reactions](data/summary/near_held.csv) occur at
21 low endpoints, counting controls. The two tied rows at each
give 42 occurrences. The minimum solved and independently rebuilt
values divided by mass are 4.8462e−14 and 4.8549e−14. All are
positive, including those smaller than the 2.4e−13 physical
allowance. There is no denominator replacement or tolerance
added to the entry sign. Rejected high trials remain in the
[formation table](data/summary/cohorts.csv). The older unloaded
seed signs are a separate failure.

On each prescribed schedule the independent FE solver and native
ASPECT agree at every observed time. Maxima below are over the
whole matched interval, including the 50 ns blocks leading to
the two thresholds. The movement comparison tests both stage
motion and net change.

| ASPECT vs FE | Through (µs) | Stages | ΔV (m/s) | Δf (Pa) | Solved / rebuilt joint hold ratios | Force substitution, both directions |
|---|---:|---:|---:|---:|---:|---:|
| Nominal 32 | 7.40 | 2,116 | 8.59e−14 | 8.55e−7 | 0.01552 / 0.01192 | 0.001297 / 0.001298 |
| Nominal 64 | 6.40 | 1,666 | 1.37e−14 | 1.011e−5 | 0.001087 / 0.000115 | 0.000288 / 0.000288 |

All four margin ratios use the original limit 0.5. The largest
joint ratio occurs on 3041 at the third coarse permission.
Across the matched runs the maximum differences in displacement,
phase and age are below 1.42e−20 m, 8.58e−17 and 9.40e−16 s.
Pressure with the mean removed and both physical stress components
differ by less than 2.57e−7 Pa. The maximum difference in stored
energy is below 2.14e−14 J/m. Neither support nor phase motion
differs at any matched stage. The raw solved reaction sign can
differ on moving rows, up to 197 signs in one comparison. There
are zero joint held sign differences, on solved and on reassembled
rows. Keep the earlier startup failure independent of this test.

Across all paths the maximum absolute polarized identity residual
is 1.80e−11 J/m against 1e−9 J/m. The maximum raw energy remainder
is 1.35e−8 J/m on nominal 32, compared with 2.32e−9 J/m on the
nominal 64 history. Numerical work accounts for this scale.
The maximum obstacle work is below 3.32e−16 J/m. The greatest
cumulative discrepancy between the independently integrated native
ledger and the stored one is 4.71e−14 J/m. The raw remainder
is larger than the identity tolerance. The latter tests the
balance including numerical and obstacle work. See [physical
maxima](data/summary/physical.csv), [recalculation](data/recheck.txt)
and [per-stage work and signs](data/blocks).

## Computational cost and coverage

Use a single worker thread per calculation and one MPI rank per
ASPECT replay. The recorded continuation paths include all retained
trials from 5.75 µs and all short controls. A pair solves both
TR-BDF2 stages. Extra pairs include refused targets, bracket probes
and repeated veto tests. FE elapsed time includes the in-loop
equation audit. The separately listed native audit also compares
to the FE states and is additional to native elapsed time.

| Path | Accepted / solved pairs | Targets refused | Newton factors | Δt range (ns) | Elapsed (s) | Peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| FE 32 to 8.00 | 1,444 / 1,481 | 4 | 6,846 | 0.579–1.563 | 2,116 | 975 |
| FE 64 to 8.00 | 2,884 / 2,910 | 4 | 10,754 | 0.05686–0.9153 | 3,939 | 984 |
| FE shifted to 8.00 | 2,884 / 2,910 | 4 | 10,754 | 0.05686–0.9153 | 3,989 | 975 |
| FE local and crossover controls | 1,444 / 1,472 | 3 | 5,401 | 0.06909–1.563 | 1,974 | 978 |
| ASPECT 32 to 7.40 | 1,058 / 1,060 | 0 | 4,535 | 0.579–1.563 | 4,436 + 1,429 | 735 |
| ASPECT 64 to 6.40 | 833 / 834 | 0 | 3,755 | 0.06847–0.9153 | 3,458 + 1,119 | 728 |
| ASPECT free searches | 131 / 154 | 3 | 484 | 0.06847–1.563 | 465 | 736 |

The 10,678 committed pairs across 207 blocks required 10,821
solved pairs and 42,529 direct factorizations. Prescribed native
paths use the inserted lows but check their own high probes.
The three free searches each reject the unsplit target. Native
Newton corrections total 4,534, 3,755 and 484 on the last three
lines. The maximum true relative linear residual in the native
logs was 3.33e−14 against 8e−13. These direct solves use no Krylov
iterations. Costs include investigation-specific witness output.
They do not estimate production throughput.

[Costs by block](data/summary/costs.csv) are per process, using
the peak reported by that process. They do not sum to elapsed
campaign time. The two independent pre-extension FE regenerations
took 76 and 116 s. The three fixed FE runs to the split took
64, 104 and 105 s. The three repeated FE controls crossing the
split metered a further 70, 117 and 116 s through 5.75, before the
two additional pairs in each. The two uninterrupted native runs
across 5.75 used 112 pairs, 677 factors and 545 s together.
Fifteen FE veto and cold controls took 60 extra pairs, 314 factors
and 114 s. The three native restarts at later permissions took
6 pairs, 39 factors and 49 s. All are separate from the main table.
Initial deserialization, independent free-search postprocessing,
temporal comparisons, incomplete jobs, compression and review also
add overhead. [Run instructions](RUN.md) and
[the review record](REVIEWS.md) document recovery and resource limits.

The main FE histories reached 8.00 µs. After the memory check,
concurrency was capped at two and native work ended after the
first and second measured levels. We have no C++ qualification
of the last two formations or the final 8.00 µs endpoint. Neither
these runs nor the local refinements vary the bulk mesh, curvature
or station quadrature.

## Fine steps detect two brief arrests

The nominal placements recorded 310 and 318 changes of phase
motion. The shifted input also recorded 318. Four rows account
for the difference. The finer path holds and resumes once more on
each of those rows. These are already supported cells. The changes
concern the phase inequality on them, not a new entry permission.

| Rows | First extra fine hold (µs) | Last observed hold (µs) | First new growth (µs) | Fine held stages | Coarse held stages during this stop |
|---|---:|---:|---:|---:|---:|
| 3687 / 4088 | 7.584911165 | 7.585937500 | 7.586473665 | 4 | 0 |
| 3767 / 4008 | 7.762231917 | 7.762500000 | 7.763036165 | 2 | 0 |

The shifted history gives the same brackets. At 7.5859375 µs
row 3687 is growing by 1.57e−9 on coarse and held at
9.683795e−6 on fine. At 7.7625 µs the positive coarse increment
on 3767 is only 4.92e−11 and the fine increment is zero.
With no movement cutoff, these are disagreements. The direct
[cell sums for 3687/4088](data/balance/pause37.csv) and
[3767/4008](data/balance/pause41.csv) reproduce the reassembled
reactions within 1.3e−18. All held reactions in these two short
fine pauses are well above the absolute tolerance.

The [change list](data/summary/switches.csv) preserves the
observations in chronological order. Each of these four rows has
three changes on coarse and five on fine. A simple pairing by
event number would assign a stop at 7.60625 µs to one at
7.58491 and a later release at 7.66810 to one at 7.58647.
This would measure delays between **different** events. Eight
changes have no ordinal partner. For the 298 changes on the
remaining rows with corresponding movement sequences, the largest
difference in first observation is 0.9153 ns. The failed motion
comparison stands independently of those timing differences.

### Changing only the forces reverses some holds

The independent calculation from the retained fields reproduces
the failed half-margin checks at **11 shared times, 38 row-time
pairs**. Of those, six would reverse their held sign on replacing
the fine post-seed forces by coarse ones. The original margin and
the substituted margin below are from separate full drive assemblies,
with all other fine fields unchanged. The two reflected rows agree
at the precision shown.

| Time (µs) | Fine held rows | Actual | With coarse forces | Absolute change / actual |
|---|---|---:|---:|---:|
| 7.585937500 | 3687 / 4088 | 8.18624e−6 | −3.97501e−6 | 1.486 |
| 7.762500000 | 3767 / 4008 | 4.43036e−7 | −2.48469e−6 | 6.608 |
| 7.771227791 | 3684 / 4091 | 2.21213e−6 | −8.02033e−7 | 1.363 |

The first two pairs coincide with the additional pauses above.
The third pair occurs at the earlier start of a shared arrest.
The 38 row observations include 24 joint failures, 8 coarse
substitution failures and 14 fine substitution failures. A row
may fail two tests. In each case of sign reversal the coarse row
is moving. Replacing fine forces
did not change a row already held by both paths to a negative
reaction. Replacing the coarse forces with fine ones did not
produce any negative coarse holds. Both original states satisfy
their own phase tests. The [two-way test](data/reactions.csv)
is sensitive to the effect of small timing differences on the
active set. Treating only joint holds as eligible for substitution
would miss all six sign reversals.

The largest actual **joint** ratio occurs later. At 7.782165291 µs
row 3684 carries 5.82143e−7 on coarse and 2.72069e−6 on fine,
giving 3.674. Yet the two substitutions give ratios only
0.05974 and 0.01278. A check that changes the tractions alone
cannot detect all errors carried by the phase field and its
irreversible obstacle.

At that last joint failure the fine d on 3684 exceeds the coarse
value by 2.38e−9. The fracture derivative difference is +2.17410e−6
and the drive difference is +3.55541e−8 normalized. At the largest
substitution failure, 7.7625 µs on 3767, the corresponding changes
are −2.48648e−6 and −2.92952e−6. Their difference leaves the fine
hold of +4.43036e−7. Keeping its phase and displacement fixed while
substituting the coarse post-seed forces raises its drive by
2.92773e−6. This is large enough to undo the hold. These two
failures have different balances.

## Accuracy over the full ramp

The [coverage table](data/summary/coverage.csv) spans 189 block
comparisons with 16,254 pairs of exactly equal observation times,
including C++ checks and local controls. Every common observation
has the same set of occupied samples at each of the three levels
on each side. This includes the seed and the new flat. No comparison
has a support mismatch. It does not follow that the rates or the
timing of phase motion are accurate.

Of the 16,254 shared observations, 10,686 have identical parent,
internal and endpoint times. These include all 3,782 prescribed
ASPECT versus FE observations. This stricter condition holds
at 5,752 of 5,756 common observations of nominal
64 versus shifted and 830 of 831 for the two equal placements
with different incoming histories. The peak force and rate
differences in both contrasts are unchanged by this restriction.

### Incoming fields and placement

The two grids differ in both their 5.75 states and their step
placement. In a crossover control, start with the entire nominal 64
history and use the equal 32-step schedule to 6.40. Both contrasts
below have 831 common times. Independent localization displaces
three observations at the second permission. The tests of the
local stage equations and signs are the same in all cases.

| Change from 5.75 to 6.40 µs | Peak Δf (Pa) | Peak ΔV (m/s) | Max mixed score | Peak bend ΔL/Dc difference |
|---|---:|---:|---:|---:|
| Incoming 32 vs 64, both equal steps | 0.1034 | 2.72e−10 | 0.00325 | 1.51e−13 |
| Equal vs nested steps, same 64 initial fields | 48,178.36 | 6.99e−5 | 4,956.83 | 8.08e−8 |

The matched equal placement passes every rate and traction
observation in this window. With one incoming state but different
placements, 684 absolute and 666 mixed rate tests fail. The two
independent native schedules give those same counts by 6.40.
The much larger errors can develop within this observation window.
At the end of the run the crossover from 7.95, reported above,
also shows measurable inherited rate errors.

### Original temporal tests

A smooth span has no change of the phase motion mask at *any*
intervening stage on either path. Parentheses count failed smooth
observations. The applied rate allowances differ only on original
seed keys. All failures remain in [the complete observation
list](data/summary/failures.csv.gz) and [scores](data/summary/scores.csv).

| Contrast | Shared (smooth) | Δf ≥ 822 Pa | Absolute rate | Mixed rate | Tighter rate |
|---|---:|---:|---:|---:|---:|
| FE 32 vs 64, to 8.00 | 2,876 (2,772) | 100 (65) | 2,729 (2,626) | 2,619 (2,517) | 2,622 (2,520) |
| FE 64 vs shifted, to 8.00 | 5,756 (5,654) | 0 | 5,756 (5,654) | 0 | 0 |
| ASPECT 32 vs 64, to 6.40 | 831 (818) | 14 (11) | 684 (672) | 666 (655) | 669 (658) |
| FE 64 vs split, 6.30–6.40 | 255 (250) | 5 (4) | 218 (213) | 83 (79) | 83 (79) |
| FE 64 vs split, 7.35–7.40 | 127 (125) | 4 (4) | 40 (38) | 40 (38) | 40 (38) |
| FE 64 vs split, 7.95–8.00 | 128 (125) | 2 (1) | 128 (125) | 128 (125) | 128 (125) |

On nominal grids 12 coarse and 2,892 fine clocks have no exact
partner. The maximum absolute traction discrepancy is 48,178 Pa at
6.00625 µs on 1056. The largest speed discrepancy is 4.525e−4 m/s
at 7.7890625 µs on 1077, at |s| = 104.005 mm. This active bend key
has 0.010271 and 0.009818 m/s respectively. At that instant its
travel differs by only 1.59e−13 m. Since 1077 is outside the seed,
all three peak rate scores are 45,250 allowances. Ten observations
differ in instantaneous movement and six in net movement since
the last shared time. The eight joint half-margin failures include
five smooth ones. Force substitution fails at four coarse and five
fine observations, including one smooth observation in each direction.

On matched nested steps the shifted input changes the rate
by up to 3.91e−7 m/s (39.08 absolute allowances on 1185) and
the peak traction difference is 6.18 Pa. The largest mixed and
tighter scores are each 0.6954. Both pass. The worst joint and
substitution ratios are 0.04678 and 0.001738. The two histories
agree on all 318 directions of motion change. The largest first
observation delay for those changes is 1.17 fs.

The 1 ns formation and 1% established-slip checks pass on all
2,496 [transfer comparisons](data/summary/transfer.csv), counting
the original tips and all other seed samples. The largest permission
delay is 5.9101 ps on cohort 5. The largest relative slip error
is 1.32524e−4 (0.0133%) at 1155 from each second permission to
6.40 on fine versus locally split clocks. These pass results do
not resolve the four rows with unmatched phase sequences.

### Sensitivity of the travel levels

At a common time and key, divide the absolute difference in
new travel by the smaller distance of either value to the stated
level. Maximize this ratio over the bend and over all exact
common observations, without discarding values near the level.

| History contrast | 0.01 Dc | 0.1 Dc | 1 Dc |
|---|---:|---:|---:|
| Nominal 32 vs 64 | 0.14266 | 0.005531 | 3.60e−7 |
| Nominal 64 vs shifted | 0.0005833 | 0.00002329 | 1.40e−9 |

The largest fraction on the nominal pair is at 1235 at
7.88125 µs. The discrepancy is 2.002e−7 Dc and the nearest
distance to 0.01 is 1.403e−6 Dc. The largest absolute difference
in bend travel anywhere on that pair is 3.495e−7 Dc on 1229
at 7.584375. For the shifted input it is 9.744e−10 Dc. These
are [observed sensitivities](data/summary/agreement.csv).
Neither the ratios nor the sampling brackets give a bound on a
common integration error or a spatial discretization error.
The evidence supports measured entry at this resolution and
does not determine a continuum front speed.
