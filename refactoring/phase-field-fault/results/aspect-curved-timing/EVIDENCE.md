# Stage 20C.5 · numerical review

All clocks are physical. Units are SI except where marked. A margin
means the original phase reaction divided by row mass. Every mention
of a factor compares positive reactions, and every fraction uses the
smaller positive reaction for the two coupled states or the receiving
margin for a signed force swap.

## What fails on the old comparisons

The 20C.4 verifier passed, its strict mode exited 1 with the same
half-margin diagnostic, and both archived pairs re-solved. The
directional screen against its designated references gives

| 64 / depth four | Joint holds | Maximum fraction on joint holds | Status differences | Failures |
|---|---:|---:|---:|---:|
| Pending e,s |108|0.206124|8|8|
| Free u,v |992|0.162056|0|0|
| Unsplit s64 against s64-4 |260|1.329707|0|4|

The eight fixed misses are one clock, two rows, two placements and
two local histories. The two shifts can return to the same dyadic
times. The split free results here use the **old** pre-entry parent.

At 5.742906026005907 µs, row 3768 starts at +2.07015e−11 on
e32-7. With the other16 newborn forces it becomes −1.88992e−12.
The second full equilibrium gives +2.07717e−11. Row 4007 follows
+2.07031e−11, −1.88833e−12, +2.07732e−11. The reverse hybrids give
+4.33631e−11 and +4.33647e−11. The forward path on 3768 has

| Change | Contribution |
|---|---:|
| New forces |−2.25915e−11|
| Remaining forces |0|
| Displacement after force |−9.8194e−16|
| Phase after displacement |+2.26626e−11|
| Other fields at fixed force |0|
| Non-additive remainder relative to one-at-a-time changes |−1.50e−19|

The remainder diagnoses interaction and is already included in the
ordered path. Pressure contributes no resolved shear. In particular,
phase compensates the adverse change. The relative section residual
rises from 1.80e−15 to 7.38e−11 and returns to 1.80e−15, against
1e−11. The hybrid law residual is 0.00870643 Pa against 1e−4 Pa.
Momentum stays near 1.65e−21, with a directly evaluated change of
6.93e−49. Subtracting the assembled loads alone loses it. The same16
comparison gives a force effect of −1.95e−18 on this row. Refining
only the last interval misses the inherited error. Neither hybrid is
an accepted history. Both real states hold.

At 5.742923846642181 µs the coarse step starts at 5.742919377446337
and ends at 5.742927006840869 µs. Its internal increment on 3689
is 8.98807e−37 with margin −8.40e−17. The cparent refined hold
is +1.23978e−10, the cref hold +1.23968e−10. Both s64-4 and
e64-4 still move on both tips. The cparent path and e64-4 then give

| Time after 5.7429 µs (ps) | Coarse R | Refined R | Max force gap (Pa) | Wall work gap since step start (J/m) |
|---:|---:|---:|---:|---:|
|23.84664|−8.40e−17|1.240e−10|20.38|−3.00e−12|
|27.00684|5.310e−10|6.404e−10|15.35|0 to recorded precision|
|31.47604|1.490e−9|1.451e−9|7.83|0 to recorded precision|
|34.63624|2.052e−9|2.034e−9|3.15|0 to recorded precision|

The next endpoint raw-defect gap is −9.64e−18 J/m. The maximum
all-row phase difference on the ten subsequent shared stages is
2.00e−19 for cparent and 3.55e−15 for cref. The separate v64/edge
comparison at 5.7429408658294985 µs has two holds, 5.70691e−10 and
3.52649e−9. The ratio is 6.18 and the normalized difference is
5.18. Agreement in sign is insufficient.

## The loading history matters

Changing integrator before entry reproduces 4526.56 Pa on 1185
and 8.77964e−4 m/s on 1160 on the first u32/tu32 endpoint at
5.71923828125 µs, then 7001.6 Pa on newborn 1153. Neither is used as
truth. The all-TR ramp reproduces both saved stages of all 100 original
steps exactly. At 5.71875 µs the fresh comparisons give

| Loading pair | Max Δf (Pa) | Max ΔV (m/s) | Max Δage (s) | Max ΔU (m) | Max Δd | Δwall work (J/m) |
|---|---:|---:|---:|---:|---:|---:|
|1 / 2|2569|3.686e−4|2.276e−5|1.087e−9|4.292e−7|−9.81e−4|
|2 / 4|621.4|9.015e−5|5.094e−6|2.630e−10|1.038e−7|−2.41e−4|
|4 / early 8|10.59|1.559e−6|2.969e−7|4.465e−12|1.824e−9|+1.45e−6|
|4 / targeted 8|153.2|2.229e−5|1.129e−6|6.484e−11|2.562e−8|−6.04e−5|
|early 8 / targeted 8|163.8|2.145e−5|1.110e−6|6.931e−11|2.744e−8|−6.18e−5|

Rate first exceeds 1e−8 m/s at original knot 30, 0.46875 µs,
on 1 / 2. At knot 49, after the loading step length increases
eightfold, 4 / targeted 8 gives 4.00e−5 m/s. At knot 85 it gives
9.82e−5 m/s. Refining the early region alone misses most of the later
error. Signed numerical loss decreases from 0.002148 to 0.0005345,
0.0001335 and 0.00003320 J/m. The last handoff gap is 2229 times
the published rate comparison. Even continuing the observed factor
of about four would take six additional halvings for the last
successive gap, with over 39,000 steps on just the final grid at
the current allocation. This is a cost estimate, not a convergence
certificate. The targeted 8 parent is conditional.

With the identical 64 / 4 free grid, 4 / targeted 8 gives 269
matched stages, Δf 153.93 Pa, ΔV 2.229e−5 m/s on 1179, newborn
35.04 Pa on 1218 and 1.54e−31 m/s. The end rate gap is still
2.083e−5 m/s. The full established-slip increment on 1217 differs
by 2.99e−6 relative, its part since permission by 4.67e−5.
The permission difference is 0.623 ps. Each independently grants
1056–1153 and 1218–1315 next to established 1154–1217.

### A real missed warning before permission

Scanning all 7,776 rows found a release on 2746, 2755, 5020 and
5029 while there are still 64 keys. The old splitting flag is
disabled before formation. Across incoming histories there are
eight differing row observations and twenty further non-tip
half-margin failures. The maximum ratio is 11.62. Starting earlier
and dividing the same two nominal intervals into 32 parts gives
these release brackets in ps after 5.730 µs.

| 1 | 2 | 4 | Early 8 | Targeted 8 |
|---|---|---|---|---|
|484.01–492.95|697.63–706.57|752.35–758.67|752.35–758.67|767.61–773.93|

All four rows switch together without recrossing. At 5.731201171875 µs
the local refinement changes rate by at most 2.47e−12 m/s on each
fixed input. Repeating from the targeted 8 handoff with 64 locally
shifted subdivisions gives 769.12–773.59 ps, the same 196 new keys,
a 1.77e−19 s permission change and ΔV ≤ 1.78e−12 m/s over 266
shared stages through 5.75 µs. This is a sensitive indicator of the
incoming state. The post-entry grouped flag alone cannot detect it.


## Release and cessation as a group

Times below are ps after 5.742 µs. Each reflected pair has identical
brackets. Counts of observed changes, the full signed exceptions
and both masks are retained. No timestamp is a solved root of an
individual coefficient.

| Parent and sampling | Release | Cessation | Within-path overlap (ps) |
|---|---:|---:|---:|
| Pending aligned or half, depth 4 |904.119–908.588|919.377–927.007|10.790–22.888|
| Pending 0.37, depth 4 |903.508–907.978|918.767–926.397|10.790–22.888|
| Pending fine |905.902–906.192|922.251–922.746|16.058–16.844|
| Pending shifted fine |906.085–906.376|922.229–922.724|15.853–16.639|
| Free aligned or half, depth 4 |782.593–791.531|791.531–806.790|0–24.197|
| Free 0.37, depth 4 |781.372–790.310|796.631–811.890|6.320–30.518|
| Free fine |785.694–785.985|801.864–802.360|15.879–16.666|
| Free shifted fine |785.672–785.878|801.757–802.253|15.879–16.581|

The aligned and shifted reference grids have zero common samples
within 5 ps of the group or through it, at either resolution.
Each finest path has 39 clear observations of simultaneous motion
more than 3 ps from either transition envelope. There is one release
of 3768/4007 and one cessation of 3689/4086, with well-separated
witnesses on both sides. No extra change or recrossing appears on
the post-entry paths or in the embedded tests.

| Envelope | Release width (ps) | Stop width (ps) | Overlap range (ps) |
|---|---:|---:|---:|
| Pending 128 |1.202|1.992|14.141–17.166|
| Pending 256 |0.474|0.517|15.853–16.844|
| Free 128 |1.882|2.056|13.782–17.720|
| Free 256 |0.313|0.603|15.879–16.666|

The pending origin is 5.73762457764165 µs. Free fine formation is
5.737498859823286 µs. Their release delays are about 5281.5 and
5287.0 ps and stop delays about 5298 and 5303 ps. These two parents
are distinct experiments. On the five same-algorithm depth-eight
replays the free release delay ranges from 5286.865 to 5287.009 ps,
despite the 2.297 ps change in permission across ramps. The full
wall-time discrepancy stays in the comparison.

### Actual decisions

The table compares each 64 / 4 path to its aligned fine reference.
The last three columns refer to the worst held force fraction, the
worst jointly held ratio outside the corresponding fine envelope and
the two-row result. Both directions of force substitution are tested.
The shifted fine references give the same pass/fail decisions.

| Parent and placement | Matched g / e | Extra probes included | Force | Coupled ratio | Failure |
|---|---:|---:|---:|---:|---|
| Pending aligned |69 / 69|73|0.951|0.206|moving vs held|
| Pending half |13 / 70|17|0.952|0.206|moving vs held|
| Pending 0.37 |15 / 15|29|0.880|0.260|moving vs held|
| Free aligned |136 / 135|135|8.71|8.65|held magnitude|
| Free half |15 / 138|14|8.71|8.65|held magnitude|
| Free 0.37 |13 / 12|23|1.01|0.147|moving vs held|

Primary aligned coverage misses only the independently searched
free low. Secondary placements are sampled more sparsely. The 12
paired tests share just six proposals and four fine histories.
For example, the free aligned held reactions at 5.742806789954187 µs
are 6.8383e−11 and 6.5974e−10. Both solve the correct inequality
and differ by far more than half the smaller margin. This failure
survives the independent shift. Earlier, at 5.742805569251063 µs,
the reserved free candidate still moves against +4.46e−10 held.

**Where the rules disagree.** Pending fine against shifted fine
matches 186 clocks including 183 probes. At 5.74292254106219 µs,
inside the independent stop envelope, one increment includes motion
and the other already holds with margin 1.4405e−12. The swap consumes
1.0033 of that margin. The maximum outside coupled ratio is 0.0103.
Free fine against shifted fine matches 273 clocks including 268 probes,
with maximum ratio 0.0291 and fraction 0.0458. Neither fine pair fails
the sampled coupled test. Maximum force gaps are 1.87 and 0.416 Pa,
falling to 0.000246 and 0.00113 Pa by the respective ends. End rate
gaps are at most 3.33e−14 m/s. The final physical loss differences
are below 1.1e−14 J/m for each loss. The intermediate shifted 128
paths still fail the outside test against 256, reaching 1.37 and
41.9. Agreement is sensitive to when the first hold is sampled.

The free depth-eight local replay passes the sampled outside test
against both fine schedules, with maximum ratio 0.0496. The signed
fraction reaches 20.7 near the switches. The pending replay fails
both tests, with outside ratio up to 10.56. Further splitting only
the pair which first holds can leave a long last moving interval.
A good estimated duration by itself does not certify the reaction.

At 30 near-zero and 42 differing tip observations, including
reflections and overlapping categories, the closest positive hold
is 2.04e−13. It is below one original tolerance. The 9 historical,
37 new transition and 50 targeted tighter pairs all retain their
masks at one tenth tolerance. Maximum change in an observed tip
reaction is 1.91e−13. Direct vs stored reaction differences in those
checks are below 9.45e−18. No individual marginal sign is promoted
to an exact event time. Of 13,012 matched tip records, the 790
exceptions include every near-zero, mismatch or failed comparison.
The other 28 exceptions all concern the earlier four rows. No
candidate non-tip mask differs from either matched reference.
The maximum non-tip force bound in that set is 2.02e−5.

## Scalar accuracy, physics and cost

Over all twelve candidate comparisons, the maximum all-key/newborn
force gaps are both 77.17 Pa on 1142. Maximum rate gaps are
1.98e−10 m/s on 1154 and 3.42e−33 m/s on 1142 respectively.
For both-stage per-key peaks the worst gaps are 3.40 Pa and
1.26e−10 m/s overall, 0.0235 Pa and 2.59e−36 m/s on new keys.
Maximum age, slip and phase gaps are 7.56e−12 s, 1.34e−17 m and
6.54e−14. Both relative established increments agree within 2.15e−9.
Origin differences on matched parents are below 5.6e−18 s.

On the free fine path the established increment is 3.39285e−10 m
and the part since permission is 1.36416e−10 m. The nearly tied
1185/1186 pair reaches 4.18826 m/s. The highest new rate is
6.14e−28 m/s on 1218 or its reflection. A change of dominant index
within the tied pair does not change any step. The excursion ceiling
at that peak is 350.53 ns. The greatest actual short-window excursion
on the free aligned candidate is 0.0002995 against 0.43.
Only entry and changes in the movement mask cause retries.

| Path | Accepted / evaluated | Factors | Elapsed s |
|---|---:|---:|---:|
| Loading 1, 2, 4 |100 / 100, 200 / 200, 400 / 400|421, 750, 1412|46.9, 85.8, 166.7|
| Loading early 8, targeted 8 |455 / 455, 639 / 639|1683, 2633|200.7, 347.1|
| Pending ordinary 64 (20C.4) |64 / 64|389|55.9|
| Pending 64 / 4 |69 / 74|454|60.8|
| Pending 128, 256 |148 / 148, 332 / 332|840, 1498|116.3, 226.2|
| Free ordinary 64 |129 / 134|477|76.3|
| Free 64 / 4 |136 / 148|568|87.2|
| Free 128, 256 |288 / 293, 636 / 641|1058, 2093|168.3, 335.1|
| Shifted free 128, 256 |292 / 297, 639 / 644|1071, 2101|169.7, 341.5|

The 68 embedded comparisons include 43 unflagged intervals. No
additional switch or endpoint mask difference was found there.
Extrapolating a declining held reaction warned on all five levels
for release on each of three paths and never warned for cessation.
Probe differences peaked at 61.1 Pa, 2.11e−11 m/s, 5.04e−14 s in
age, 9.03e−20 m in travel and 7.52e−14 J/m in wall work. Replaying
just the five discarded pending splits and seven free splits used
47 and 57 factors, 5.77 and 6.43 s. Their small endpoint errors
miss the internal and inherited failures.

Across 8,258 timed pairs, 6,290 are published within the experiments,
196 are discarded splits, 65 are proposal/search overhead and 1,707
are independent diagnostic pairs. There are 30,810 direct factors,
1,827 factor CPU seconds, 4,528 summed solver wall seconds and
1,081,520 KiB maximum recorded process RSS. These times exclude
the independent post-solve audit. The two small replay controls
add six pairs per verification. Scratch occupied about 3 GiB.
The ordinary, retries and fine paths can be compared at the scalar
limits. There is no matched cost at full qualification.

All 15,994 audited stages pass the unchanged physical gates. Maximum
KKT usage is 0.9596 of tolerance, normalized projection 2.31e−13,
momentum 2.00e−18, section residual 1.00e−14, law residual
1.82e−12 Pa, inventory 1.62e−19 m, wall mismatch 2.14e−12 J/m and
polarized identity discrepancy 5.26e−12 J/m. The smallest positive
capacity is 9.32e−65 m/Pa. Free fine wall work is 264.362631 J/m,
friction 0.04622750 J/m and radiation 0.12437394 J/m. Independent
time quadrature on eight paths differs by at most 1.60e−11 J/m
for wall work or either loss and 1.65e−17 m in travel. Signed
numerical losses in the short window fluctuate at roughly 1e−12 to
1e−11 J/m. They are comparable to quadrature and cancellation
uncertainty. They do not support an order claim.
