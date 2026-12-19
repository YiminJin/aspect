# Verification record

## Scope and starting checks

Base 980517855dc4d6ebf6a4562b486bc079209e8318, branch
`experiment/nodal-cohesive-friction`. No tracked local change at entry.
The production code, public interfaces, plugin, histories, acceptance
limits and input decks stayed fixed. All new scripts are local experiment
tools. The test plan went into 28a0759fe and the selection into b902839c8
before running held-out cases. The implementation and exact commands
are described in the method and reproduction notes.

* Verified the previous portable manifest and evidence. The original
  20B comparison retains its 14 historical field exceptions at A352–358.
  Both new full 20B.2 comparisons pass (401 and 1,569 positive pairs).
  The separate 20B.2 strict check exits **1** on the four sign records below.
* Rechecked source, build, saved parents, windows, native replays,
  independent trajectories and both full native dumps against their
  manifests. Checked the original plugin and decks. The rebuilt unmodified
  Release binary has SHA-256 beginning `ffecbfe8ce64`, the private
  diagnostic `969f743ae7bd`. A cold Release replay of the single split
  matched the original restored 133,224 values, 685,326 accepted values,
  133,224 values apiece in high and rejected records and the entire work
  file. It reproduced the strict negative recovered low. This is the
  positive control for detecting a failure in the new audit.
* Checked all 17 native and independent parents. Walked both native
  stage payloads including every station, the v2 schedule and pending
  state. A checkpoint's next proposal and physical time differ.

| Series | Saved steps | Start (µs) | Last pre-grant (µs) | Grant (µs) | First outgoing end (µs) | Live stations |
|---|---|---:|---:|---:|---:|---:|
| A | 349–352 | 37.75000 | 37.87500 | 37.877229615 | 38.00000 | 160 → 176 |
| D | 1370–1373 | 37.84375 | 37.87500 | 37.892636103 | 37.90625 | 160 → 176 |
| A | 397–400 | 43.62500 | 43.75000 | 43.750066935 | 43.87500 | 176 → 192 |
| D | 1558–1561 | 43.68750 | 43.71875 | 43.737682662 | 43.75000 | 176 → 192 |
| D | 1306 | 35.84375 | — | — | — | 160 |

The first two grants queue columns 8 and 27 on rows 3644, 3813,
3962 and 4131. The next two queue 7 and 28 on 3635, 3822, 3953 and 4140.
Only the grant state carries permission in each four-state sequence.
The early windows end at 39.25 µs, late windows at 44 µs and quiet D at
35.96875 µs. These start positions retain one full target before the
original pre-grant state. A397 permits a change of eligibility at 43.75 µs.

## Signed row experiment

The first four numeric columns below are row 4140 on the original low,
in units of \(10^{-15}\) of normalized reaction. The new low is the
minimum over **all four evaluations and all four tied rows** in unscaled
units. Shifts are in attoseconds (\(10^{-18}\) s). The last two columns
give the most negative values among the evaluations at the bounding high
and the independently reissued high. All four minimum signs agreed at
each new bound.

| A397 grid unless marked | Native | FE | Exact | Sampled | Shift (as) | New low | Search high | Reissue |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Two throughout | 1.5392 | −0.3384 | −0.3090 | 1.5484 | −1.152 | 9.902e−14 | −2.026e−9 | −5.350e−9 |
| Eight throughout | 1.2470 | −0.6311 | −0.6016 | 1.2558 | −0.983 | 9.795e−14 | −2.692e−10 | −1.568e−9 |
| 32 on incoming interval | 1.6507 | −0.2274 | −0.1978 | 1.6595 | −1.064 | 9.789e−14 | −3.540e−10 | −1.083e−9 |
| Single split | 1.5392 | −0.3384 | −0.3090 | 1.5484 | −1.152 | 9.902e−14 | −2.026e−9 | −5.350e−9 |
| Nominal A | 45.9756 | 44.0980 | 44.1272 | 45.9845 | −0.00678 | 1.057e−13 | −1.639e−14 | −1.121e−6 |
| Nominal D1558 | 1.9873 | 0.1097 | 0.1390 | 1.9963 | −1.057 | 9.846e−14 | −1.061e−9 | −2.897e−9 |

The two-piece and single-split histories match through step 400 including
the outgoing pair. Four discrepancies represent three physical states.
The largest per-row evaluation range at an original low was
\(1.887\,10^{-15}\). Repetition changed no stored values in the original
low/high pair or in the newly solved low and reissued high. At the
original lows, recovered versus rational differed by at most
\(3.24\,10^{-17}\) and native versus sampled by \(4.69\,10^{-17}\).
The sampled versus exact difference reaches \(1.858\,10^{-15}\).
The relative sampled mass error on row 4140 is \(-1.988\,10^{-15}\).
Thus the sampled geometry accounts for the reversal at a nearly
cancelled row. The interior target puts the smallest new margin about
52 measured spreads above zero. The smallest midpoint margin was
\(4.28\,10^{-5}\). Maximum search and reissue relative widths were
\(9.81\,10^{-7}\) and \(1.00\,10^{-6}\), both below \(2\,10^{-6}\).
All tie intersections stayed unchanged. The nominal A clock moved only
one binary64 spacing. The diagnostic uses four extra pairs per entry
to repeat the original bounds and test both new bounds.

## Native tests on matched discretizations

Each row below is a separate one-rank ASPECT restart, one numerical
thread, direct UMFPACK, zero Krylov iterations. The first row is the
unchanged reproduction with a known failed recovered sign. The next
six use the private interior search. The last two use the unmodified
production search and the offline continuous partition. `N` counts
accepted steps. `R` counts repeated attempts, including the first cap
where applicable. `P` counts all midpoint/endpoint pairs. `Q` counts
extra probes beyond the initial pairs of all attempts. `C` counts
corrections and `S` direct prescribed solves. `F` counts discarded
linear directions. Elapsed and rejected times are in seconds. The
maximum field error is over \(f,\tau,T,p\) in Pa on shared stage
clocks. The last column is the largest passing condensed residual
divided by \(10^{-13}\), with limit 8.

| Grid | N | R | P | Q | C | S | F | Elapsed | Rejected | Shared stages | Max Pa | Residual |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original single split | 5 | 2 | 19 | 12 | 155 | 203 | 0 | 241.2 | 154.1 | 7 | 8.49e−6 | 5.32 |
| A two | 7 | 2 | 25 | 16 | 207 | 271 | 6 | 354.6 | 226.2 | 11 | 1.20e−5 | 7.50 |
| A eight | 25 | 2 | 44 | 17 | 322 | 402 | 19 | 550.3 | 157.9 | 47 | 8.84e−6 | 7.93 |
| A incoming 32 | 35 | 2 | 46 | 9 | 252 | 326 | 5 | 428.7 | 77.5 | 67 | 8.60e−6 | 5.33 |
| A single split | 5 | 2 | 23 | 16 | 187 | 244 | 1 | 310.9 | 219.8 | 7 | 1.18e−5 | 7.18 |
| Nominal A | 4 | 1 | 56 | 51 | 300 | 419 | 1 | 569.0 | 481.7 | 8 | 3.23e−5 | 7.82 |
| Nominal D | 11 | 1 | 24 | 12 | 182 | 245 | 8 | 336.8 | 129.8 | 19 | 8.61e−6 | 7.85 |
| A397 continuous | 39 | 2 | 46 | 5 | 271 | 371 | 13 | 515.8 | 66.0 | 75 | 9.01e−6 | 7.70 |
| A349 continuous | 71 | 2 | 79 | 6 | 642 | 769 | 5 | 1045.5 | 68.4 | 139 | 6.80e−6 | 2.49 |

In the eight prospective runs, 197 accepted pairs, 14 repeats and 132
extra probes cost 343 pair evaluations, 2,363 corrections, 3,047 direct
solves and 265 polishes. Of 4,111.5 summed attempt seconds, 2,546.7 went
to setup and 874.7 to solving. Peak process RSS was 625,572 KiB.
Launch-to-exit times, CPU and rejected seconds per attempt and totals
per ordinary, grant and outgoing step are retained. This is the cost
of replay with each indicated search. Estimator work in the independent
code is accounted for separately.

**Linear failures retained.** All 58 discarded directions are paired
with a passing recomputation. The largest failed condensed residual
was \(7.39413\,10^{-9}\) at the 38.71875 µs midpoint of A349 replay
step 402. The first failing condensed row 9905 had residual
\(-1.22694\,10^{-31}\) against \(1.25406\,10^{-34}\) after polishing.
The bordered relative residual \(3.65\,10^{-13}\) alone would have
hidden the failure. The existing phase difference coordinates gave
\(2.24081\,10^{-13}\). The endpoint also needed a retry and passed at
\(1.83404\,10^{-13}\). No acceptance threshold changed.

**Stage and history checks.** All 394 accepted stages have an independent
re-solve from their actual native parent. Of these, 373 are also common
to the freely integrated independent trajectory within four binary64
spacings. Keep the other 21 in a separate comparison group. The 212
different lower-mask entries had at most \(1.25\,10^{-27}\) motion.
Compare the ledger at each common end, aggregating intervening pieces.
The largest interval and cumulative discrepancies were \(9.48\,10^{-13}\)
and \(7.87\,10^{-13}\) J/m. Hold wall work was identically zero.
At the reissued and discarded upper probes, check the permitted
equations and the separate negative intact minimum. Their negative
rows forbid acceptance as intact states.

| Physical or matched check | Largest observed | Limit |
|---|---:|---:|
| Momentum, divergence | 9.29e−19, 2.40e−21 | 1e−13 |
| Pressure gauge (Pa) | 8.42e−10 | 1e−5 |
| Phase residual ratio, weak balance ratio | 0.947, 0.157 | 1 |
| Projection | 2.28e−13 | 5e−10 |
| Signed law (Pa) | 1.49e−7 | 1e−4 |
| Age update (s) | 1.24e−19 | 1e−13 |
| Inventory, travel, local history, slip update | 2.77e−20 | 1e−15 |
| Section equation, capacity, transfer | 3.95e−14, 7.90e−14, 8.62e−17 | 1e−11 |
| Reconstructed normalized phase row | 7.70e−15 | 1e−12 |
| Work polarization (J/m), two virtual checks | 7.68e−13, 5.59e−13, 3.18e−12 | 1e−9 |
| Age step ratio | 0.236 | 0.43 |
| Shared phase, endpoint age (s) | 4.05e−14, 1.76e−14 | 1e−7 |
| Shared displacement, slip, travel (m) | 2.99e−18 | 1e−11 |
| Shared rate (m/s) | 6.63e−12 | 1e−6 |
| Shared resistance, spring, bulk shear, pressure (Pa) | 3.23e−5, 3.23e−5, 1.66e−6, 9.02e−6 | 1 |
| Same-parent stresses and pressure (Pa) | 7.86e−6 | 1 |

Minimum capacity \(2.86\,10^{-51}\) m/Pa, slope
\(4.22\,10^6\) Pa s/m and wall margin 0.01785 were all positive.
A397 and A349 continuous replay grants occurred at 43.739210416987
and 37.893110974389 µs. Their recovered low minima were respectively
\(3.668\,10^{-16}\) and \(1.372\,10^{-15}\), strictly positive. Both
passed on these states. In particular, the A397 value lies **inside**
the measured uncertainty scale for this late row. The experiment
does not establish reliable signs for the unchanged production search.

## Two independent controls

At 43.75 µs, reconstruct \(1+p+c-M\) on ASPECT row 3635, with
penalty \(p\), combined consistency flux \(c\) and mechanical term \(M\).
The first entry in each pair names the source of the face terms.

| Faces | Mechanics | Normalized reaction |
|---|---|---:|
| Original | Original | +0.001015517011 |
| Split | Original | −0.001574243300 |
| Original | Split | +0.001015476892 |
| Split | Split | −0.001574283418 |

The face change was about 64,550 times the mechanical change in this
comparison (−0.00258976 versus −4.012e−8). This is a substitution in the archived
row equation only. Every solve included the full face operator.
The quadrature-scale sign spread is over twelve orders smaller than the
change in this proposal.

The second control fixes the grant at A351. Signed slip includes the
identical prefix from A349. Costs cover **only** the post-grant pieces
to 39.25 µs. This test cannot measure freely localized time accuracy.

| Outgoing refinement | Station 231 (nm) | Difference (%) | Pieces | Stage solves | Corrections | Wall (s) |
|---|---:|---:|---:|---:|---:|---:|
| All ×64 | 4.606715068 | 0 | 704 | 1,408 | 6,022 | 1145.01–1183.12 |
| First ×64 | 4.453410526 | −3.32785 | 74 | 148 | 721 | 92.06–156.14 |
| All ×4 | 4.601157395 | −0.12064 | 44 | 88 | 546 | 108.85 |

The earlier timing records are sampled every 25 pieces and at completion.
Use adjacent actual timer readings to bound the cutoff. Re-solving the
four and one bordering pieces exactly reproduced both saved stage fields
and supplied the missing correction counts. No timing interpolation was
used. The first-only strategy is poor at fixed physical accuracy.

## Rejection and recovery

At A397 the decision-only controller rejects 43.625–43.75 µs because
the nominal and split paths disagree on entry. It then accepts two
quarter intervals to 43.6875 µs despite a 1.866 MPa spring discrepancy.
From that changed parent the next one-, two- and four-piece tests find
43.745154517, 43.733519166 and 43.737599924 µs. They agree on permission
and differ by 11.635 and 4.081 ns successively. The accepted one misses
the reference by 1.609 ns. Separately, uniform two and four from A397
differ by 1.600 ns, then eight shifts by 5.010 ns.

At A349 **none of the entry-time differences in the decision-only
test reveal the mistake**. All paths to 37.875 µs are still intact.
The two-to-four comparison there already sees a 0.606 MPa spring and
\(4.804\,10^{-4}\) normalized row difference. From that common
four-piece parent, each subdivision of 37.875–38 µs finds precisely
37.890081690 µs, about 3.02 ns early. This is the shortest relevant
history for the failure. The continuous method rejects the preceding
interval. Even after correcting it, the two-to-four test on the next
interval differs by just one clock spacing in grant time while differing
by \(4.703\,10^{-4}\) in reaction. It rejects the trial and shortens
again. The accepted paths also need control after entry.

The continuous A397 clean replay from the saved parent, with no estimator
branches, matched all 4,443,401 stored entries in 41 records. The audit,
event and probe tables were byte-identical. It took 45 pairs,
346 corrections and 77.84 s. The rejected and discarded paths account
for 71 more pairs, 584 more corrections and 125.48 s of the controller
run. This directly tests retry without premature history publication.

## Damage, resistance and growth at common targets

The table gives peak / terminal **absolute difference from the fine
grid**. U is the fixed 15.625 ns subdivision, C the continuous controller.
Resistance spans common live stations, phase all allowed coefficients,
and reaction all interior rows in columns unformed at the window start.
The travel and age columns give maxima on common material. The last
two columns give the largest other-station error and its index after
excluding the observed station and its reflection.

| Window | Resistance (kPa) | Phase | Normalized reaction | Travel (pm) | Age (µs) | Other slip (pm) @ station | Other resistance (kPa) @ station |
|---|---:|---:|---:|---:|---:|---:|---:|
| A397 U | 25.4 / 0.367 | 5.39e−8 / 1.71e−9 | 3.41e−4 / 1.94e−6 | 0.697 / 0.192 | 0.692 / 0.108 | 0.697 @ 65 | 18.3 @ 56 |
| A397 C | 28.6 / 2.72 | 4.06e−9 / 4.06e−9 | 2.17e−4 / 6.65e−6 | 0.516 / 0.516 | 0.249 / 0.249 | 0.516 @ 229 | 28.6 @ 56 |
| A349 U | 34.8 / 0.386 | 7.18e−8 / 6.91e−8 | 4.22e−5 / 1.34e−5 | 2.31 / 1.28 | 2.08 / 1.27 | 2.31 @ 75 | 13.1 @ 73 |
| A349 C | 30.1 / 0.390 | 7.26e−8 / 7.24e−8 | 1.33e−4 / 1.39e−5 | 8.46 / 4.55 | 3.46 / 1.57 | 8.46 @ 221 | 30.1 @ 239 |
| D1370 U | 36.2 / 0.383 | 1.14e−7 / 6.87e−8 | 4.11e−4 / 1.33e−5 | 3.66 / 1.27 | 3.52 / 1.26 | 3.66 @ 229 | 21.8 @ 64 |
| D1370 C | 36.2 / 0.364 | 1.14e−7 / 5.84e−8 | 1.39e−4 / 1.13e−5 | 3.66 / 1.08 | 3.52 / 1.08 | 3.66 @ 74 | 10.1 @ 239 |
| D1558 U | 32.5 / 0.227 | 5.18e−8 / 1.41e−9 | 3.84e−4 / 1.39e−6 | 0.741 / 0.159 | 0.741 / 0.094 | 0.596 @ 65 | 20.4 @ 56 |
| D1558 C | 32.5 / 0.203 | 5.18e−8 / 1.33e−9 | 1.97e−4 / 1.31e−6 | 0.741 / 0.150 | 0.741 / 0.088 | 0.596 @ 65 | 12.9 @ 247 |
| D1306 U, C | 0.00745 / 0.00659 | 1.57e−9 / 1.57e−9 | 1.13e−10 / 1.13e−10 | 0.196 / 0.196 | 0.153 / 0.153 | 0.196 @ 223 | 0.00745 @ 72 |

These differences compare **different timesteps**. In particular
\(1.144\,10^{-7}\) at D1370 row 4294 exceeds the numerical value of
the matched-discretization phase comparison limit \(10^{-7}\).
At 38.1875 µs all six paths have zero phase and a positive reaction
on this row. At 38.21875 µs their moving coefficients are
\(5.08024,5.39816,5.39817,5.39817,5.51253,5.50849\) in units of
\(10^{-6}\), in the order nominal, U, decision, C, fine and shifted.
The normalized moving residual magnitude is below \(1.6\,10^{-15}\).
The local relative difference from fine is still about 2.1% at that
early time. At 38.25 µs all six are moving and C differs from fine
by \(6.68\,10^{-8}\). Thus the onset **amplitude** has measurable
integration error. The same row changes state within the same nominal
interval. Across U and C the largest motion on differing endpoint masks
is \(3.44\,10^{-17}\). No membership or joint passage discrepancy was
found. The midpoint mask counts compare the final substeps of the two
grids. Their midpoint times may differ, so these counts are descriptive.

Across the four event windows, the largest differences between fine and
shifted paths were 3.39 kPa in resistance, \(7.41\,10^{-9}\) in phase,
\(6.26\,10^{-5}\) in normalized reaction and \(1.75\,10^{-7}\ell\) in a
connected length. Timing agreement alone is much stronger than agreement
on every local field. Near-zero amplitudes and precise activation times
inside an output interval remain sensitive to the integration grid.

### Controller cost and retained physical work

| Window | Decisions / rejected | Deepest halving | Accepted dt range (ns) | Selected cost in pairs | Discarded pairs / corrections | Discarded s |
|---|---:|---:|---:|---:|---:|---:|
| A397 | 25 / 7 | 7 | 0.488–31.25 | 45 | 71 / 584 | 125.5 |
| A349 | 51 / 17 | 9 | 0.122–62.5 | 77 | 176 / 1,563 | 302.1 |
| D1370 | 47 / 1 | 1 | 1.958–15.625 | 100 | 69 / 736 | 146.4 |
| D1558 | 10 / 0 | 0 | 3.770–15.625 | 31 | 35 / 309 | 66.7 |
| D1306 | 4 / 0 | 0 | 15.625 | 8 | 4 / 27 | 5.8 |

A349 reached the ninth halving on its first comparison sequence.
First spring and then slip disagreement controlled those retries.
The remaining D1370 rejection was driven by slip on 39.15625–39.1875 µs.
No physical cutback or extra restart was required on any independent
accepted partition. The bounded depth leaves no further margin at A349.
The observed success is specific to this setting and these parents.

The following ledger includes only the continuous selected path. The
first two numbers of each pair of lengths correspond to thresholds
0.020 and 0.002. Left and right agree to the displayed precision.
Storage changes, frictional and radiative dissipation and signed defect
are in J/m. Read the unrounded ledger for the work identity.

| Window | Guide / ℓ | Transverse / ℓ | Δbulk | Δspring | Δfracture | Friction | Radiation | Defect |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A397 | 2.713622, 3.154669 | 1.810183, 2.137893 | −23.727209 | 6.407844 | 12.186632 | 1.382194 | 3.750539 | −2.09e−7 |
| A349 | 2.446491, 2.870794 | 1.785460, 2.136734 | −66.030130 | 20.264404 | 34.286070 | 3.796380 | 7.683278 | −1.35e−6 |
| D1370 | 2.446511, 2.870813 | 1.785478, 2.136775 | −62.107125 | 19.041501 | 32.246878 | 3.571104 | 7.247642 | −1.35e−7 |
| D1558 | 2.713646, 3.154693 | 1.810186, 2.137894 | −19.811511 | 5.345772 | 10.174597 | 1.154173 | 3.136969 | −7.22e−8 |
| D1306 | 2.284746, 2.738905 | 1.771447, 2.136775 | −4.561714 | 1.476793 | 2.376992 | 0.261295 | 0.446634 | −8.73e−9 |

The finite-step defect is external work less storage changes and the
two dissipations. The identity check uses an independent polarization,
including force and compliance changes. Over the 36 independent paths
the largest identity discrepancy is \(9.64\,10^{-13}\) J/m, the largest
phase ratio 0.958 and the largest signed-law error \(3.50\,10^{-7}\) Pa.
All 2,904 accepted steps passed physical checks. The evidence covers
542 trial branches, 278 indicator comparisons, 471 nominal observations
and 5,652 marker evaluations.
