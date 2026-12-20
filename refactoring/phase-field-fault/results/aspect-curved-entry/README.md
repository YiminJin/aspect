# Stage 20C.2 · first material entry on a prescribed bend

**ASPECT crossed the first curved activation with equilibrium, work
and histories consistent on its own quadrature. Hold the sustained run.**
Two issues matter for that decision. The nominal local ceiling changes
the set of sections that gain history. Independently regenerating the
coordinates also fails the strict relative test for five grazing rays.
Neither failure is removed by agreement on the event time.

| Decision | Evidence | Scope |
|---|---|---|
| Static transfer | Pass on the selected Q6 × Q6 bend, Q8 × Q4 flats | Support identities, bubble, mixed support, force derivative, border, virtual work and wall projection. Relative grazing precision remains open in the moving test. |
| Material entry | Pass at fixed discrete points | All inherited histories retained, only positive outgoing sections born. Cold retry and one and two ranks agree. The physical birth set still needs time resolution. |
| Time accuracy | Timing and established slip pass. Nominal birth set fails | Largest differences to the fine grids are 0.00740 ns and 0.00521%. The 15.625 ns ceiling yields 172 births. Halving and both fine grids give 196. |
| Cost | Practical for this short reference | 561.91 s and 822 MiB for the full ASPECT prefix. Keep one return per formed section. Sustained cost is unmeasured. |

Reviewed overlay **e6d00c89ba9586dd8496ff6bd30d9f436b12a2ad**.
Review snapshot including numerical evidence and figure
**c6ae890e29613cd66da3a3a42411434473012a09**. Private Release only.
The local integration branch is `experiment/20c2-curved-entry`. The two
parents, production defaults and acceptance limits are unchanged.

~~~text
refactoring/phase-field-fault/results/aspect-curved-entry/PLAN.md
refactoring/phase-field-fault/results/aspect-curved-entry/EQUATIONS.md
refactoring/phase-field-fault/results/aspect-curved-entry/RUN.md
refactoring/phase-field-fault/results/aspect-curved-entry/verify.py
refactoring/phase-field-fault/results/aspect-curved-entry/entry.png
~~~

## What enters

Fresh 20A relaxed disk, 1 s initial age, 36 × 24 grid and fixed rising
guide with $\alpha=0.08$. The shear ramps toward 82 MPa at 8 µs.
Stop at 5.78125 µs. The first 64 live sections (1154–1217) are on
the central flat. At 5.734375 µs the minimum normalized blocked reaction
is 0.0018371. The step to 5.75 µs violates the obstacle. The ordinary
ASPECT repeat reaches the solved low at **5.737624577642 µs** (step 102).
Both tips are tied. All rays of both limiting cells were unformed.
The low grants 196 permissions and creates **zero** clocks.

| DG row | Cell | Intersecting keys, inclusive | Low reaction / mass | Live at low | Live at first midpoint, nominal / half | Moves first, nominal / half |
|---|---|---|---:|---:|---:|---|
| 3689 | (13,11) | 1056–1153 | 1.067e−13 | 0 / 98 | 86 / 98 | no / yes |
| 4007 | (13,12) | 1068–1153 | 5.120e−7 | 0 / 86 | 86 / 86 | yes / no |
| 4086 | (22,12) | 1218–1315 | 9.899e−14 | 0 / 98 | 86 / 98 | no / yes |
| 3768 | (22,11) | 1218–1303 | 5.120e−7 | 0 / 86 | 86 / 86 | yes / no |

Rows within each tip share sections. Count the union. Low reactions are
independent evaluations of the nominal ASPECT fields. The normalized row
is one plus the cell and neighbor contributions minus the drive.
For 4086 the latter two are −0.514984992306 and 0.485015007694.
Omitting the neighbors loses the event. Both traces have almost the
same neighbor load and different drives.

At the nominal first midpoint the two **opposite** rows move. At its
endpoint (5.75 µs) and the next two accepted endpoints there are 236
live sections. Each limiting cell now has mixed support with 12 unformed
rays. The shorter first midpoint moves the limiting rows and gives 260
live sections. Its opposite rows can also move at the endpoint on
already positive sections. The first loss therefore tests initially
virgin support. The outgoing pair and the separate manufactured case
test mixed support.

![Geometry and change of the active phase row on a fixed parent](entry.png)

**Figure 1.** Left, the rightmost 19 permitted normals at the right tip.
Horizontal and vertical scales differ. Pale continuations are outside
column 22. The numbered crossings have failed relative checks under
independent coordinate generation. Right, vary only the duration from
one accepted independent FE low. The two curves give the complete
midpoint reactions on opposite sides of the horizontal face. The shaded
interval separates the last sampled upper-first solution and the first
lower-first solution. Both DG rows can be balanced over a full pair.
The lines are visual guides. Recreate from the integration root.

~~~bash
python3 refactoring/phase-field-fault/results/aspect-curved-entry/figure.py
~~~

## Bracket, retries and restart

For each free search repeat the original low and high and compare the
interior low and reissued witness with ordinary ASPECT replay. Each set
of four pair comparisons reproduces 354,092 long-double values exactly.
Reconstruct every blocked reaction by independent clipping on this
rule. The original positive minima, 7.92e−16 to 1.32e−15, are below
the observed spread, at most 3.398e−15 on the two limiting rows.
Their signs alone are weak evidence. The experimental 20B.3 secant
target of 1e−13 moves the low earlier by about 1.73e−19 s. Fresh
solves give minima at least **9.8947e−14**, over 29 times this observed
spread. This is a local check, without a universal roundoff bound.

| ASPECT search | Low µs | Least negative high across both checks | Relative width | First outgoing ns | New |
|---|---:|---:|---:|---:|---:|
| Full ramp, 1 rank | 5.737624577642 | −7.640e−9 | 8.648e−7 | 12.37542 | 172 |
| Restart before entry, 2 ranks | 5.737624577642 | −7.640e−9 | 8.648e−7 | 12.37542 | 172 |
| Half from step 100 | 5.737622479180 | −4.154e−9 | 9.407e−7 | 4.56502 | 196 |
| Shifted half from step 100 | 5.737622206873 | −2.202e−9 | 9.972e−7 | 0.65904 | 196 |

Both evaluations satisfy $0\le r_{\rm low}<2\,10^{-9}$, midpoint
minimum ≥ 0.00091733, high strictly negative and width below 2e−6
of the proposal. The repeat's separate high uses 1e−6 of the remaining
loading interval. Both highs intersect the low tie set at exactly
3689 and 4086 with tolerance 1e−12. The 72 audited probe stages include
deliberate repeats and inadmissible highs. Only eligible rows must
balance on restricted solves. A negative blocked reaction rejects the
proposal.

Cold restore reproduced all 88,424 values at step 100 (5.71875 µs)
and 88,622 at step 102, including pending keys. Restoring step 102
on one rank reproduces the full pair values. Across 16 replay stages
including two ranks the masks, origins, targets, live keys and ledger
match, resistance differs by ≤2.76e−10 Pa and normalized row differences
by ≤9.92e−17. Changing normal Q6 to Q8 correctly fails layout restore.

The strongest control starts at **exactly the same native step 102**.
The partition plugin vetoes the 12.37542 ns proposal with 236 live
trial labels. Retrying at 4.56292 ns gives 260, with all 196 fresh
origins equal to the saved low. The subsequent endpoint reaches 5.75 µs.
The veto leaves no clock, history or work increment behind.

## Time refinement and spatial substitution

The preselected observable is the signed slip increment at the rightmost
initially formed flat foot, $\xi/\ell=1.326714976083$ (key 1217 on Q6).
The independent FE solver starts the temporal branches from its one
accepted 5.50 µs state. The shifted partition keeps all nominal targets
and offsets interior subdivisions by half a fine step. The spatial
controls each relax their own disk and integrate from time zero.
Every row ends at 5.78125 µs.

| Independent FE | Local ceiling ns | Low µs | Established increment nm | New | New arclength mm |
|---|---:|---:|---:|---:|---:|
| Q6 × Q6 | 15.625 | 5.737624577642 | 2.852367641 | 172 | 41.666544 |
| Half | 7.8125 | 5.737618777146 | 2.852483596 | 196 | 41.876907 |
| Quarter | 3.90625 | 5.737617331630 | 2.852513367 | 196 | 41.876907 |
| Quarter shifted | 3.90625 | 5.737617177713 | 2.852516083 | 196 | 41.876907 |
| Q6 × Q8 | 15.625 | 5.737624577642 | 2.852367641 | 172 | 41.666544 |
| Q8 × Q6 | 15.625 | 5.737624577642 | 2.852367641 | 224 | 41.666544 |

The two fine estimates differ by 0.000154 ns and 0.0000953%. The
nominal error measured against the shifted fine result is 0.007400 ns
and 0.005204%, within 1 ns and 1%. These differences include integration
error upstream of the bracket. Resolving the bracket alone would miss
that error and the outgoing change. The largest absolute slip on any
new section is below 7.58e−31 m in these local FE traces. Do not form a
percentage of this or impute a history for absent labels.

ASPECT gives 2.852367641 nm over the long window. The native half
and shifted runs change the grid only from 5.71875 µs to 5.75 µs.
On that common 31.25 ns interval the nominal, half and shifted
increments are 0.339647292, 0.339696723 and 0.339709187 nm. The
pending restart with the shortened first pair gives 0.339684224 nm.
Finite shifts of the grid before entry and changing the outgoing
duration alone both reproduce the membership change.

**Cause on this mesh.** At the same independent low, vary only the
first outgoing duration in 11 pairs. At 10 ns the upper row 4086 has
midpoint coefficient 1.875e−32 with 3768 held at +4.987e−8 normalized
reaction. At 11 ns the lower row 3768 has 2.579e−32 with 4086 held
at +3.845e−8. These strict held margins exceed the numerical scatter
by orders of magnitude. Removing resistance in that row alone would
make both reactions negative (about −0.00283 at 10 ns and −0.00311
at 11 ns). The reaction difference comes from the return on the two
different supports. The lower support is a strict subset of the upper.
The remaining twelve permissions at each end have no positive capacity
when only the smaller support moves. This explains why tiny changes in
phase matter for clocks even at negligible slip.

Changing the spatial orders independently preserves the limiting rows,
outgoing trace, established foot and total activated arclength at the
nominal ceiling. The integrated slip increment is 8.88247146e−8 m² on
all three spatial rules. The change in label count with strike order
reflects sampling density. This experiment finds **temporal sensitivity**
of membership. It provides no test of later evolution on a fully bent
patch, nor a convergence order for a different mesh.

## Static and fixed-field checks

All 13 C++ spatial cases agree with independent ray identities and
positive capacities for a single perturbation of row 3822. Both signs
of the bend were tested. For the opposite bend the cell has 168 or
224 hits. On the rising bend the Q6 hits missing from the foot column
all come from column 27. Splitting the rule and replacing the future
continuation preserves the first 1,226 Q6 sections exactly (1,592
at Q8 strike).

| Rule at cell (28,11) | Sections | Total points | Feet in column | Hits | Missed | Extra |
|---|---:|---:|---:|---:|---:|---:|
| Flat | 304 | 29,184 | 8 | 8 | 0 | 0 |
| Rising Q6 × Q6 | 2,372 | 350,904 | 156 | 162 | 12 | 6 |
| Rising Q6 × Q8 | 2,372 | 462,240 | 156 | 162 | 12 | 6 |
| Rising Q8 × Q6 | 3,104 | 462,240 | 208 | 216 | 16 | 8 |

For the compact Q2 bubble, Cartesian Q24 × Q24 integration gives
0.913285495169 at local row 3. Normal Q4 misses by 8.71392e−7.
Q6 misses by 8.44e−15 at fixed strike Q6. No signs flip and the
affine error stays below 3e−15. Degree eleven in the normal coordinate
is possible even at zero phase. Q4 agreement on affine fields alone
is insufficient. Q6 exactness does not extend to general damaged fields.

The separate manufactured pair imposes 5 and 10 MPa lifts and
non-affine displacements. These fields need no global equilibrium.
Cell (27,11) gives the intact cell (28,11) six formed rays among 162.
Of 234 provisional slots, 64 are inherited, 162 positive and new,
and eight unused. At Q8 strike the mixed count is 8 of 216.
No synthetic state is published. For six stages across the three rules,
independent differences are ≤1.44e−20 in scaled mixed rows,
2.75e−13 in normalized phase, 8.95e−8 Pa in force, 9.11e−13 relative
in capacity and 1.10e−15 J/m in either virtual work test. The last
centered differences at step 1e−5 give relative errors ≤3.52e−13
for mixed rows, 2.07e−13 for phase and 2.84e−12 for the force derivative
after eliminating the identity border. On Q6 the first reduction
from 1e−3 to 1e−4 reduces midpoint force error from 1.094e−9 to
1.095e−11.

At the Q6 endpoint, omitting $R$, clearing the formed forces in the
mixed cell or using a single tangent causes normalized errors of
2.746e−5, 1.166e−3 and 1.625e−4. The flat wall formula misses by
0.04568 Pa m². The two loading orders give wall work within
4.81e−10 J/m across strike refinement. The independent reaction check
uses equilibrated ramp states.

Two early test errors are retained. The first bubble projection missed
the horizontal normal component. The first finite difference recovered
the analytic force scale from the last perturbed denominator, introducing
a first-order error. Restoring the full gradient and retaining the
base denominator resolved them. The final flat executable matches
the merged baseline on 49 saved states through 0.75 µs, all 4,332,776
native field values, section records and work.

## Physical audit and discrepancies

The independent Python FE calculation has its own ray clipping,
tensor-product shapes, sparse equilibrium solve and search. It reuses
the earlier Cartesian mixed, SIP and signed law reference modules.
During a correction it assembles eligible cells, then reconstructs
all blocked rows at each converged stage. It solves the entire plane
without reflecting a tip or using ASPECT fields to select an event.
Its separate matched replay uses the ASPECT parent and actual duration
from step 101 on. For this comparison only, it can take the exported
unit coordinates and weights while reconstructing the topology,
metric, FE rows and returns. The independently generated coordinate
test is retained below.

There are 254 accepted ASPECT stages across seven runs including
replays, 540 independently audited FE stages across eight local windows
and 72 restricted or repeated ASPECT stages. Maxima below use absolute
values unless a bound or minimum is indicated.

| Test | ASPECT reconstructed | Independent FE windows | Limit |
|---|---:|---:|---:|
| Momentum, scaled | 6.24e−19 | 6.36e−21 | 1e−13 |
| Phase violation / physical tolerance | 0.730 | 0.553 | 1, Newton target 0.96 |
| Projected normalized phase | 1.76e−13 | 1.33e−13 | 5e−10 |
| Relative section equation on actual points | 3.08e−16 | 9.96e−15 | 1e−11 |
| Slip inventory, m | 4.30e−21 | 8.87e−20 | 1e−15 |
| Age, s | 1.09e−19 | 1.36e−20 | 1e−13 |
| Signed law, Pa | 1.80e−7 | 2.87e−7 | 1e−4 |
| Weakening measure | 0.04170 | 0.04170 | <1 |
| Excursion $h\|V_m\|/D_c$ | 0.25924 | 0.03275 | ≤0.43 |
| Wall work vs reactions, J/m | 2.07e−12 | 3.09e−13 | 1e−9 |
| Work identity error, J/m | 7.40e−12 | 9.46e−12 | 1e−9 |

The Newton mixed threshold is 2e−18. The phase threshold is
$10^{-10}\Delta x/3$ J/m. The smallest ASPECT positive capacity is
4.649e−61 m/Pa. No floor was used. The total slope stays above
4.21e6 Pa s/m. Both obstacles, wall stability, connectedness, positive
ages, signed slip, absolute travel and local variation pass. Both
losses are nonnegative. The largest native ledger error is 7.34e−12
J/m. The actual finite-step work defect reaches 3.851e−5 J/m over
the prefix. The independent polarized identity explains it to the
precision in the table. For example, from 5.71875 to 5.75 µs ASPECT
gets 264.362641673 J/m wall input, 264.192012738 storage increase,
0.046235888 friction and 0.124393021 radiation.

On matched points, the largest relative capacity difference is
6.22e−16. The normalized phase rows agree within 4.49e−15.
The largest field differences include 1.18e−4 Pa in resistance,
1.93e−4 Pa in spring traction, 2.33e−11 m/s in rate, 5.35e−20 m in
slip or travel, 1.39e−16 in phase and 8.71e−14 J/m in energy.
These pass the original field and energy limits.

**Failure under independent clipping.** Reevaluate the same ASPECT
fields at independently generated Gauss points. Among 22,096
station-stage comparisons, **78 capacity and 64 equation comparisons
exceed 1e−11**, on 32 stages including replays. Keys 1068 and 1303
fail on the smaller set. Keys 1056, 1314 and 1315 fail capacity on the
larger set, with 1314 passing the equation. The first nominal failure
is midpoint 103. At 1303, $C=3.9842\,10^{-54}$ m/Pa differs by
1.05e−64 m/Pa or 2.6362e−11 relative. The worst relative differences
are 7.6672e−11 for capacity and 3.8340e−11 for the return at 1315.
The maximum absolute capacity miss among failed rays is 7.83e−59 m/Pa.

Four first-midpoint decompositions isolate this sensitivity. At 1315
the two feet differ by 6.66e−16 in units of $\ell$. On an ideal face,
forming $1-u$ as a distance to that face in extended precision gives a
5.87e−11 effect from the foot change alone. Changing normal Q6 to Q32
at the same foot changes capacity by at most 1.18e−15 relative.
On the actual rule the point-only substitution gives 6.89e−11 and
the weight-only substitution 7.76e−12. A tiny span and a quadratic
Bernstein zero amplify the location error. This is evidence for
coordinate conditioning. It does not certify arbitrary independent
coordinate generation at the requested tolerance.

**Different event clocks.** The two free searches share 251 of 254
stage clocks under the four-ulp convention. At shared clocks the largest
resistance, spring traction and energy differences are 0.005211 Pa,
0.008569 Pa and 2.54e−11 J/m. Retain all three other comparisons
(half, both stages 103 and midpoint 104). At endpoint 103 free energy
differs by **1.48543e−9 J/m**, above 1e−9. The clock offset is
1.75336e−19 s. The intact lift alone predicts about 1.486e−9 J/m from
$|\Omega| S\dot S\,\delta t/G$. The same-parent solve at the same
time differs by 1.78e−15 J/m. All clock differences are below 1 ps.
The asynchronous energy comparison remains in the record.

## Cost and next decision

One numerical thread per rank, direct UMFPACK, zero Krylov iterations
and zero residual polishes. Times include startup and file output.
The memory column uses peak child RSS, rounded to MiB. It is not summed
over MPI ranks. Discarded attempts include partition vetoes.

| ASPECT path | Ranks | Accepted / discarded | Pairs | Corrections / direct solves | Wall s | CPU s | MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fresh nominal | 1 | 105 / 1 | 115 | 395 / 426 | 561.91 | 559.14 | 822 |
| Half | 1 | 5 / 2 | 16 | 88 / 90 | 84.43 | 83.86 | 792 |
| Shifted | 1 | 7 / 2 | 18 | 99 / 100 | 94.19 | 93.61 | 792 |
| Pending | 1 | 2 / 0 | 2 | 27 / 28 | 24.61 | 24.17 | 804 |
| Pending | 2 | 2 / 0 | 2 | 27 / 28 | 19.75 | 38.67 | 583 |
| Pending shortened | 1 | 2 / 1 | 3 | 43 / 45 | 41.40 | 40.80 | 809 |
| Before entry | 2 | 4 / 1 | 14 | 77 / 78 | 43.49 | 85.92 | 609 |

On the main run the discarded search takes 31.81 s, direct setup
193.77 s and solves 51.91 s. Search overlaps the latter totals.
Remaining wall time includes geometry and FE work, nonlinear evaluations,
publication and checkpoints. It is not separately profiled. Each solve
uses a factorization. The maximum reported true and condensed residuals
over the seven paths are 2.89e−14 and 2.56e−13. Active normal samples
grow from 6,144 to 31,008 or 34,608 per stage out of 350,904. From
step 100 to 104, 78 solves take 73.81 s in single-rank attempt timings
and 43.49 s in the two-rank job, with different checkpoint settings.
Treat this as indicative. Independent FE integration loops take 52.59 s
for the complete nominal path and 28.83, 56.20 and 63.57 s for the
three temporal branches, excluding construction and offline audits.

**Next test.** Keep direct material histories. Resolve the grazing
coordinates and repeat this small window with a common face-relative
construction checked in extended precision. Use 7.8125 ns or shorter
locally and retain shifted and finer checks of the active row and birth
set. That ceiling is a measured candidate for this interval only.
Decide on a sustained prescribed-bend test after those checks. This
experiment does not qualify steering, a controller or a smaller
material space.
