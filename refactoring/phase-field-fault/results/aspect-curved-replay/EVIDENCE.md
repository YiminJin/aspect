# Stage 20C.8 · First activation in the private ASPECT system

**Implementation.** The two coupled solvers agree on the loaded
histories through 5.75 µs. Across 630 loaded stages with identical
clocks there were zero discrepancies in support, movement, held-row
signs or signed rate direction. The maximum differences were
4.340×10⁻¹⁴ m/s and 1.078×10⁻⁵ Pa. There is one exception to a
blanket pass. The unloaded seed has indeterminate reaction signs on
nearly balanced rows. Both stages of its first quiet step fail the
strict relative margin test. Both pass the original physical checks.
The discrepancy is already present at time zero.

**Time accuracy.** Loading and its controller remain unqualified.
Both solvers reproduce the missed quiet successor and a separate
error inherited from the incoming state. The best agreement between
implementations cannot resolve the time discretization error. The
published original and coupled stage tests against the earlier fine
references still fail.

**Physical event.** From the corrected 5.71875 µs checkpoint, both
grids and both independent searches form the same 196 additional
sections at about 5.7374989434 µs. On each tip the second row
starts growing while the first is still growing. The conservative
overlap on nominal 64 is 11.44–21.35 ps. At the endpoint the peak
established rate is 4.18826 m/s, while the largest rate on new
sections is only 6.14×10⁻²⁸ m/s. This establishes first formation
and concurrent phase growth on this discrete guide. It gives no
evidence of substantial slip on the newly formed sections or of
sustained propagation.

![Release estimates and observations, inherited rate difference, tip brackets and signed rates](replay.png)

**Figure 1.** A shows the common first-growth bracket of the four
leading rows for each incoming state. B compares the two histories at
the same physical times in each solver. Lines join sampled stages.
C shows the release and cessation brackets around 5.7428 µs. Green
is the time guaranteed to lie between them on both tips. Labels
round the lower bounds down. D plots all positive signed rates at
nominal 64 on a log scale, with every third independent sample marked
within each group. The gaps between groups are left unconnected.
Regenerate from the integration root with
`python3 refactoring/phase-field-fault/results/aspect-curved-replay/figure.py`.

## What ran

The separate branch starts at 22a1241fa. The pre-comparison contract
in PLAN.md gives the equations, units and limits. The earlier 98
hashes and ordinary verifier passed. Strict loading, original and
coupled returned 1 with the expected diagnostics. Interval and
relaxed scale returned 0. The original private 20C.2 rising control
passed the manufactured action and an ordinary 15.625 ns step with
64 stations on one rank. The largest final centered-difference errors
were 3.51×10⁻¹³, 2.07×10⁻¹³ and 2.51×10⁻¹² on mixed, phase and
section outputs. Omitting the metric changed the latter by up to
2.75×10⁻⁵.

The finite seed Simulator enters `solve_coupled_fault_newton`,
`GrowingFault::advance_step` and the stationary growth solve. In the
private build only, a replay file invokes `Growth::TR::run` there.
It reuses the actual ASPECT mixed elements, geometry, material
parameters, physical permutation, DG2 surface operator, coupled
residual and linearization, FaultNewton and direct prescribed-row
solve. The fixed plane has 36 × 24 cells and rising amplitude 0.08.
The bend uses Q6 × Q6 and the flat portions Q8 × Q4. The independent
FE solver builds Cartesian operators and the corrected 20C.3
face distances separately.

The replay owns private committed StationaryGrowth storage. The
midpoint slot holds the internal TR stage g. Both g and e solve
the full coupled system against their own historical obstacles.
The implicit-age section response and derivative are in trbdf2.h.
A proposed pair, including its partial work, can be dropped intact.
Only the endpoint ledger and accepted pair advance. Prediction
uses previous fields for the activation runs only. No later
displacement, phase, support, mobility, permission, age or target
speed comes from Python. The enclosing ASPECT step remains the
ordinary short control. Scheduling the replay and serializing its
pair are private operations. The installed Simulator loop, checkpoint
formats, material laws, tolerances and default algorithms are unchanged.

### Starting fields and recovery

The 20C.7 compact parents, the retained knot-100 handoff and their
immediate predecessors were checked against accepted trial indices,
endpoints and both stored stage records. The checks reconstruct the
preceding obstacle, equations, inventory and history before export.
The interchange carries physical Q2 corrections including zero walls,
pinned Q1 pressure/G, Bernstein coefficients, live histories in cut
order and point variation. The native system infers support and bound
status. It reassembles the imported equilibrium using the **incoming**
force. The comparison removes the weighted pressure mean. Clocks,
mesh and sparse factors are binary64. Physical states and histories
use x87 extended values throughout interchange.

All 12 imported stage states were equal field for field, including the
two copies of time zero. The physical permutation covers 15,855 rows.
Cell, cut, normal index and all nine Bernstein samples were checked
on 350,904 points and 2,372 sections. The worst basis and partition
errors were 2.703×10⁻¹³ and 4.45×10⁻¹⁶. The largest relative normal
weight difference was 1.054×10⁻⁹ on short cuts. The maximum absolute
difference was 6.53×10⁻¹⁶ m. The relative capacity error at import
was 4.69×10⁻¹⁵. Old reactions divided by their phase masses differed
by at most 4.50×10⁻¹⁵. Equilibrium and prior-history checks passed.
Reaction signs near zero are retained even when the corresponding
physical fields agree.

* A veto after a complete full proposal left the parent unchanged.
  The discarded pair equalled the clean full pair. Both retries
  equalled the uncontaminated halves.
* Restart in another process after the first half reproduced the
  second half. Restart at the solved low with unconsumed permission
  reproduced the next two nominal-32 pairs, including new sections.
  All ten state comparisons had zero difference, as did the physical
  ledgers. Only x87 padding and operational counters were excluded.
* A cold rebuild with a separate import observation of fracture and
  drive reproduced two incoming states and five compact state records
  exactly. The two-stage directional check gave at most 1.51×10⁻¹⁰
  against 10⁻⁸. At ±1 m/s and excursion 0.25 the finest scalar
  difference was within 6.4×10⁻¹³ relative. Freezing age in the
  tangent gave 0.00439.
* A clean export reproduced the starting states and all three Python
  pairs of the alias and two-half successor control. The regular and
  strict loaded checks passed. Both separate negative checks failed
  as expected. Figure regeneration was byte identical.

### First failure on the relaxed seed

The first strict failure is at g = 2.2882282719800975 ns. On row
2735 both codes have nonpositive normalized reaction. No positive
relative margin exists. The first opposite sign is row 2742. The
same 18 rows have opposite signs on import, at g and at
e = 3.90625 ns. Neither code moves any phase row on that step.

At zero displacement and zero shear the drive vanishes. A separate
60-decimal-digit, three-point Gauss integration of the volume and
both SIPG traces used the exact binary seed coefficients, including
the initial relaxation. For row 2742 the normalized values are
+3.02646×10⁻¹⁶ by quadrature, +1.93345×10⁻¹⁶ in ASPECT and
−5.93675×10⁻¹⁶ in Python. Across 76 near-balanced rows the largest
defects were 1.20×10⁻¹⁶ and 2.14×10⁻¹⁵ against a 2.4×10⁻¹³ KKT
scale. Cancellation in the discrete surface variation explains the
sign sensitivity already at import. There is no evidence of a
different obstacle, missing history or a timestep-induced change.
This localized the failure sufficiently to continue the loaded
checks. No sign clipping or threshold change was used. An additional
5 ps quiet step from the loaded iAll checkpoint passed every check.

## Stage-by-stage implementation comparison

Each entry below gives the first nonzero and worst absolute difference.
The first rate and traction differences occurred at the first g of
every run. The clock column is rounded for display. The extrema table
records the first and worst time, value and available physical index for
**every** field in each case. The two free comparisons use only the
matching parts of their respective histories.

| Case | Stages compared | First g (µs) | Signed speed (m/s) | Section traction (Pa) |
|---|---:|---:|---:|---:|
| Startup | 2 | 0.002288228272 | 1.72e−47 / 1.13e−46 | 4.03e−13 / 2.47e−12 |
| Loaded quiet | 2 | 5.349124022682 | 3.07e−14 / 3.11e−14 | 2.38e−7 / 2.41e−7 |
| Alias full | 2 | 5.172750436142 | 1.56e−14 / 1.56e−14 | 1.11e−7 / 1.15e−7 |
| Alias halves | 4 | 5.172678929009 | 1.50e−14 / 1.55e−14 | 1.15e−7 / 1.18e−7 |
| Successor full | 2 | 5.299163228272 | 1.91e−14 / 1.91e−14 | 1.83e−7 / 1.83e−7 |
| Successor halves | 4 | 5.298019114136 | 2.06e−14 / 2.06e−14 | 2.14e−7 / 2.14e−7 |
| iAll | 64 | 5.349127334743 | 3.15e−14 / 3.19e−14 | 2.44e−7 / 2.47e−7 |
| iDeep | 64 | 5.349127334743 | 3.15e−14 / 3.19e−14 | 2.44e−7 / 2.47e−7 |
| Matched 32 | 180 | 5.719036028534 | 4.33e−14 / 4.33e−14 | 2.59e−7 / 9.92e−6 |
| Matched 64 | 308 | 5.718893014267 | 4.34e−14 / 4.34e−14 | 2.60e−7 / 1.08e−5 |
| Free 32 | 176 | 5.719036028534 | 4.33e−14 / 4.33e−14 | 2.59e−7 / 9.44e−6 |
| Free 64 | 304 | 5.718893014267 | 4.34e−14 / 4.34e−14 | 2.60e−7 / 1.07e−5 |

The largest speed gap occurs at key 1216 at the first nominal-64 g.
The largest force gap is on new key 1230 at 5.742786407470703 µs.
The maximum newborn rate difference is 4.52×10⁻⁴⁰ m/s. Across
implementations, the worst original, mixed and tighter rate scores
were 4.34×10⁻⁶, 2.08×10⁻⁸ and 1.73×10⁻⁷ respectively.

| Measurement over the compared stages | Worst absolute gap | Check |
|---|---:|---:|
| Displacement (m) | 9.96e−21 | 1e−11 |
| Mean-free pressure (Pa) | 1.85e−7 | 1 |
| Normal / shear / cohesive stress (Pa) | 2.53e−8 / 3.08e−8 / 1.59e−5 | 1 |
| Phase / local shear / point variation | 4.77e−17 / 9.16e−20 / 6.92e−20 | 1e−7 |
| Reaction (J/m) / normalized reaction | 3.01e−13 / 1.04e−13 | KKT and held margins below |
| Age (s) | 4.66e−16 | 1e−7 |
| Slip / travel (m) | 5.42e−22 / 5.42e−22 | 1e−11 |
| Stored energy terms (J/m) | 1.96e−14 | 1e−9 |
| Wall, friction or radiation power (W/m) | 4.69e−9 | integrated work |
| Individual work increments (J/m) | 4.34e−18 | 1e−9 |

Native and reference receipts cover 1,120 stages per side, including
the reuse of 488 Python observations for the free searches. All
physical tests pass. The largest native free residual was at most
1.46×10⁻²³ against 2×10⁻¹⁸. The native phase ratio was at most
0.792 against 0.96. The independent KKT maximum was 0.791573
against 1. The largest mean-pressure defect was under 7.12×10⁻¹¹ Pa.
Relative capacity and local equation residuals were at most
2.04×10⁻¹² and 1.02×10⁻¹². The largest excursion was 0.00472,
the weakening ratio stayed below 0.0417 and every slope was positive.
The maximum age update defect in the independent BDF form was
2.17×10⁻¹⁹ s. The power assembled natively and reassembled on the
same fields differed by at most 7.03×10⁻⁷ W/m. The largest native
work ledger and independent energy identity defects were
2.41×10⁻¹⁵ and 1.06×10⁻¹¹ J/m.

All 51,947 reaction-sign differences over the **loaded identical**
clocks are on moving rows with residuals near zero. The maximum
opposed normalized magnitude is 1.11×10⁻¹⁶. The largest actual
held-row difference divided by the smaller reaction is 0.005945 on
row 4086 at the nominal-64 formation low. Independent reassembly
gives a maximum 0.005515. Replacing the newborn resistance in either
direction with mechanical fields fixed costs at most 2.976×10⁻⁶
of the held margin, on row 4007. Each limit is 0.5. All substituted
held rows retain positive margins. The
raw stage records preserve the signs, all movements, both reaction
vectors and both signed substitution changes. No relative test is
applied to a moving row.

## Formation and the two tips

A fresh independent run of the depth-four pilot and bounded four-piece
retry reproduced every archived nominal-32 and nominal-64 stage clock.
ASPECT used only the observation times. It checked the virgin
reaction at every proposal and required its own restricted high solve
before granting permission. In the free experiment the localized low
was removed. ASPECT found the violation and searched independently
on the remaining proposal list. Python made its own search during
the bounded integration. The free test leaves nonformation proposal
placement fixed.

| Grid | Matched low (µs) | Native low / high normalized reactions | Free ASPECT minus Python low (s) |
|---|---:|---:|---:|
| 32 | 5.737498943412465 | +2.228e−13 / −2.755e−10 | −1.6941e−21 |
| 64 | 5.737498943395364 | +1.030e−13 / −1.378e−10 | −8.4703e−22 |

The free departures are two and one binary64 clock spacings. The
first affected pair is the restricted low. In each search the two
stages of that pair and both stages of the following pair are excluded
from cross-code subtraction because the time or parent span differs.
Their physical checks and full arrays remain available. At later
common times the origin difference is retained. No state is reset.

All four low/high pairs passed independent uncondensed reassembly.
The internal margins were positive. Relative bracket widths were
about 10⁻⁶ against 2×10⁻⁶. The largest low reassembly difference
on tied rows was below 2.0×10⁻¹⁶. Rows 3689 and 4086 produced the
same permission on each side. The 64 established keys 1154–1217
were joined by 1056–1153 and 1218–1315, adding 0.0418769071041652 m
of quadrature support. New histories start at the solved low with
1 s age and zero rate, resistance, slip and travel. At the next
g every new section has positive capacity. Nominal-64 endpoint peaks
are 4.1882618434 m/s on the established group and 6.14359196×10⁻²⁸
m/s on the new group. Maximum absolute section tractions are
21.9857 and 0.485232 MPa, respectively.

Both solvers resolve exactly one release then one stop per tip
after formation. Releases are 4007 and 3768, paired respectively
with stopping rows 3689 and 4086. The table gives ps relative to
5.7428 µs, except the last column which is a duration. The stop
bracket includes the last positive increment and first zero
increment. No exact cessation time is inferred.

| Nominal grid | Release | Stop | Overlap (ps) |
|---|---:|---:|---:|
| 32 | [−17.407, −12.938] | [−2.148, 6.219] | [10.790, 23.627] |
| 64 | [−15.173, −13.593] | [−2.148, 6.171] | [11.444, 21.344] |

The last positive increment on nominal 64 was about 2.25×10⁻³⁶.
The first complete held comparison, the next two whole steps and
the final holds agree in direction and margin. The worst relative
reaction difference on subsequent fully held rows at these tips
was below 9.42×10⁻⁸. Cross-grid checks use net growth over 81
exactly shared spans on each of four rows. Per solver there were
zero movement conflicts on 324 spans and 238 complete holds.
The largest fully held reaction ratio was 0.000347 against 0.5.
Only common observations are compared here. The finer 20C.7
reference tests retain their own verdicts.

## Temporal comparisons within each solver

The scores divide the absolute rate difference by 10⁻⁸ m/s, or by
10⁻⁸ m/s plus ε times the larger local speed with ε equal to 10⁻⁴
and 10⁻⁵ on established keys. New keys retain the absolute limit.
A score above one fails. Section traction has the separate 822 Pa
ceiling. Both implementations give the following values to the
precision shown. Each comparison intersects actual clocks without
interpolation. A full step and two halves share just the endpoint.

| Compared paths | Common times | Max ΔV (m/s) | Max Δf (Pa) | Original | Mixed | Tighter |
|---|---:|---:|---:|---:|---:|---:|
| 5.172607421875 µs alias, full vs halves | 1 | 2.883e−9 | 0.06575 | 0.2883 | 0.00685 | 0.0501 |
| 5.296875 µs successor, full vs halves | 1 | 1.3093e−5 | 290.89 | 1309.3 | 28.04 | 235.08 |
| 5.34912109375 µs iAll vs iDeep, identical 32 pieces | 64 | 1.0071e−6 | 18.467 | 100.71 | 1.702 | 14.774 |
| Handoff to 5.75 µs, nominal 32 vs 64 | 81 | 2.747e−10 | 3.494 | 0.02747 | 5.396e−5 | 4.984e−4 |

The full alias changes eight motion flags relative to the incoming
increment. The quiet successor changes none and has the worst
endpoint difference at key 1154 at 5.30078125 µs. Both proposals
and both halves were solved regardless of the controller's decision.
The effect of the different iAll and iDeep inputs peaks at
5.349457610049257 µs, even on the same subdivision of the suffix.
It is distinct from 20C.7's original loaded trajectory score of
1.656 against the aligned reference and 1.563 against the shifted one.

After handoff, both solver comparisons have zero support conflicts,
a formation time gap of 1.71×10⁻¹⁷ s and relative differences at
established key 1217 of 1.26×10⁻⁹ in slip from handoff and
2.51×10⁻⁹ from each formation low. The limits are 1 ns and 1%.
Agreement at shared times can miss a final increment on a different
clock. Against the earlier fine references the original stage test
still passes 0/8, coupled 0/8 and matched intervals 8/8. No
controller accuracy decision follows from the 81 common clocks.

### Incoming release diagnostic

Use all eligible held rows at the incoming endpoint with
$0<R_e<R_g$. Rank $(t_e-t_g)R_e/(R_g-R_e)$ in seconds without
supplying row identities. Here $R$ denotes reaction divided by
the phase mass. The last two observations are separated by
101.126358 ps. The two solvers each find 1,520 declining rows per
incoming history. The leading set is 3690, 3755, 4020 and 4085.
Small permutations inside this nearly tied set have no physical
significance. The next estimate is more than 38 ns away.

| Input at 5.34912109375 µs | Leading delays (ps) | Last hold to first movement (ps) | Hits / misses / false |
|---|---:|---:|---:|
| iAll | 327.8642 | 325.8623–330.2753 | 4 / 0 / 0 |
| iDeep | 334.0334 | 330.2753–336.5163 | 4 / 0 / 0 |

These counts hold separately for the prediction across the complete
340.929348 ps suffix and for the rolling next-pair predictions summed
over the suffix. The diagnostic only tests release of already eligible
held rows. It cannot forecast creation of a virgin section or certify
the integration of an unchanged motion pattern.

At row 3755 the separately assembled normalized terms are

| Input | Fracture derivative | Driving term | Remaining reaction |
|---|---:|---:|---:|
| iAll | 0.34209796104726 | 0.34205241647103 | 4.55445762e−5 |
| iDeep | 0.34209882636663 | 0.34205242497422 | 4.64013924e−5 |
| iDeep minus iAll | +8.65319e−7 | +8.50319e−9 | +8.56816e−7 |

Across the two incoming stages and all ranked rows, ASPECT and Python
differ by at most 4.39×10⁻¹⁵ in fracture and 6.17×10⁻¹⁶ in drive.
The reaction shift is dominated by the inherited fracture derivative.
The 6.1692 ps forecast separation exists before advancing the suffix.
Refining only the last step cannot remove that incoming difference.

## Cost and boundary of the result

One MPI rank and one numerical thread per ASPECT job. At most four
single-thread workers in total. The independent pilot counts include
rollback, extra probes and discarded work. ASPECT replays the accepted
clocks and makes its own formation probes. Its extra solves are
disposable trials. No linear iteration count applies to UMFPACK.

| Solver and grid | Accepted / attempted pairs | Newton corrections | Factors | Elapsed s | Peak KiB |
|---|---:|---:|---:|---:|---:|
| Python 32 | 90 / 117 | — | 498 | 85.53 | 991072 |
| ASPECT matched 32 | 90 / 91 | 366 | 367 | 317.38 | 741852 |
| ASPECT free 32 | 90 / 93 | 370 | 371 | 321.32 | 742016 |
| Python 64 | 154 / 183 | — | 676 | 132.63 | 1013376 |
| ASPECT matched 64 | 154 / 155 | 552 | 553 | 500.66 | 743924 |
| ASPECT free 64 | 154 / 157 | 556 | 557 | 506.57 | 742036 |

Accepted durations were 6.891–488.281 ps and 3.125–244.141 ps on
the two matched grids. Native times include startup, output and the
ordinary enclosing step. Replay counters exclude that enclosing step.
The Python meter starts after geometry setup and counts linear solves
as factors. It has no separate native-style correction counter.
The observed times describe these instrumented processes. They cannot
be used as a solver-only speed ratio.

Including compact checks, imports, veto and restarts, the recorded
ASPECT set used 575 pairs, 2,176 corrections, 2,195 factorizations
and 1,972 worker seconds. The maximum reported true relative linear
residual was 2.40×10⁻¹⁴ against 8×10⁻¹³. The independent FE set
used 372 pairs, 1,478 factors and 256 worker seconds. These totals
exclude builds, baseline controls, cold confirmations, postprocessing
and independent reassembly.

**Decision for review.** Retain the paired benchmark. A decision on
the requested accuracy of the loading history, and on interpreting
a relative margin when the incoming reaction is numerically zero,
remains with the scientific author. No adaptive sweep, extension
past 5.75 µs or production integration was attempted. RUN.md gives
the commands, array conventions and access to the raw signed data.
