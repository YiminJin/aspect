# Stage 19C · Boundary loading steers a broad damage front

**Yes, the imposed shear contrast changes which flank grows faster.**
At 40 µs it also reverses the relative height of two vertical
interval centers along the front. Both effects survive the tested
mesh and time changes. The specimen remains broad. Its transverse
growth is large enough to fail the earlier criterion for predominantly
longitudinal extension. A freely chosen crack path remains an open question.

The private Python FE study begins at de4621cb7246e5e34aa7ad315d6ca429327bc3c6.
Each fixed guide branches from its own verified 28 µs parent.
S stays at 82 MPa. P ramps over 4 µs to 0, ±1 or ±2 MPa. Positive P
increases near-axis shear above **both** ends. Material labels, clocks,
L, signed friction, prescribed compression, AT1, work and acceptance
criteria are unchanged. No ASPECT production change or external run.

## Decision table

Use physical y=±.30 ℓ. F is half the upper minus lower connected
.020 extent. B is its change since branching. The primary response
is half the difference in B between opposite loads.

| Question | Evidence | Decision |
|---|---|---|
| Is the contrast present before damage adjusts? | +.6990 MPa imposed upper minus lower versus +.6751 MPa old return at the rising 2.25 ℓ station. All 16 frozen drive checks agree within 4.94e−7. | Yes |
| Does load reversal exchange the faster flank? | 40 µs odd B is +8.069 to +8.246 mm on flat sections and +7.606 to +7.753 mm on the bend. The opposite bend passes the mirror check. | Yes on both ends |
| Does +2 overcome the rising right bias? | Grid 3 B goes from −.266 to +7.072 mm and F from −.889 to +6.449 mm. The mirrored −2 case reverses the other end. | Both the increment and total lead reverse |
| Does the band tilt? | At 40 µs the rising right secant angle changes from −5.194° to +4.476° across forced signs. | Forced signs resolve, neutral tilt remains open |
| Does shear follow? | New phase and cumulative motion centers differ by ≤.416 mm in complete sections at 40 µs. Newly clocked stations can move ahead of .020. | Strong alignment in the measured band, imperfect near the edge |
| Can the ±2 test reach 44 µs? | All 14 main paths reached both joint targets, then had first failed stages at 43.3125–43.9375 µs. Seven additional paths were bounded at 40 µs. | Censor the strong-load comparison at 44 µs |
| Does ±1 reach 44 µs? | All six runs do. The rising right odd B is 6.737 mm on grid 3 and 6.745 mm on grid 4. | Preliminary, 14 more lower-dose runs deferred |
| Is a path selected? | The .020 longitudinal excess fails on one side. All material normals are prescribed. | Unresolved |

Flat and interaction decisions use grid 3, grid 4 and grid 3 half
step. The positive guide also has 10 × 6 integration and both warps.
The 44 µs dose check has limited coverage. The table uses the
empirical uncertainty rule in the predeclared plan.

![Equal-scale contours with horizontal probes](contours.png)

*Grid 3 in physical mm at 40 µs. Circles mark first exits of connected
intervals. Diamonds locate the two x extremes. The near-extreme y
envelopes are in the scientific review.*

![Response of the two observers and the secant to signed P](response.png)

*Right end, 40 µs. Lines join grid 3 observations including neutral.
Small horizontal marks show available repeats. The secant is an outward
difference of vertical centers over 15.625 mm.*

![Positions of new damage and active shear](motion.png)

*Centroid height in mm over 2–2.5 ℓ on the right, using complete
normals with equal weight. Solid curves use +2 MPa, dashed curves −2.
The cumulative variation begins at 28 µs. The last increment sums
both absolute half changes. Samples end at 42 µs before exterior loss.*

## Review order

Read the scientific review for both tips, errors and controls.
The derivation gives the residual, time levels and energy identity.
The verification record includes discrepancies, failures and costs.
The run record reproduces the figures and dry array. Data conventions
and coverage flags are listed separately.

~~~text
refactoring/phase-field-fault/results/forced-steering/RESULTS.md
refactoring/phase-field-fault/results/forced-steering/EQUATIONS.md
refactoring/phase-field-fault/results/forced-steering/VERIFICATION.md
refactoring/phase-field-fault/results/forced-steering/RUN.md
refactoring/phase-field-fault/results/forced-steering/DATA.md
~~~

For code review start with `Branch.amplitude`, `Lifts` and
`Steering.evaluate`, then the independently reconstructed stress,
work, event search, first connected exits and sign test.

~~~text
refactoring/phase-field-fault/results/forced-steering/steering.py
refactoring/phase-field-fault/results/forced-steering/balance19c.py
refactoring/phase-field-fault/results/forced-steering/evolve.py
refactoring/phase-field-fault/results/forced-steering/flanks.py
refactoring/phase-field-fault/results/forced-steering/decisions.py
~~~

**Recommended next action** — replay a known guide online in the
accepted 28–40 µs interval. Compare it to the fixed-guide solution with
the same boundary loads and material labels. This tests the engineering
ability to reproduce a known trajectory while keeping the direction
law out of the comparison. No such replay was run here.
