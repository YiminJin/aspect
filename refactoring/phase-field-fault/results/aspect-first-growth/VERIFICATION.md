# Stage 20A verification record

## Reference and independent calculation

The unmodified 19D manifest and checker passed before implementation and
at closeout. They cover 1,154 stages, 1,350 searches, 79 control attempts
and eight passages. The retained split flat 3_f_0_split provides the
relaxed start, 108 pairs, the two upper brackets and the full work ledger.
No production calculation reads these data. The ordinary C++ run, a
checkpoint-heavy C++ run and earlier unsuccessful pilots have distinct
destinations.

The offline reader restores the physical mixed permutation with zero
boundary correction and the lower-left pressure pin, both stages and
the active station addresses. It evaluates the independent 19C/19D
operators on those arrays. This reconstructs local shear, stress and
spring traction, displacement gradients, wall reactions, projection,
all pressure tests, DG volume and two-sided face contributions. It
also integrates the age source with ten Gauss nodes, differentiates
the aging integral for the signed slope and checks full uncondensed
inventory before comparing to the earlier solution. Mean removal uses
the physical Q1 measure. The offline parity constraints of the reference
are absent from the ASPECT solve.

The exported geometry has 29,184 unique normal samples, 304 possible
stations, two 16-station columns and 34 eight-station columns. Total
area from the product measure is 0.3749999999999971 m². The signed work
transpose discrepancy is $1.35\,10^{-18}$ relative. The maximum scaled
difference between exported and independently reconstructed A is
$2.82\,10^{-17}$. The largest normalized intact row difference is
$1.03\,10^{-14}$ at row 983 during preparation. The same comparison
also covers the released and bound rows.

At zero time the 64 stations are exactly columns 14 through 21 with
zero inventory, birth time zero and age 1 s. All mixed corrections,
local variations and slips vanish. There are 76 free coefficients.
The maximum phase difference against the independent relaxation is
$1.39\,10^{-16}$. The free reaction maximum is $1.06\,10^{-14}$ J/m.
The minimum interior bound and exterior reactions are 0.02802155 and
2.89351852 J/m respectively. A direct inequality against a separately
rounded linspace obstacle initially failed at row 4064. Its native value
0.09737876543209886 differs from 0.09737876543209897 by one rounding
scale. The contact check identifies gaps below $10^{-15}$, checks the
exported mask exactly, and evaluates every reaction. The smallest free
increment is $8.44\,10^{-7}$. No stage obstacle or physical tolerance
was changed.

## The two entries

A 15.625 ns first step and 48 short intervals to 0.75 µs precede 58
intervals of 125 ns. The two entry times are additional accepted physical
times. The time manager discarded the proposals at 5.75 and 7.75 µs
and retained both targets. The final proposal ended exactly at 8 µs.
The minimum of all admissible virgin reactions, normalized by row mass,
was as follows on the direct path.

| Step | Midpoint minimum | Low endpoint minimum | High endpoint minimum | Relative width | Tied rows |
|---|---|---|---|---|---|
| 88 | 0.03184924 | 2.1495e−15 | −6.9924e−8 | 1.000000003e−6 | 3689, 3768, 4007, 4086 |
| 105 | 0.05519988 | 1.9427e−15 | −1.0774e−7 | 0.999999996e−6 | 3680, 3777, 3998, 4095 |

Separate recovery gives positive low minima $2.75\,10^{-15}$ and
$2.16\,10^{-15}$ and the same full tie sets. The two independently chosen
high clocks differ from the reference by at most $1.23\,10^{-13}$ s.
High trials satisfy the mixed and inventory equations and intentionally
violate the virgin inequality. The solver rechecks the low and a fresh
high at the actual retry. Both initial rejected proposals, both high
pairs and the permissions are retained. The two grants create 32 and
16 histories on the next positive pair with the original grant time.
The independent check tests every birth, continuing age, travel, signed
inventory and pointwise variation.

## Physical checks

The physical tests passed at 216 accepted equilibria and all 32
equilibria of the seven scoped replay runs. The table reports the full
direct path. Stage m means midpoint and e means endpoint.

| Test | Worst value | Where | Required |
|---|---|---|---|
| Scaled momentum | 6.30e−19 | 28e | <1e−13 |
| Divergence including pinned equation | 4.51e−22 | 108e | <1e−13 |
| Mean pressure magnitude (Pa) | 1.20e−10 | 108e | <1e−5 |
| Phase row ratio | 0.727743 | 31m | <1 |
| Projected inequality | 1.75e−13 | 31m | <5e−10 |
| Inventory and integrated motion (m) | 8.28e−21 | 108e | <1e−15 |
| Signed slip and travel errors (m) | 8.28e−25 | 92e | <1e−15 |
| Pointwise variation | 1.07e−21 | 107m | <1e−15 |
| RSF error (Pa) | 2.15e−7 | 105e | <1e−4 |
| Age error (s) | 1.26e−19 | 107e | <1e−13 |
| Weakening parameter | 0.042503 | 108e | <1 |
| Minimum section slope (Pa s/m) | 4.21647e6 | 108m | >0 |
| Half-step travel / $D_c$ | 0.279076 | 108 | ≤0.43 |
| Minimum exterior reaction / mass | 0.061643 | 108e | >0 |
| Minimum positive C (m/Pa) | 1.44421e−49 | 106m | >0 |
| Relative C reconstruction | 5.67e−14 | 106m | <1e−11 |
| Relative uncondensed equation | 2.84e−14 | 106m | <1e−11 |
| Wall reaction minus virtual work (J/m) | 3.38e−12 | 108 | <1e−9 |
| Polarization identity (J/m) | 5.53e−13 | 96 | <1e−9 |

The relative section error uses $|I(FZ)-Cf-U|/(|I(FZ)|+|Cf|+|U|)$
at nonzero scale. All supports have one connected component with the
outer layer untouched. The maximum inverse-law excursion is 100.89 and
the moving-station statistic reaches 19.36. The original excursion rule
applies its moving threshold only for intervals above 0.250001 µs on
this schedule. The largest interval here is 0.125 µs. The excursions
remain a warning against extrapolating the temporal qualification.

All seven replays also pass the independently evaluated physical and
changed-arithmetic limits. The direct trajectory has maximum errors of
$5.55\,10^{-21}$ s for times and birth, $1.85\,10^{-16}$ in d,
$1.87\,10^{-18}$ in A, $3.04\,10^{-15}$ s for age, $1.06\,10^{-13}$ m/s
for rate and $5.44\,10^{-20}$ m for slip or travel. The displacement
error stays below $5.14\,10^{-20}$ m. The maximum pressure, $T$, $\tau$
and $f$ errors in Pa are $1.67\,10^{-6}$, $3.07\,10^{-7}$,
$1.52\,10^{-6}$ and $1.51\,10^{-6}$. All comparisons use common identities.
The first measurable growth of slip follows the tiny outgoing returns.
At 6 µs stations 184 and 192 have 0.004210 and 0.001036 µm.
Station 200 reaches 0.012650 µm by 8 µs.

The cumulative independent wall work, friction, radiation and signed
integration defect in J/m are 47213.280077473506, 10.25386374866936,
23.18160775053330 and +0.001250525298544. Friction and radiation are
nonnegative at every step. The largest common-step differences in wall
work, rock, spring and fracture energy are $4.81\,10^{-11}$,
$4.78\,10^{-11}$, $1.10\,10^{-13}$ and $1.09\,10^{-14}$ J/m. The
physical defect changes by at most $1.04\,10^{-11}$ J/m per step from
19D. This verifies discrete work accounting without converting the
time integration defect into a convergence criterion.

## Near-zero ties and solver checks

There is no claim of bitwise equivalence to Python. The direct comparison
has 28 stage-row mask differences. These are the maxima over both
implementations and both stages at each affected increment.

| Step | Rows with a difference | Count | Largest increment | Largest absolute normalized reaction |
|---|---|---|---|---|
| 89 | 3689, 3768, 4007, 4086 | 8 | 3.641e−32 | 9.01e−16 |
| 90 | 3689, 3768, 4007, 4086 | 8 | 2.626e−18 | 3.53e−14 |
| 106 | 3777, 4095 | 4 | 3.180e−33 | 1.09e−15 |
| 107 | 3680, 3777, 3998, 4095 | 8 | 1.841e−18 | 2.50e−14 |

The adjacent DG traces can exchange the first positive increment.
The direct masks agree again at 91 through 105 and at 108. The changed
arithmetic affects additional rows beyond the author's single subspace
experiment. Both sets of reactions meet the original tolerance. There
is no missing grant, changed clock origin or persistent slip discrepancy.
The masks table gives both increments and both reactions for each
difference, including the replays. A zero increment denotes a bound row.

The step 77 probe uses nonuniform formed sections. It applies the actual
scaled matrix with the border eliminated to separate displacement and
phase directions, then to an outward direction at a zero bound. Central
and second-order one-sided residual differences use $2\,10^{-4}$ and
$2\,10^{-5}$. The worst fine relative error is $2.625\,10^{-9}$. Both
cross actions are nonzero. The signed test inverts returns at
$-1,-10^{-8},0,10^{-8},1$ m/s and checks the condensed derivative.
The continuous rest slope is $2.44955\,10^{34}$ Pa s/m. A positive
nonuniform damage ray tends to the prescribed zero-inventory limit
40 MPa with relative errors $6.82\,10^{-5}$, $6.82\,10^{-9}$ and
$6.82\,10^{-13}$. The separate ASPECT field observer finds maximum
differences of $1.89\,10^{-14}$ m/s, $1.62\,10^{-10}$ Pa and
$1.72\,10^{-18}$ in phase, including affine walls and pressure pin.

The 1→2 rank cold restore at 88 compares 88,430 scalar values including
the pending set. The 2→1 restore at 89 compares 101,224. Every stored
mask and physical value matches exactly. The default example checkpoint
also reproduces the two-rank outgoing pair exactly. Vetoing the recomputed
low and the outgoing pair leaves the parent unchanged in both cases.
Fresh attempts reproduce both discarded pairs and the control ledger.
One premature age increment, a missing tied column and a deleted SIP
consistency term are each detected. Nine invalid configurations or
mismatched archives fail with the intended messages.

## Cost and limits

The first clean one-step pilot took 1.29 s and 452,744 KiB peak, including
preparation. The checkpoint-heavy ramp took 507.33 wall seconds, 499.12
child CPU seconds and 583,016 KiB peak. The ordinary repeat took 487.23
wall seconds, 485.43 CPU seconds and 581,152 KiB. The table includes
rejected and probe work. Probes are additional pairs within an attempt.
Equilibria include the midpoint and endpoint of every pair. A crossing
can require another prescribed-row solve within one Newton correction.
Zero-load relaxation is included in time and excluded from the physical
increment and Newton totals.

| Run | Ranks | Accepted / attempts | Probes | Corrections / solves | FGMRES | Worst free relative residual | Wall s |
|---|---|---|---|---|---|---|---|
| Direct ramp | 1 | 108 / 110 | 15 | 536 / 608 | 0 | 9.89e−14 | 507.33 |
| Early Krylov | 2 | 2 / 2 | 0 | 6 / 8 | 556 | 1.55e−13 | 6.67 |
| Tangent | 1 | 1 / 1 | 0 | 5 / 5 | 0 | 3.64e−15 | 7.02 |
| First Krylov entry | 2 | 4 / 5 | 7 | 91 / 93 | 7,892 | 1.61e−13 | 64.05 |
| Veto | 1 | 2 / 5 | 8 | 73 / 73 | 0 | 1.09e−14 | 55.25 |
| Pending restart | 2 | 1 / 1 | 0 | 9 / 9 | 0 | 5.06e−15 | 6.42 |
| Formed restart | 1 | 2 / 2 | 0 | 37 / 39 | 0 | 5.47e−15 | 29.85 |
| Second Krylov entry | 2 | 4 / 5 | 8 | 116 / 143 | 26,421 | 4.92e−13 | 191.85 |

The direct metric is the final condensed free residual. Krylov reports
the maximum true scaled residual. Both must meet $8\,10^{-13}$.
Peak memory is the largest reported child RSS. Concurrent runs and
checkpoint I/O affect these costs. The second Krylov window is
substantially more expensive than the first at the same physical
duration. Scaling and longer propagation are unqualified.

## Failed experiments and controls

* The first preparation pilot overwrote a previous cell's face contribution.
  Row 4050 at $d=0.2$ had reaction −5415.24 J/m and diagonal 250 instead
  of 16750. Accumulating the cell stiffness restored the face terms.
  The corrected one-step and full audits above independently recompute
  both consistency terms.
* In direct1 the ASPECT maximum timestep was exactly 125 ns. Rounding
  clipped the step to target 76 at 4.2499999999999983 µs. The next
  duration was $1.69407\,10^{-21}$ s. Growth limits and repeated
  clips introduced extra steps. The low moved to step 109 at
  5.738825555242 µs and activation to 110. At step 111 targeting
  5.875 µs the prescribed correction failed at condensed row 10058.
  After three polishes the defect was $5.99\,10^{-35}$ for a
  $1.05\,10^{-35}$ budget, relative $6.58667\,10^{-12}$. This history
  failed and remains unqualified. To reproduce the clock issue, override
  only `Maximum time step = 1.25e-7` in a fresh copy of the deck. The
  retained log precedes final pivot and localization refinements. The
  qualified deck permits 200 ns while the plugin still targets at most
  125 ns. No physical, linear or nonlinear tolerance was relaxed.
* A later duplicate exact equality check on triangulation endpoints
  rejected the valid step 40 restart. The supplied guide is already
  validated against the physical box in curve_at. Removing the duplicate
  grid-coordinate comparison restored the correct restart. The negative
  controls still reject an incompatible mesh and mismatched rule.
* Two early attempts to inspect a running work ledger saw missing steps.
  The recorded audits read completed ledgers and require the last file.
  The installed check first lacked the matching DG slab library. With
  the plugin in the private prefix all seven groups passed. The first
  shell wrapper for the frozen checks was edited while running. Both
  backends were repeated in a clean directory. An unnecessary full
  historical strip continuation was stopped. Its incomplete coarse8
  output supplies no evidence.
* Unit tests passed all 3,592 assertions in 89 cases. The fixed-load 16D
  regression passed both meshes and both branches. Frozen direct and
  Krylov each accepted 16 steps with work 3.141040751320 and
  3.141040751328 J/m. Both matched strip holds and all 52 coarse4
  steps passed. The mature prescribed, fitted, pressure lifecycle,
  stage and hanging-node controls passed. So did transported signed,
  retry, cubic resistance and 10–20 ms bytewise restart comparisons.
* The scoped CTest set passed 12 of 13 and the feature-off set 4 of 4.
  The five deliberately revisited ordinary mismatches remain failures.
  Both independently configured prior and current suites reproduce the
  same six complete numdiff reports byte for byte up to the path footer.
  These are pressure_constraint (first pressure 76.1249075 vs 76.1249063 Pa),
  ascii_data_boundary_velocity_residual_shell, heat_flux_map,
  prescribed_solution_velocity_function_box, simple_shear_output_the_mobility
  and viscoelastic_stress_postprocessor. The prior executable is the
  last clean build with identical pre-growth include, source and tests
  trees. No reference files were updated. The comparison script handles
  both screen and statistics reports.

## Reading the tables

Errors include step, stage and flattened location. Physical station IDs
are zero based. Normal arrays use normal sample then strike ID. Transfer
indexes only the compact live subset. Displacement lists free Q2 nodes
by component and pressure lists all physical Q1 nodes. Phase rows use
the order in EQUATIONS.md. A scalar has index zero. The balance table
takes only the endpoint copy of each step's budget. For gate limits of
zero the extremum is a required positive minimum. All other entries
are maxima. The data directory includes compressed native solver logs,
negative controls, comparison records and the hash list of retained
native inputs and outputs.
