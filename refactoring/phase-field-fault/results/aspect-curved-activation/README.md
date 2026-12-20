# Stage 20C.3 · Can we trust the first curved activation?

**Trust the first material set on the refined partitions. Defer sustained growth.**
The first low, new labels and established slip settle. The endpoint
resistance on small positive sections still depends strongly on the grid
in time. An independently solved coarser force field can reverse two
small reactions when substituted into a finer state. Both coupled
solutions satisfy their own KKT equations.

| Question | Evidence | Decision |
|---|---|---|
| Independent geometry | All 22,096 positive comparisons pass both original 1e−11 bounds. All 580,392 zeros agree. | Retain the native rule. Correct the independent coordinates. |
| Formation | Both tips, same 196 keys on refined and shifted schedules. Free entry near 5.737621752 µs. | Supported for this first event. The nominal 172-key branch remains underresolved. |
| Endpoint accuracy | A 64-way split still gives a 28.45 kPa shift error over 7.8125 ns. Free 32-way splits differ by 346 kPa at 5.75 µs. | Fails the 822 Pa budget. The later switch remains sensitive. |
| Cost | The two finest short partitions together took 139.5 s in independent FE. Native 16 and shifted 16 took 325.0 s. | No qualified local ceiling. Investigate damping before extending. |

The baseline is 7be6174b34c6ff9ac77debf760b275bcef4b8bf4. Only private
experiments ran. Neither installed ASPECT nor the 20C.2 tests, equations,
thresholds or histories changed. No capacity floor, birth tolerance,
stress filter, guide transport or long continuation was used.

![Signed force, time refinement and near-switch reaction](activation.png)

**Figure 1.** A shows true midpoint and endpoint forces at one native
section. Shading starts at the first endpoint with the final capacity.
B compares the independent FE histories on equal and shifted clocks,
taking the largest discrepancy across newborn keys for the final force
and for each key's peak absolute force. C holds the 16-way free solution's
phase and displacement fixed and substitutes only the indicated newborn
forces. The negative bar measures sensitivity. Each actual solved reaction
remains admissible. Commands and table definitions are in the run record.

~~~text
refactoring/phase-field-fault/results/aspect-curved-activation/PLAN.md
refactoring/phase-field-fault/results/aspect-curved-activation/RUN.md
refactoring/phase-field-fault/results/aspect-curved-activation/activation.png
refactoring/phase-field-fault/results/aspect-curved-activation/verify.py
~~~

## A · Resolve the coordinate discrepancy

**Original evidence.** All 68 package and 883 retained archive checksums
passed. The previous verifier still reports 78 capacity and 64 section
misses over 32 stages and a nominal membership change. Its strict mode
still exits 1. Its three asynchronous history comparisons, including one
above the energy comparison bound, remain in that record. The supplied
60-digit ideal corner calculation reproduced 40 of the 78 capacity
cases. It assumes one active corner.

**Input and geometry.** The observer exported binary64 edges, joins,
amplitude and length exactly in hexadecimal and checked their input bits
before use. The full native signature agreed byte for byte with the
archived rising run. Eighteen of the 37 x lines differ from a linspace,
none of the 25 y lines. The old combination of ideal global index
arithmetic and independently rounded faces loses the small distance
to a grazing face. In a quadratic corner basis even a small absolute
error there matters.

For the 36 × 24 box use $\ell=0.0625$ m, rising slope amplitude 0.08,
the prescribed joins at $\pm1.5\ell,\pm4\ell$, Q6 × Q6 on the bend and
Q8 × Q4 on the flats. The independent map takes only these inputs.
For graph height $h(\xi)$ and $p=h'$, solve
$\xi-p(y-h)=x$ at each vertex. Split the panels there and at joins and
mesh breaks. Integrate in vertical coordinate along each Gauss ray,
cut at $y=h+(\xi-x_{\rm face})/p$ when $p\ne0$ and at every horizontal
face. With $g^2=1+p^2$, $J=1-h''(y-h)/g^2$ and $R=J^{-2}$, use
$w_s=g\,d\xi$, $I(a)=\sum(g\,dy/J)a$ and area weight $w_s g\,dy\,J$.
Compute each normalized distance from its own edge, also for the
complement in each Bernstein and Q2 factor.

At 65 digits the control contracts the actual nine phase coefficients
and both components of displacement on every intersected active cell.
The independent FE map uses the same projected panels with extended
precision clipping, metric and basis, then binary64 sparse storage.
Panel, node, span and cell identities agree at all 2,372 sections and
350,904 samples. Against the regenerated map the maximum native foot
and arclength weight errors are 2.96e−17 and 8.04e−18 m, and the
maximum $J$ error is 2.68e−15. The corresponding old Python values are
1.11e−16 m, 3.53e−17 m and 5.00e−15. The largest fractional line-weight
difference deserves context. At key 1067 span 12, cell 408 the native
weight differs from 65 digits by 1.053e−9 relative or 5.43e−17 m on
5.16e−8 m. The new checker differs by 1.06e−12 there. This is a weight
comparison. The full contractions below determine the section tests.

For $G=80/3$ GPa, $H=(2GK_f/c^2)d(1+d)/(1-d)^2$, $K_f=60$ kPa,
$c=85$ MPa, set $F=H/(1+H)$ and take $Z=2t\cdot\epsilon(u)n$
including the prescribed shear lift. Compare $C=I(FR)/G$ in m/Pa,
$D=I(FZ)$, $Cf$ and stored slip $U$ in m. The residual is
$|D-Cf-U|/(|D|+|Cf|+|U|)$. At zero capacity test the masks and
vanishing moments exactly. Positive comparisons across the original
254 stages include every replay. Maxima are 2.8454e−12 for relative
native versus corrected capacity and 1.4227e−12 for the equation.

| Key | Positive stages | Old Python C | Corrected C | Native C | Full equation |
|---|---|---|---|---|---|
| 1056 | 14 | 6.99e−11 | 7.70e−16 | 6.51e−13 | 3.26e−13 |
| 1068 | 32 | 2.82e−11 | 7.69e−16 | 2.84e−12 | 1.42e−12 |
| 1303 | 32 | 2.35e−11 | 2.62e−15 | 2.83e−12 | 1.41e−12 |
| 1314 | 14 | 1.41e−11 | 3.52e−16 | 2.03e−12 | 1.02e−12 |
| 1315 | 14 | 7.53e−11 | 2.29e−15 | 1.40e−12 | 7.02e−13 |
| 1304 | 14 | 4.00e−13 | 2.48e−17 | 2.26e−13 | 1.14e−13 |

Entries are worst relative errors against full 65-digit fields or the
equation using those fields and native $f,U$. There are 724 such
positive contractions including controls 1101, 1154, 1217, 1218,
1270 and 1304. In 18 separate substitutions, rounding just the foot,
span endpoints, basis distances or line weights gave maximum relative
capacity changes of 1.85e−12, 4.61e−38, 1.62e−16 and 4.35e−17.
Using the ideal mesh and ideal amplitude throughout gave 1.05e−14.
No isolated rounding explains the old mixed-coordinate error. The
native integration rule stayed unchanged. The corrected FE history
was independently regenerated from zero.

## B · What forms, and when?

**Controls.** The original companion FE programs reproduced 214
stage records on a freshly solved old-checker history, with the same
counts and clocks, force differences below 2.8e−5 Pa and reaction
differences below the original 1e−12 bound. The corrected FE sweep
starts from its own accepted step 102. Native ASPECT starts from the
verified original step 102 at 5.737624577641653 µs. The two clocks
differ by at most four binary64 spacings. Keys 1154–1217 already
exist. The common limiting rows 3689 and 4086 grant 196 permissions
and create no material until an outgoing midpoint has positive capacity.

The left tip involves rows 3689 and 4007. The right tip involves
4086 and 3768. The table gives
the normalized held reaction on each side at the first midpoint.
Moving reactions in these three controls are below 5e−17 in magnitude.

| Outgoing ns | Moving rows | Held left | Held right | Keys born |
|---|---|---|---|---|
| 10.50 | 3689, 4086 | 5.2782e−9 | 5.2782e−9 | 196 |
| 10.75 | 4007, 3768 | 1.4675e−8 | 1.4675e−8 | 172 |
| 12.37542 | 4007, 3768 | 1.8045e−7 | 1.8045e−7 | 172 |

The complete set is 1056–1153 and 1218–1315. The smaller set is
1068–1153 and 1218–1303. For the 10.50 ns pair, both neighboring
rows also move by the endpoint.
Reversing the first conflicting priority preserved both stages' physical
decisions on all seven durations, including 7.8125, 10, 10.25 and
11 ns. Every unrestricted row was tested. The crossover belongs to this
parent. It supplies no switching rule.

**Free search.** Return to step 100 at 5.71875 µs. Subdivide both
remaining 15.625 ns intervals to 5.75 µs while preserving their original
target endpoints. Shifted partitions shorten both ends. The search,
grant, repeat and first positive pair are free to move. The later
switch window runs from the last zero to the first positive coefficient
at row 4007, also 3768. The first moving pair starts at the low. The
last column measures key 1217 slip from that low to the common end.

| Independent FE | Origin (µs) | Later switch bracket (ns from zero) | Established increment (m) |
|---|---|---|---|
| 4 | 5.737621988377 | 5740.2344–5742.1875 | 1.35219e−10 |
| 8 | 5.737621809150 | 5742.1875–5743.1641 | 1.3522213e−10 |
| shifted 8 | 5.737621803538 | 5742.1875–5743.1641 | 1.3522237e−10 |
| 16 | 5.737621764293 | 5742.6758–5743.1641 | 1.3522294e−10 |
| shifted 16 | 5.737621763211 | 5742.6758–5743.1641 | 1.3522297e−10 |
| 32 | 5.737621752086 | 5742.6758–5742.9199 | 1.3522313e−10 |
| shifted 32 | 5.737621752016 | 5742.6758–5742.9199 | 1.3522314e−10 |

All give the same first rows and 196 keys. At 16 and 32 including
shifts the spread of origins is 1.23e−5 ns and the established increment
varies by less than 0.00015%. Both pass 1 ns and 1%. The 32-way first
observed freeze of row 3689 is at 5743.4082 ns, shifted 5743.1641 ns.
The switch is localized only between samples. Its robustness is tested
below. No relative newborn slip criterion is meaningful here.

For the 8-way search also restart independently from zero with Q8 × Q6
or Q6 × Q8 on the bend, preserving the flats. Each reproduces the low
within one spacing. Normal refinement retains all keys and changes
matched endpoint forces by at most 1.20e−8 Pa. Strike refinement
forms 256 keys (1392–1519 and 1584–1711). All three give
0.0418769071041652 m of new arclength within 3e−17 m and the
same established increment to the digits shown. Compare arclength
across rules. No transfer between station sets was used.

## Why the endpoint is still unresolved

**Same parent, same physical end.** Advance 7.8125 ns. The uniform
grid has $N$ steps, the shifted grid $N+1$ with half end intervals.
For $N=1$ the shifted grid is the uniform two-step control. Every row
of this table forms 196 labels. Values are from independent FE. Native
ASPECT reproduced uniform 1, 8, 16 and shifted 8, 16. No sign is
discarded in the traces.

| N | Final f at 1304, equal / shifted (Pa) | Peak absolute f at 1304, equal / shifted (Pa) | Peak newborn endpoint speed, equal (m/s) | Peak newborn midpoint speed, equal (m/s) |
|---|---|---|---|---|
| 1 | −6,815,910 / +1,596,560 | 6,815,910 / 1,596,560 | 0.30457 | 1.51e−29 |
| 2 | +1,596,560 / +2,309,460 | 1,596,560 / 2,309,460 | 4.60e−22 | 3.66e−29 |
| 4 | +895,387 / −37,773 | 895,387 / 37,773 | 9.06e−26 | 5.58e−29 |
| 8 | −4,508 / +181,999 | 16,554 / 181,999 | 8.48e−29 | 6.88e−29 |
| 16 | +107,834 / +1,094 | 107,835 / 6,910 | 8.48e−29 | 7.64e−29 |
| 32 | −90,898 / −279 | 90,899 / 3,450 | 8.48e−29 | 8.05e−29 |
| 64 | −70.5 / +28,379 | 2,068 / 28,380 | 8.48e−29 | 8.26e−29 |

The apparent improvement at uniform 64 fails the shifted test. The
largest difference of per-key peak magnitudes is 26.32 kPa there.
The maximum absolute force over the entire new set is about 322.48 kPa
at both fine ends. A single unsigned maximum conceals the error.
Repeating to 5.75 µs on this parent gives −140,959 versus −700 Pa
at 1304 on 32 versus shifted 32. Native 8 versus shifted 8 gives about
−11,385 versus +377,283 Pa. On the free 32 and shifted 32 histories
the same key ends at −308,623 versus +37,476 Pa. The 16 to 32 free
comparison reaches a 651.8 kPa discrepancy over common endpoints.

The predeclared force allowance is 1% of $a\sigma$, or 822 Pa,
corresponding to about 0.01 in log rate on the logarithmic branch.
The diagnostic speed allowance is $10^{-8}$ m/s, 1% of $V_0$.
All 24 selected temporal comparisons fail the force test. Two comparisons
involving the single short step also fail the rate test. The 25th,
a normal refinement at fixed clocks, passes both. Between free 16 and
32 the worst common endpoint differences on newborn keys are
1.23e−46 m/Pa in $C$, 7.31e−39 m in $D$, 5.97e−41 m in $Cf$,
7.25e−39 m each in $U$ and travel, 1.22e−14 s in age and 1.81e−28 m/s
in diagnostic rate. Age differences below a binary64 spacing around
1 s are invisible in the portable traces. These small absolute history
differences cannot qualify division by a small $C$.

**Mechanism.** With pair duration $2h$, the update gives
$U_m=U_n+hV_m$ and $U_e=U_n+2hV_m$. Eliminate slip to obtain

$$
 C_e f_e=2 C_m f_m-C_n f_n+(D_e-2D_m+D_n).
$$

Set both old moments to zero on formation. For $\bar Z=D/C$ on
positive sections, split the last difference into
$(C_e-2C_m+C_n)\bar Z_m$ and
$C_e(\bar Z_e-\bar Z_m)+C_n(\bar Z_n-\bar Z_m)$, omitting the
absent old term. This separates curvature in compliance from changes
in the effective drive per compliance. The following native ASPECT
terms are recomputed at 65 digits and divided by $C_e$ in Pa.

| Pair, key 1304 | Twice midpoint | Negative old | Compliance | Drive ratio | Endpoint |
|---|---|---|---|---|---|
| Single step | 1.050 | 0 | −6,855,578 | 39,667 | −6,815,910 |
| 16, step 1 | 0.0349 | 0 | 5,795.88 | 2,479.20 | 8,275.11 |
| 16, step 10 | 2.315 | −911.56 | 1,437.58 | 611.67 | 1,140.00 |
| 16, step 11 | 2.911 | −873.49 | −107,543.65 | 579.58 | −107,834.65 |
| 16, step 12 | −0.0506 | 107,834.65 | 0 | −0.000275 | 107,834.60 |
| 16, step 16 | −0.0506 | 107,834.44 | 0 | −0.000275 | 107,834.39 |

The first mismatch excites the mode. A larger kick occurs when growth
stops within pair 11. $C_n,C_m,C_e$ are 1.83389, 2.11587, 2.39342
times $10^{-51}$ m/Pa there. The last value stays fixed. The old
moment then reverses the sign at each step. In the five subsequent
pairs (2.4414 ns), amplitude drops by just 0.26 Pa. Persistence is a
lower bound over this window. The worst normalized signed identity
error on 196 high-precision checks is 8.60e−17. The result is consistent
with the solved equations.

**How much does this matter?** With $\tau=(GZ-Rf)/(1+H)$ the
normalized reaction is surface variation minus the sum of
$W N_i H'\tau^2/(2G m_i)$, where $m_i$ is the Cartesian phase mass
including $K_f$. For each shared time hold $u,d$ fixed and replace
the new forces by those from the other clock. Add the exact change
in that quadratic term using $\delta\tau=R(f-f_{\rm other})/(1+H)$.
This is a conditional sensitivity test. It does not solve a new coupled
equilibrium.

* At 5742.1875 ns, row 3768 on free 16 has margin +9.80252e−8.
  The free 8 forces change it by −9.90834e−8, leaving −1.05817e−9.
  Row 4007 reverses too. Using free 32 instead leaves +1.22797e−7.
  The actual free 8 and 32 margins are positive. Both directions
  between 8 and 16 exceed the half-margin allowance on both rows
  at 5740.234375 and 5742.1875 ns. The analogous 16 and 32
  substitutions stay below 0.318 of the margin on the sampled clocks.
* In the row 3768 substitution above, contributions at keys 1228, 1229,
  1222 and 1223 to the change on 3768 are about +2.079, +2.021,
  −1.988 and −1.831 times $10^{-6}$. Cancellation matters. Key 1304
  alone changes its held tip reaction by at most 2.90e−14 over the
  tests. All 24 keys exclusive to the larger set together change
  a held tip by at most 6.64e−11. The largest local oscillation
  does not identify the keys controlling the switch.
* No matched substitution reversed an adjacent blocked row. The
  smallest resulting blocked margin is 0.39435. Replacing the endpoint
  force by the same pair's midpoint value is a different, deliberately
  adverse diagnostic. On the 12.37542 ns smaller set it takes the
  least blocked margin from +2.49e−6 to −0.00350. Even the worst-case
  independent ±822 Pa envelope can exceed a small tip margin. Neither
  perturbation is accepted as a physical trial.

**Use of the diagnostic.** The ordinary Simulator reaches
`GrowingFault::advance_step`, the stationary growth solve and
`Growth::attempt`. The two equilibria use the same immutable parent,
with $d_n\le d_m\le d_e<1$. The section's signed asinh resistance
includes damping. Age solves $\dot\theta=1-|V_m|\theta/D_c$ at
each elapsed duration from the incoming age, 1 s at birth. Travel
adds $2h|V_m|$. Friction and radiation use $V_m$ and the signed
slip increment. The endpoint force enters stress, phase reactions,
the accepted pair and the polarized work check. The next pair
inherits slip, age, obstacle and variation. The old moment in the
identity is implicit in the inherited slip.

The growth solver computes the instantaneous inverse rate only after
equilibrium. The material publishes both stages after acceptance.
The finite seed observer writes the endpoint rate. All 27,528 station
outputs on 130 accepted steps retain established key 1185 as fastest
(about 4.19 m/s). A newborn-only peak of 0.305 m/s in the single native
step corresponds to a maximum actual midpoint slip of just 1.18e−37 m.
The independent 10.50 ns control reaches 1.38 m/s at the endpoint.
These spikes can mislead a local observer. Neither the prescribed
loading nor window partition uses them to select the next step.
`StationaryState::rates` supplies midpoint rates to the separate optional
RSF controller and `ages` returns endpoint ages. That controller assumes
matching index sets and was inactive. No qualification for it across a
membership change follows here.

~~~text
include/aspect/material_model/phase_field_fault/stationary_cut_history.h
source/material_model/phase_field_fault/stationary_cut_history.cc
source/simulator/solver/stationary_growth.cc
source/material_model/phase_field_fault.cc
source/time_stepping/fault_rsf.cc
benchmarks/growing_fault/finite_seed/loading.cc
refactoring/phase-field-fault/results/aspect-curved-entry/EQUATIONS.md
~~~

## Physical checks, replays and cost

Cold restores checked the physical payload before use. Slot 05 is
step 100 with 64 active and no pending keys. Slot 07 is step 102
with the same active set, 196 permissions and two limiting rows.
The latter metadata names step 103 and the **proposal** at 5.75 µs.
The accepted fault clock supplies the physical origin. Restored records
match the original 88,424 or 88,622 extended values exactly. The first
unconsumed proposal is rejected in every cold run. The pending restart
first tries the original long 236-station branch, then starts again from
the same low. The free runs also reject the crossing proposal. The
accepted low contains no new ages.

The four free replays (8, shifted 8 and 4 on one rank, 4 on two)
rechecked 354,092 repeated values each. The original search low has
a minimum 1.89e−15 to 2.09e−15 here, above the corrected reconstruction
spread of about 2e−16. The original 20C.2 record's comparison within
its old spread is specific to those data. The unchanged interior
selection shifts the clock back 1.74e−19 s. Both evaluations of the
selected low are positive near 1.00e−13 and below 2e−9. High minima
are negative, approximately −2.20e−9 to −1.10e−9 on the closest probes.
Both bracket fractions are below 2e−6. The independent FE searches
also pass their original low/high tests. No changed sign tolerance
is needed.

| Worst check | Native, 260 stages | Independent, 1,362 stages | Bound |
|---|---|---|---|
| Unrestricted KKT ratio | 0.6803 | 0.9533 | 1 |
| Projected obstacle residual | 1.63e−13 | 2.29e−13 | 5e−10 |
| Momentum / divergence | 6.35e−21 / 1.46e−23 | 1.67e−21 / 4.10e−23 | 1e−13 each |
| Section / temporal identity | 1.02e−12 / 3.70e−15 | 9.89e−15 / 9.84e−15 | 1e−11 each |
| Signed law (Pa) | 1.80e−7 | 2.25e−7 | 1e−4 |
| Age (s) | 5.42e−20 | 1.36e−20 | 1e−13 |
| Slip or travel (m) | 8.27e−25 | 8.28e−25 | 1e−15 |
| Inventory (m) | 5.60e−21 | 7.08e−20 | 1e−15 |
| Wall / work identity (J/m) | 1.41e−13 / 1.02e−11 | 2.91e−13 / 1.24e−11 | 1e−9 each |

All 72 restricted or repeated native stages passed the eligible-row
checks, including the negative blocked witnesses. Each accepted native
pair also had an independent FE solve at the native parent and duration.
Maximum differences were 0.000496 Pa in force, 0.000816 Pa in spring
stress, 1.11e−10 m/s in speed and 6.40e−14 J/m in energy. Independent
histories from their own parents agree on all 260 corresponding clocks
within four spacings, with matching masks, maximum clock or birth
difference 3.39e−21 s, force 0.000482 Pa and energy 3.81e−11 J/m.
One and two ranks agree through the pending 8 and free 4 replays on
all 34 stages, including keys, origins, masks and targets. Maximum force
difference is 3.23e−5 Pa and normalized phase difference 4.07e−14.

Check wall work from both reactions and the rotated resultant. Subtract
the changes of bulk, cohesive and fracture storage, signed friction
and radiation. The **raw defect** reaches 2.04e−9 J/m in ASPECT
and 8.96e−8 J/m in FE, including the nominal continuation. The
identity bound applies to the error against the independent polarized
expression in the 20C.2 equations. On free 8, 16, 32 the cumulative
defect falls from 4.88e−10 through 1.25e−10 to 2.73e−11 J/m on about
264.36 J/m of input. The maximum native ledger difference is 1.15e−11
J/m.

| Native window | Ranks | Accepted / discarded | Pairs | Corrections / factorizations | Wall / CPU (s) |
|---|---|---|---|---|---|
| Single | 1 | 1 / 1 | 2 | 26 / 27 | 21.5 / 21.3 |
| 8 | 1 | 8 / 1 | 9 | 89 / 93 | 77.3 / 77.0 |
| 8 | 2 | 8 / 1 | 9 | 89 / 93 | 59.6 / 118.5 |
| shifted 8 | 1 | 9 / 1 | 10 | 98 / 102 | 91.4 / 91.1 |
| 16 | 1 | 16 / 1 | 17 | 159 / 165 | 151.1 / 150.5 |
| shifted 16 | 1 | 17 / 1 | 18 | 169 / 176 | 173.9 / 173.2 |
| to 5.75 µs, 8 | 1 | 8 / 1 | 9 | 110 / 116 | 111.5 / 111.1 |
| to 5.75 µs, shifted 8 | 1 | 9 / 1 | 10 | 119 / 125 | 122.3 / 121.8 |
| free 4 | 1 | 9 / 2 | 20 | 118 / 120 | 99.5 / 99.1 |
| free 4 | 2 | 9 / 2 | 20 | 118 / 120 | 76.9 / 153.0 |
| free 8 | 1 | 17 / 2 | 28 | 163 / 167 | 146.7 / 146.2 |
| free shifted 8 | 1 | 19 / 2 | 30 | 168 / 173 | 170.5 / 169.7 |

One numerical thread per rank. Direct solves, 1,426 corrections and
1,477 factorizations including localization. Worst reported true and
condensed free residuals 1.98e−14 and 3.81e−13 (condensed bound
8e−13). Peak reported child RSS 829,732 KiB on one rank and 605,012
KiB on two, a per-process high water mark. The native wall times sum
to 1,302 s with overlap. These are single measurements under shared load.

The independent ramp through the nominal control cost 51.6 s. The short
1, 8, 16, 32 and 64 continuations took 2.72, 9.86, 18.76, 35.61 and
68.42 s with 11, 77, 149, 296 and 590 corrections. Shifted 64 took
71.08 s and 595 corrections. Free 8, 16 and 32 took 16.55, 28.41
and 44.14 s with 21, 37 and 68 attempted pairs. New full ramps with
normal and strike refinement took 66.7 and 62.8 s and up to 1,132,436
KiB. Audits are separate. Neither increased cost nor the excellent
residuals establish temporal resolution.

## Separate scalar investigation

Solve $U'=V$, $D=U+Cf(V,\theta)$ with the same signed asinh law,
$\sigma=6$ MPa, $a=0.0137$, $b=0.0156$, $\mu_0=0.75$,
$D_c=1$ µm, $V_0=1$ µm/s and $\eta=4203173.4$ Pa s/m.
There is no phase or global equilibrium feedback in this control.

* **Affine drive, positive fixed profile.** At $\theta=1$ s and zero
  velocity the frozen tangent $K=\sigma a\exp(\mu_0/a)/(2V_0)+\eta$
  gives $CK=5.862\,10^{-17}$ s for $C=2.393\,10^{-51}$ m/Pa.
  With $z=\Delta t/(CK)$ the exact perturbation factor is $e^{-z}$,
  midpoint gives $(1-z/2)/(1+z/2)$ and TR-BDF2 gives
  $[B(1-\gamma z/2)/(1+\gamma z/2)+1-B]/(1+\beta z)$,
  where $\gamma=2-\sqrt2$, $B=1/[\gamma(2-\gamma)]$ and
  $\beta=(1-\gamma)/(2-\gamma)$. At 16 steps the numerical factors
  are −0.999999520 and −5.80e−7. The full nonlinear steady affine
  drive $D=Cf(V_0,1)+V_0t$ reproduces constant force. Changing only
  initial slip by $-1000 C$ excites an alternating ±1000 Pa endpoint
  error for all 16 steps. Its midpoint error stays below 1e−27 Pa.
* **Growing profile.** Put $x=t/(7.8125\,{\rm ns})$,
  $r=\min(x/0.65,1)$, $C=2.393\,10^{-51}r^2(3-2r)$ m/Pa
  and $U=C(58.2\,10^6+10^5 x)$ m. Differentiate for $V$ and use
  the age integrating factor with initial age 1 s. Construct the drive
  from the exact solution. The regular right limit is zero velocity.
  No old force is needed. For the smooth order check take constant
  $C=3\,10^{-44}$ m/Pa and replace $x$ in the load by $x+x^3$.
* Integrate $f\,dD-f^2\,dC/2$ and compare it with the change in
  $Cf^2/2$, friction and radiation per area. On the exact trajectory
  integrate the latter losses by split 16 and 24 point Gauss rules.
  Their work estimates differ by 1.71e−60 J/m² on the smooth control
  and 8.52e−109 on the growing control. Use midpoint velocity for
  the exact constant-rate age update. For TR-BDF2 apply trapezoidal
  then BDF2 to both slip and age, with the corresponding stage
  differences in $C,D$ and weights for work and travel.

| Growing profile, 1,024 steps vs exact | Midpoint | TR-BDF2 |
|---|---|---|
| Peak / final endpoint error (Pa) | 2.909e7 / 131.7 | 7.69e−4 / 6.31e−48 |
| Peak endpoint speed error (m/s) | 5.55 | 3.14e−38 |
| Peak slip error (m) | 4.71e−49 | 1.84e−54 |
| Final age error (s) | 1.44e−40 | 7.39e−45 |
| Travel error (m) | 1.44e−46 | 7.39e−51 |
| Work error (J/m²) | 1.06e−49 | 5.12e−50 |
| Work balance defect (J/m²) | −2.20e−47 | −1.54e−49 |

The exact growing work is 1.12509e−43 J/m². Refining from 512 to
1,024 gives approximately fourfold reductions of final force, age,
travel and work errors for both methods on the smooth fixed profile.
At the growth corner the peak error is nonmonotone. The midpoint final
error even rises from 61.1 to 131.7 Pa while the large startup peak
persists. The scalar experiment supports testing a stiffly damping
method. It cannot settle the coupled phase constraints, history at
activation, variable stages or their work identity.

**Next scientific decision.** Compare a damping treatment through
formation and the later loss of growth on a bounded coupled patch,
with a fresh derivation of its obstacle stages, age and work. Include
the sign witness and a smooth second-order control. A single startup
step can miss the later excitation at the freeze. Keep the present
solver unchanged pending that comparison.
