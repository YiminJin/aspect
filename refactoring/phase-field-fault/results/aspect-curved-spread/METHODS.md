# Reading the experiment

The equations and acceptance tests are the ones in the adjacent
[replay contract](../aspect-curved-replay/PLAN.md). This investigation
changes observations, clocks and the length of the private experiment.
It leaves the installed simulator, material law and input defaults alone.

## State, stages and work

The finite seed is on the same rising guide with fixed curvature
parameter 0.08. The shear stress boundary lift uses
\(S(t)=82\,\mathrm{MPa}\,t/(8\,\mu\mathrm{s})\). Use the 36 × 24
Q2/Q1 Cartesian mixed grid with homogeneous wall corrections and the
pressure pin. Compare pressures after removing the mean. The phase
uses nine Bernstein coefficients per cell and zero exterior rows.
Use the existing penalty, normal quadrature, capacity and area factors.
At material foot i,

\[
 Z=Bu+(S/G)\cos(2\vartheta),\quad
 F=H/(1+H),\quad \tau=(GZ-R f_i)/(1+H),\quad A=H\tau/G,
\]
\[
 C_i=I_i(FR)/G,\quad D_i=I_i(FZ),\qquad I_i(A)=D_i-C_i f_i=U_i .
\]

Here \(G=80/3\) GPa and \(H\) is the same rational degradation law
as in 20C.8. The quantity \(C_i\) is a compliance in m/Pa, \(D_i\) is the elastic driving
displacement in m, \(R=J^{-2}\) and \(I_i\) uses the reciprocal
normal Jacobian. Use the physical area measure for equilibrium,
stored energy and fracture drive. Keep every term in the reaction
\(r=\Gamma_d-N^T W H'\tau^2/(2G)\), including intact material.
Use the previous accepted d for the internal obstacle and the
internal d for the final obstacle. Preserve \(d_n\le d_g\le d_e<1\).
Held reactions must be nonnegative within the original physical
tolerance. Test virgin minima separately with their strict sign.

Each live section carries its own signed slip U, age θ and absolute
travel L. The traction f in Pa includes radiation. Report the
difference between the resistance at +1 µm/s and the actual f.
Use the observed instantaneous age in both terms of the comparison,

\[
 f(V,\theta)=\eta V + \sigma a\,
 \operatorname{asinh}\left[\frac{V}{2V_0}
 \exp\{(\mu_0+b\log(V_0\theta/D_c))/a\}\right].
\]

Use \(\sigma=6\) MPa, \(a=0.0137\), \(b=0.0156\), \(\mu_0=0.75\),
\(\eta=4\,203\,173.4\) Pa s/m, \(D_c=1\,\mu\mathrm m\) and
\(V_0=1\,\mu\mathrm m/s\).
At the two physical times \(t_n+\gamma\Delta t,t_n+\Delta t\),
integrate \( (V,1-|V|\theta/D_c, |V|) \) with weights
\(\Delta t(\alpha,\alpha)\) on n,g and
\(\Delta t(\beta,\beta,\alpha)\) on n,g,e. Here
\(\gamma=2-\sqrt{2},\ \alpha=\gamma/2,\ \beta=1/[2(2-\gamma)]\).
Use the same weights for wall power, frictional power \((f-\eta V)V\)
and radiation \(\eta V^2\). The last two are per area. Integrate
with ds to obtain J/m. The endpoint alone advances the cumulative
ledger. Work totals carry the original 5.71875 µs reference. The
section increments and the per-area work series begin at 5.75 µs
or each section's own later birth. The phase observation is the
maximum change along the section at fixed normal quadrature points.
Use each solver's own phase reference.

## Solve, check and publish

The ordinary private ASPECT route enters
Simulator::solve_coupled_fault_newton, GrowingFault::advance_step and
the stationary growth system. The finite-seed plugin supplies its
material and geometry. The private replay binds the actual FE rows
and material history at the first nonzero solve. The outer input's
end time ends that harness. All physical times reported here come
from the TR-BDF2 pairs. See [the small instrumentation patch](records.patch)
and the original [native stage equations](../aspect-curved-replay/trbdf2.h).
For the normal parent and assembly path see
[the material history](../../../../include/aspect/material_model/phase_field_fault/stationary_growth.h)
and [the stationary system](../../../../source/simulator/solver/stationary_growth.cc). No reference state or mask for a future stage
enters the native solver.

[The independent driver](advance.py) uses the Cartesian coupled
FE equations, stores each rejected proposal, and rebuilds both
stages against the uncondensed residuals before publishing. Check
equilibrium, divergence, the pressure gauge, connected damage, KKT,
projection, blocked and exterior rows, positive capacity, the signed
law, age, slip, travel, variation, displacement inventory, slope,
material limits, the independent wall reaction and the polarized
work identity. A small identity error quantifies agreement with the
discrete energy identity. Preserve the raw residual, obstacle work
and numerical remainder separately. The identity need not make the
raw residual zero.

[The permission check](common.py) intersects the ties at the
nonnegative low and negative high. Repeat with independently
reassembled rows. Require the same ties, internal sign and low
above its reassembly spread. Recompute the permitted union by
incidence, excluding every already live section. At that low,
the extra sections have no live state yet. Use the right limit
θ = 1 s with zero slip, travel and incoming rate when they form.
The subsequent stages must have positive C and an immutable origin.
[The veto and cold tests](formation20.py) compare all fields, including
point variation and both sets of reactions. The [native check](native_audit.py)
rebuilds a separate history and validates its permissions, lower rows,
physical powers, per-step and cumulative work against the stored ledger.

## Accuracy questions

* Use binary64 physical times and long double fields. Keep exact
  clock equality in the regenerator. Replaying the listed physical
  times is a separate operation. Independent localization can have
  slightly different times. Report the differences even if small.
* The two FE inputs retain the nominal 32 and 64 histories of the
  earlier activation. For each 50 ns block, 32 equal pairs give a
  1.5625 ns step. The nested schedule takes a full step to each
  nominal internal time and another to each endpoint. It has 64
  pairs with unequal durations. The shifted **history** uses these
  same requested clocks from its independent 20C.7 state. New
  permissions are localized independently. A local refinement
  repeats the nested split from a fixed accepted state. No internal
  stage is used as a parent. Count additional lows separately.
* [Common comparisons](comparison.py) use only equal physical times.
  Measure immediate movement and net growth since the previous
  common observation. A smooth span has no change of row motion
  on either trajectory, including the intervening stages. Preserve
  all signs. For a joint hold compare the gap to the smaller positive
  reaction. For a substitution replace the full vector of post-seed
  forces, keeping phase and displacement fixed. Use the difference
  of squares \(\Delta\tau(2\tau+\Delta\tau)\) in each direction.
  The original substitution score uses affected rows. Check the
  minimum over every held row as well, including zero perturbations.
  Zero or negative tested margins have no finite relative score.
  The half-margin bound is 0.5. Same-history, same-clock native
  comparisons require identical movement and support.
* A shared observation may have different preceding times. In
  [coverage](data/summary/coverage.csv), `paired` counts only
  observations for which parent, internal and endpoint times all
  match exactly. In [the scores](data/summary/scores.csv) the
  `paired_` columns give the counts, maxima and failures on this
  subset. The `outside` counts apply only to metrics with a listed
  scale. For changes in motion or support, use `positive` and the
  [failure list](data/summary/failures.csv.gz). All prescribed
  ASPECT versus FE observations must meet the clock condition.
  Keep the full intersection for assessing timestep effects,
  even when the stage or duration differs.
* The time accuracy scales are 822 Pa and \(10^{-8}\) m/s on all
  stations, with two additional rate scores permitting
  \(10^{-8}+\epsilon\max(|V_1|,|V_2|)\) m/s on the original seed
  only, for ε equal to \(10^{-4}\) and \(10^{-5}\). Preserve 1 ns
  event timing and the 1% established-slip check. For the latter
  include both old tips and all other original seed sections. Take
  the signed slip increment to the common end of each comparison
  from its shared start and separately from each pair of corresponding
  permissions. Compare the difference to the right increment in
  magnitude. Keep failures of
  the rate, traction, support and margin checks separate from the
  lengths and travel observations. A grid comparison supplies a
  measured difference. It cannot bound all discretization errors.
* [The spatial reduction](reach20.py) integrates signed arclength
  from the centre. It compares orders 32 and 64 and the full sum of
  ds. The original seed footprint extends 83.333333 mm per
  side. The initial obstacle radius is 78.125 mm. Both flat extensions end at 93.75 mm. The
  curved part ends at |x| = 250 mm. Count each occupied quadrature
  weight once and report the furthest actual station, next station,
  number of disjoint runs and the connected length from the centre.
  The observation interval for a threshold is bounded by the last
  below and first at or above, without interpolating a front.

## Reading the retained data

The [campaign](data/campaign.csv) gives each run, its observation
origin and its first and last 50 ns blocks. An @ prefix denotes the
single-rank C++ replay. A free run asks for the target grid without
the inserted low. FE local controls begin with the named source's
complete pair and ledger on the left boundary of the first block.
Every local travel increment in the figure still uses the section's
own 5.75 or later reference. New damage is the pointwise phase
difference from 5.75 sampled on the section and then maximized
over its normal.

[Blocks](data/blocks) contain the ordered fields for both stages.
Use `trace` from [common.py](common.py) to read an archive.
The first axis is time and the second follows `keys`. Time is in s.
C is in m/Pa, D in m, f in Pa, V in m/s, θ and birth in s, slip
and travel in m, change dimensionless and friction and radiation
in J/m². Birth is infinite on columns still outside the support.
The five masks describe instantaneous positive movement, positive
phase, negative solved reaction, negative independently assembled
reaction and a held row at or below its physical allowance on either
evaluation. Each spans 7,776 coefficients. Stage records contain
all physical tests, individual work terms and cumulative values.
The endpoint work ledger includes every section and the area sum.
The reaction and drive tables use the row mass as normalization.
Locations and weights in [the guide](data/sections.csv) are in m.
In [the summaries](data/summary) regions and levels give end-of-block
observations. The same tables in each block include every internal
and endpoint observation. In a stage record, grant is an attribute
of the **pair** and is repeated on both rows. Only acceptance of
the low at its endpoint issues the permission. The following
pair's two rows give the number added, and the new origin belongs
to the preceding low. [Motion by cohort](data/summary/cohort_motion.csv.gz)
lists each birth separately on both sides. A positive capacity
and an increase in the number of live keys do not by themselves
imply any minimum amount of motion.

All history values use a lossless byte permutation for storage.
The mirrored predictor is reversed before reading. The travel
column reuses the slip column only on arrays for which every value
and sign bit agreed. The writer verifies the inverse before the
archive is used. Held masks include the original signs even for
reactions near zero. Full pairs at selected boundaries and around
entry, the accepted native checkpoints and the rejected probes are
[retained separately](data/states). The [portable check](verify20.py)
rebuilds the permission signs from those full fields and recomputes
the travel and work with the trapezoidal and BDF2 identities.
The [scoring pass](score20.py) recomputes common times, the rate
and force errors, net movement from the union of instantaneous
masks, and the set of samples meeting each descriptive level.
[Coverage](data/summary/coverage.csv) lists shared stages and
counts omitted from each side because their clocks differ.
[Membership](data/summary/agreement.csv) reports differences by
level on each side of the bend, plus columns prefixed by `all_`
that include the seed and flat. The `maximum` field gives a
difference in travel increments divided by Dc. For `fraction`
divide the difference at a bend key by the nearer distance from
the two travel values to the probe. Report the largest such ratio
per side, block and level. An exact hit gives no finite ratio.
The raw bracket comparison, native replay and all-pair reassembly
remain reproducible with the [run commands](RUN.md).

### Unequal localization times

[The search trace](localization.py) uses the original FE locator
from the independently accepted FE pair before the permission.
It records the refused proposal and the successive endpoint
estimates, with both stage minima. Each native search writes its
own candidates to the original run log. The index follows the
order of the trials and is deliberately separate from the
comparison of accepted states. Search probes can differ even if
the accepted times are identical.

Whenever an accepted stage clock differs, keep the comparison of
equal physical times on the two independently generated trajectories.
Additionally, restore the two accepted parents immediately before
the decision and give the FE solver just the native accepted
**endpoint times**. It constructs the internal times, tests the
low, solves a fresh high from the same parent and intersects the
virgin ties. It neither reads the native grant for that operation
nor uses native fields to start its nonlinear solve. Compare both
solved stages and all remaining stages of the interval with the
native dumps, including independent work and half-margin checks.
This additional prescribed-time calculation is a different test
from exact equality of the freely generated clocks.

### Brief stops and the force substitution

The [motion changes](data/summary/switches.csv) give the last
observation in the previous state and the first observation in
the new state. The event number orders changes on one row. We
keep the ordinal difference even when the programs see different
sequences of holds and releases. A timing verdict based on event
number is then ambiguous. The field `matching_sequence` distinguishes
these rows and `within_ns` is blank there. The original formation
timing gate in [the transfer table](data/summary/transfer.csv)
uses the actual matched sets of newly admitted station identities.

[Direct reaction witnesses](data/reactions.csv) cover every failed
FE comparison of held margins. Starting with the stored displacement,
phase and force fields at the exact common clock, recompute the
fracture derivative and driving force separately with the explicit
bulk strain and the quotient expression for τ. Exchange all
post-seed section tractions, retain the seed forces, and repeat
the complete drive assembly. This independently checks the
subtraction of squares used in the main comparison. See
[the direct check](balance20.py) and the earlier
[independent term calculation](../aspect-curved-replay/forecast.py).

A row belongs to the substitution test on the side where it is
held. A joint comparison requires both sides held. Each row of
the witness table fails at least one half-margin test and lists
the two actual and substituted reactions normalized by phase
mass. A blank ratio means that the corresponding test does not
apply to that row. No substituted state enters a solve. A negative
substituted reaction shows that a traction change at fixed phase
and displacement could undo a hold. It is not a negative reaction
in an accepted state.
