# Equations, measurements and limits of the comparison

## One accepted history

Only the clock selection changes. The 20C.4 weak form and the 20C.5
independent reassembly are the specifications for this experiment.
The plane has 36 × 24 Cartesian cells, a prescribed rising trace, Q2
displacement with the shear lift on all walls, pinned Q1 pressure
and nine DG2 Bernstein coefficients per cell with AT1, symmetric
interior penalties and exterior zero. The lift corresponds to
$S(t)=82\,\mathrm{MPa}\,t/(8\,\mu\mathrm{s})$. All solver inputs use SI.

With the original corrected normal rays use $W=w_s w_z J$ in the
area integral and $I(X)=\sum_z w_z X/J$ on a section. Put $P=J^{-2}$,
$Z=Bu+(S/G)\cos(2\vartheta)$, $Bv=2t\cdot\epsilon(v)n$,
$F=H/(1+H)$, $\tau=(GZ-Pf)/(1+H)$ and $A=H\tau/G$. Each stage solves
the scaled mixed balance $K(u,p)-B^T W A=0$ including incompressibility,
$U=D-Cf$ with $U=I(A)$ and $D=I(FZ)$ in metres, $C=I(FP)/G$ in m/Pa
and signed resistance $f$ in Pa. The original phase residual is
$r=\Gamma_d-N^TW H'\tau^2/(2G)$. The sign convention gives zero
reaction on moving rows and nonnegative reaction at the obstacle.
Report $R_i=r_i/m_i$ with the original lumped row mass and normalized
tolerance $2.4\,10^{-13}$. Use $d_n\le d_g\le d_e<1$. A positive
increment is tested strictly in the original extended precision.

For $y=(U,\theta,\ell)$ use $k=(V,1-|V|\theta/D_c,|V|)$. Write
$\gamma=2-\sqrt{2}$, $\alpha=\gamma/2$ and $\beta=1/[2(2-\gamma)]$.
At $t_g=t_n+\gamma h$ and $t_e=t_n+h$ the updates are

$$
y_g=y_n+\alpha h(k_n+k_g),\qquad
y_e=y_n+h[\beta(k_n+k_g)+\alpha k_e].
$$

The complete stage return uses its implicit age in the signed asinh
resistance including radiation and the total derivative. No previous
force is supplied to this return. At a gate crossing the original
restricted low and high solves are repeated, their ties checked and
permissions obtained from the intersected cells. The grant carries no
slip. Positive capacity forms a key, with right limit age 1 s and
zero speed at the low. Origins persist. The transfer and all key
histories, including the pointwise total variation of $A$, are rebuilt
from the immutable parent. The incoming internal stage is a predictor.
Only a complete accepted pair changes the history.

## Call path and independent checks

The Python experiment calls the previous `Unpredicted.trial` on
loading or `Coupled.trial` on activation. They share the same
equations, with different Newton initial guesses. `Run.event` and
`locate` own formation. `PathRun.accept` and `load_ramp` consume both
stages. `Observer.check` reconstructs the uncondensed equations,
including the intact cells, and calls `physical` and `power`. It
independently checks the original phase rows, mixed equilibrium, gauge,
inventory, direct point variations, signed law, positive slope, key
membership and birth, history in both Butcher and BDF forms, wall
reaction and polarized energy identity. There is one numerical thread
per process and no distributed assembly. The ASPECT call path remains
outside this experiment.

~~~text
refactoring/phase-field-fault/results/aspect-curved-trbdf2/PLAN.md
refactoring/phase-field-fault/results/aspect-curved-trbdf2/stages.py
refactoring/phase-field-fault/results/aspect-curved-trbdf2/experiment.py
refactoring/phase-field-fault/results/aspect-curved-trbdf2/audit_tr.py
refactoring/phase-field-fault/results/aspect-curved-timing/timing_audit.py
refactoring/phase-field-fault/results/aspect-curved-entry/entry_limits.py
refactoring/phase-field-fault/results/aspect-curved-overnight/fe_stream.py
refactoring/phase-field-fault/results/aspect-curved-overnight/rollback.py
refactoring/phase-field-fault/results/aspect-curved-overnight/intervals.py
~~~

The ledger sums endpoint work only. An internal-stage observation
adds just the partial work from the same parent. Signed slip and
travel are integrated with section lengths, local variation with
area weights, giving m² per unit out-of-plane length. External work,
friction, radiation, phase obstacle and numerical terms are J/m.
Friction integrates $(f-\eta V)V$ and radiation integrates $\eta V^2$.
With $E$ the bulk, spring and fracture sum, the raw defect is
$W-\Delta E-Q_{\rm fr}-Q_{\rm rad}$. The signed numerical term is
minus this defect minus the obstacle term. The independently polarized
identity tests this accounting. Its tolerance is not a bound on the
size of a time integration error.

## Loading and sampling

Each run starts at zero and hits all 100 original loading knots. The
first 23 intervals of the old targeted r8 are replayed separately.
The pilot compares one full and two half steps with the same parent,
then advances the two halves. Its grade is a rounded square-root
allocation from discrepancies in force, scaled rate, age, signed
slip, wall work, friction, radiation and reaction. A switch requests
at least eight pieces. The preceding interval receives at least half
the next count. The cap is 64. The independent 0.31 placement retains
every physical knot. These are cost heuristics. Qualification always
uses independent histories. Higher selective levels use the preceding
full-path comparisons according to the recorded grid.

Match actual clocks within four binary64 ulps. Internal stages of
nested timesteps generally do not coincide. Record stage-specific and
combined per-key maxima separately. Endpoint probes solve a fresh pair
from an earlier reference checkpoint. Never interpolate forces or phase.
A large force difference is split by averaging the two orders of
changing age and rate in the signed law. This gives an exact additive
decomposition up to stored rounding. It isolates the direct law
sensitivity. Age can also affect the history leading to that rate.
A second check uses $\Delta D-\bar f\Delta C-\Delta U=\bar C\Delta f$.

Measure the old absolute speed bound on all keys, and two prospective
local bounds $10^{-8}+\epsilon\max(|V_1|,|V_2|)$ in m/s on established
keys only. Slow means the larger speed is at most $10^{-4}$ m/s, where
the two terms of the looser bound are equal. Count reversals in each
history separately from opposite signs in comparisons. The diagnostic
excursion ceiling is $0.43D_c/(\alpha\max|V|)$. The two central maxima
are compared against each other and against the largest remaining rate.

## Activation and retry

The pending experiment preserves its 7.8125 ns interval from a
midpoint low. Free paths preserve the two original intervals between
5.71875 and 5.75 µs. On each free path independently search for
permission. Never align wall clocks by subtracting event times.
Report delays separately. Use key 1217 for the published established
increment, both over the full continuation and since its own low.

* `old` is the published depth-four sign-change retry, enabled after
  formation. The entire mask of 7,776 coefficients is monitored even
  while the rule is disabled. `g` and `u` look at the incoming, internal
  and end increments, also before permission. They defer publication of
  one pair, scout the next interval and, if needed, one nominal neighbor.
  They recursively inspect changing leaves to the same depth. A
  permission crossing always takes its own search.
* `g` subdivides changing leaves and their predecessors. `u` covers
  the group and a leaf width of padding on either side with a uniform
  fine grid, limited by the transaction boundary. A whole committed
  checkpoint precedes the first discarded leaf. Nothing from the
  discarded suffix is republished. The suffix is solved again on one
  grid for the entire FE system. The suffix number is the subdivision
  factor. The placement letters a, b, v and q denote 0, 0.5, 0.37 and
  0.23. The additional x test uses 0.41.
* `p` tests a collective extrapolation of slowing growth during grouped
  rollback. `c` limits its horizon using the changed leaf spacing.
  The separate extension record gives the derivation, the failed
  coarse-gap control and the frozen constants. Declining held reactions
  and slowing positive increments are also recorded on the original
  path. No switch time or coefficient index enters the retry rule.

Fresh reference solves use the pilot only to choose a region covering
both transitions with a buffer. Reference times are then uniform locally,
with independently evolved outer histories. No candidate enters a
reference event envelope. For each reflected tip, bound release by
the last hold and first movement and stop by the start of the last
positive increment and first hold. Form $[s_0-r_1,s_1-r_0]$ **within**
each path and only then take the outer envelope across like paths.
These are empirical sampling bounds. A thinner, undetected recrossing
remains possible.

## Which comparison failed

For a held tip the fixed-field stress test evaluates
$\sum_j (L_j+Q_j\delta f_j)\delta f_j$ on the 196 newborns, in both
directions, using the direct phase drive. Compare the absolute effect
with half of the receiving reaction. Preserve the all-row conservative
bound on the other held coefficients. The published coupled comparison
requires equal movement outside each reference bracket and
$|R_1-R_2|/\min(R_1,R_2)<1/2$ on joint holds. It also requires
positive overlap. Preserve the support, origin, peak, slip, force and
rate gates separately. Hybrid substitutions are sensitivity tests only.

The prospective test compares $d(t_1)-d(t_0)$ on **the same span**.
For spans touching the transition bracket record the missing growth,
sign and reaction separately. Negative differences from two unrelated
endpoint probes are unresolved. Recheck disputed spans with continuous
branches through both requested clocks, at finer spacing and tighter
Newton solves. Those paths contribute no event bounds. Compare the first
fully held increment, following pairs and final state outside the bracket
with the unchanged half-margin rule. Keep raw exceptions even if
a continuous measurement resolves the ambiguity. No positive lower
overlap, missed growth, unexpected extra switch or failed physical gate
can be waived by a favorable endpoint.

Store motion, signed reaction and positive-damage masks on every stage.
Retain extended phase values and reactions for active and near-active
rows. For distant held coefficients retain bins
$\lfloor8\log_2 R\rfloor$. Two bin numbers give an outward bound
$2^{(|b_1-b_2|+1)/8}-1$ on their relative gap. The initial short runs
without these bins have independent reconstructions from the original
checkpoints. The loading plots give actual discrepancies on the
retained stencil, with separate masks over every row. They do not
infer exact distant reaction differences from bins.
