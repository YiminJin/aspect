# What was measured

## Accepted state and balances

This stage uses the same independent 36 × 24 plane and corrected
rays as 20C.4. The original equations and SI contract are in

~~~text
refactoring/phase-field-fault/results/aspect-curved-trbdf2/PLAN.md
refactoring/phase-field-fault/results/aspect-curved-trbdf2/stages.py
refactoring/phase-field-fault/results/aspect-curved-trbdf2/experiment.py
refactoring/phase-field-fault/results/aspect-curved-trbdf2/audit_tr.py
refactoring/phase-field-fault/results/aspect-curved-entry/entry_limits.py
~~~

The external shear is $82\,\mathrm{MPa}\ t/(8\,\mu\mathrm{s})$.
Every proposal starts at the immutable last endpoint. Write
$\gamma=2-\sqrt{2}$, $a=\gamma/2$, $b=1/[2(2-\gamma)]$.
For $y=(U,\theta)$ with rates $k=(V,1-|V|\theta/D_c)$, solve at
$t_n+\gamma\Delta t$ and $t_n+\Delta t$ with
$y_g=y_n+a\Delta t(k_n+k_g)$ and
$y_e=y_n+\Delta t[b(k_n+k_g)+ak_e]$. Use signed slip and rate, and
integrate $|V|$ separately for travel. Initial age is 1 s at the
permission low. New history needs strictly positive capacity.
Every grant follows the original low/high re-solves and reflected
tie check. No post-processing operation prescribes a state.

At **each** stage the mixed FE balance uses the shear correction
$A=F(Z-R f/G)$, $F=H/(1+H)$, $Z=Bu+(S/G)\cos(2\vartheta)$,
with force density $f$ in Pa. The simultaneous return solves
$U=D-Cf$ with $D=I(FZ)$ in m and $C=I(FR)/G$ in m/Pa. Age is
eliminated implicitly in the signed law, including its derivative.
Phase rows are the fracture derivative minus
$N^T W H'\tau^2/(2G)$, $\tau=(GZ-R f)/(1+H)$. Each increment uses
the preceding physical stage as obstacle, $d_n\le d_g\le d_e<1$.
A moving row has zero reaction within the original tolerance.
Held rows require a nonnegative reaction. All reported tip reactions
are divided by the row mass. The original normalized tolerance is
$2.4\,10^{-13}$. Positive motion is tested in stored precision.
A positive capacity stays active however small it is.

The FE driver owns search and retry. The trial routine creates both
new stages before publication. The previous internal stage supplies
only a Newton predictor. There is no lagged force or independent
force transfer on this path. The observer reassembles the
uncondensed row, pressure gauge, divergence and mixed momentum,
inventory and pointwise variation, law, age, BDF history,
support, work and polarized defect of 20C.4. Outside the 260 possible
live keys, both damage and local history are checked to be zero.
Those samples contribute the intact drive, shear energy and wall
resultant. The observer checks this partition against the original
full reconstruction at both ends of each series. KKT and work checks
include every accepted stage and every newly computed diagnostic pair.
The original formation trials retain their own restricted equations
and low/high checks. A rejected proposal supplies no accepted history.

## Schedules and data dictionary

- `r1,r2,r4` use 1, 2 and 4 equal pieces of each original interval.
  `r8x` uses the original first 23 intervals, eight pieces through
  interval 54 and four thereafter. `r8` retains that early prefix
  and uses eight throughout the remainder. All five start at zero.
  Original breakpoints are exact. In the ramp table use stage 1
  and common 1 to select just the 100 original endpoints. Row and
  mixed-vector maxima there are raw diagnostics. The minimum blocked
  reaction is normalized. All other wall comparisons use physical
  fields, not a mixed pressure and displacement norm.
- `u,v` use aligned and half-shifted 15.625 ns slabs from 5.71875
  to 5.75 µs. `e,s` use the two placements over the 7.8125 ns
  pending restart. The integer is subdivisions per slab. Suffix
  `-4` limits recursion to four. `w64` reserves the 0.37 placement
  and uses depth four. Existing labels without a source prefix
  belong to 20C.4. The old free control has a different input.
- `a128,v128,a256,v256` independently integrate the entire short
  interval from the stated parent, with aligned or 0.37 shifts.
  Between the outermost depth-four flagged proposal boundaries
  plus one proposal on either side, replace the nominal lattice
  by uniform steps of at most 2 ps or 0.5 ps respectively. The
  shifted run offsets both lattices. The pilot supplies a region
  for sampling. The solver receives no release or cessation time.
- `deep_` restarts three nominal steps before the first flagged
  proposal, uses the original increment-change flag to depth eight
  and continues three steps beyond the last flagged proposal.
  Only this local calculation is charged. The timing table for these
  replays retains the permission of the actual earlier history.
  These share a prefix with their pilots. They supply a sensitivity
  test and cannot define an independent reference envelope.
- Every trajectory reports $[s_0-r_1,s_1-r_0]$ from its own release
  and stop brackets. The last held and first moving times give
  $r_0,r_1$. The start of the last moving increment and the next
  observed hold give $s_0,s_1$. The outer hull is taken **after**
  those differences. No alignment by origin enters the wall test.
  The intervals are empirical sampling bounds. Unobserved crossings
  shorter than the probes remain a possible source of uncertainty.
- Stage 0 is internal and stage 1 is the endpoint. Match within four
  binary64 ulps. For missing primary clocks, re-solve a complete
  pair from the preceding independent reference endpoint. Compare
  the probe endpoint without advancing the reference. Permission
  lows are compared as independently bracketed origins. Secondary
  placements use selected probes around entry, the two changes and
  away from them. The tables distinguish direct and probe matches.
  Changes in $U$ and age are in metres and seconds. Per-key peaks
  use each path's actual samples. All work and storage use J/m.
  A partial internal work sum starts at the prior endpoint.
- At positive held rows, the signed effect of replacing the 196
  forces uses the full linear plus quadratic change of the phase
  drive. The reverse experiment starts with the peer's own fields.
  The non-tip bound sums absolute linear and quadratic coefficients
  per Pa over every affected held row. Compare this conservative
  bound and the actual full-field reactions separately. The direct
  comparison checks masks and increments of all 7,776 coefficients.
  Every near-zero held sample and mismatch on the compared tips
  stays in the reaction table. Moving rows already target zero.
- A group trial is discarded when its two movement masks or the
  incoming and internal masks disagree, up to the stated depth.
  For the embedded comparison, the full and first half pairs start
  from the identical saved state. Only the second half uses the first
  half endpoint. The extra warning extrapolates the last held
  reaction slope across one proposed interval. It is an observation,
  never a prescription for phase or a root search.

Raw manifests cover both stages and incoming clocks, saved proposals
and formation brackets. Portable tables include the physical audit
and per-step accounting, every matched comparison and its two signed
changes, independent peak comparisons, full and half pair diagnostics,
tighter solves, all timing brackets, controls and follow-up work.
The baseline retains its own hashes, measurements and strict result.

The unexpected four-row change before permission triggered a separate
check after the main matrix. The same two nominal steps cover all
five observed releases. Start one step earlier with two halves,
sample this common interval on 32 equal pieces and check the next
endpoint. For the complete targeted 8 continuation, start at handoff
and use a 64-piece lattice shifted by 0.37 over the same interval.
Leave formation search and later retries intact. This is the
additional precursor comparison. It cannot set a tip envelope.
