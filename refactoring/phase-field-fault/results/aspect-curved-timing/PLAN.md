# 20C.5 · comparison contract before new simulations

Use the unchanged independent 36 × 24 Cartesian FE model at
1618705d013bacfefa314264b1c3034b4ea023e3. The 20C.4 contract below
defines the equations, measures, SI units and power identity. Keep
the Q2/Q1 mixed solve, DG2 Bernstein obstacle with SIP faces, signed
law, corrected curved rays, positive birth and search, 1 s birth
age, TR-BDF2 on all keys and both stages, and physical checks. Never
apply the estimator to prescribe a birth, switch or force. Each trial
rebuilds from an immutable endpoint. Commit only a successful whole
pair. No native, longer, merged or production runs.

~~~text
refactoring/phase-field-fault/results/aspect-curved-trbdf2/PLAN.md
refactoring/phase-field-fault/results/aspect-curved-entry/entry_limits.py
~~~

## Prospective comparisons

1. Reproduce the 20C.4 evidence, expected strict failure, two-pair
   check and exploratory screen. Preserve ordinary, coarser and
   deeper comparisons including s64/s64-4. Decompose the three
   requested controls at the given physical clocks. At fixed fields
   first change all new forces, then the remaining forces, displacement
   and phase. Reverse the path and compute the non-additive remainder
   from single-variable changes. In the uncondensed equations check
   momentum, U−D+Cf and the physical phase rows for the two states
   and hybrids. Only a complete coupled solution can be accepted.
2. Generate the original TR ramp and bisect every interval once and
   twice, preserving all knots to 5.71875 µs. Follow where the
   discrepancy starts and grows. Refine or shift the responsible
   intervals from common checkpoints. Do not assume second order
   near a switch or project a fine history from coarse data. Run the
   same free 64/depth-four controller to 5.75 µs from each ramp.
   Compare maximum absolute all-key and newborn force and rate,
   age, U, travel, phase, original reactions, powers and work at
   shared wall clocks. Publish end, both-stage and peak information.
   Compare real origin times, and separately compare delays from
   each low. Check the whole established increment on 1217 and
   the part since permission. Require the same 64 established and
   196 new keys on 0.0418769071041652 m. A change needs investigation.
3. Use 822 Pa, 1e−8 m/s, 1 ns origin and 1% established slip.
   Check incoming convergence **independently** at the handoff
   and in the following window, including rate on established keys.
   Require decreasing integrated history and work errors on refinement,
   investigate nonmonotone terms and acknowledge arithmetic limits.
   If the incoming solution cannot be qualified, use a clearly
   labeled common finite-resolution parent for conditional controls.
   Keep the verified pending restart as a separate experiment.
4. Start with 64 nominal subdivisions and depth four on both
   placements. Compare ordinary steps, uniform local refinement and
   retries on changes of phase movement. Record a full pair and
   two half pairs from the same parent, including unflagged and
   earlier probes. The pre-existing controller uses the true signs
   of the incoming and both outgoing increments. Test a warning
   based on approaching held reactions. No root solve per row.
   Reserve a fresh **0.37** fractional displacement of the local
   sampling lattice for validation. Check actual clock sets after
   splitting. Only a trajectory that retains physical support,
   order and the subsequent branch merits a cost comparison.
5. On the two reflected tips record last held through first moving
   for release (3768/4007), start of last moving increment through
   first hold for cessation (3689/4086). Require one release and
   one stop, no missed branch or recrossing in additional probes.
   If release is [l,r] and stop [s,t], overlap is [s−r,t−l] on
   that trajectory. Then take the outer envelope across independent
   matched-parent fine and shifted references. Require a positive
   lower bound, shrinking timing uncertainty across levels, clear
   witnesses before, between and after, and convergence of the
   following equilibria. Sample at least two resolutions and test
   tighter solves at decisive clocks. No specified physical duration.
6. Fix the independent transition intervals as the outer hulls of
   the **finest reference** brackets per event and parent, excluding
   candidates and diagnostic probes. Do not enlarge these with
   candidate data. Match physical clocks within four ulps, adding
   exact-time endpoint probes from an earlier reference state
   where needed. Keep unmatched counts. Outside each row's own
   interval require identical movement status and, when both hold,
   positive reactions and |R1−R2|/min(R1,R2) < 1/2. Report all
   exceptions and all near-zero samples (within ten original row
   tolerances). Inside the interval use the independent bracket,
   overlap and branch tests above. No KKT exception anywhere.
   Keep a separate original verdict using the signed summed
   new-force substitutions in each direction on every positive
   held row, |ΔR|/R < 1/2, even inside. Also inspect neighbors,
   systematic lag or transfer, stage clocks and dominant rates.
   A different verdict needs explicit scientific review.

## Resources and stopping

Up to four local processes with one numerical thread apiece. Hard
experiment cap 10,000 new FE pair attempts, including probes and
discards, with 60 Newton iterations per stage and 60 entry trials.
Limit raw new scratch to 4 GiB and leave previous evidence intact.
Reserve at least 3500 attempts for independent short-window and
control work. Stop ramp expansion if observed refinement still needs
more than the remaining allocation to test two credible fine levels.
Report the attained discrepancy and preserve a replay. Stop a case
on unresolved solver or physical failure, then continue independent
checks. Do not infer convergence from a final-step halving, shared
sample grids, extrapolation or the number of correlated comparisons.
Report the two verdicts independently. No port in this assignment.
