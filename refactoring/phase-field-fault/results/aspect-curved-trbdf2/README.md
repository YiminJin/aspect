# Stage 20C.4 · TR-BDF2 at first curved activation

**Keep the first-activation result. Defer the ASPECT port and sustained
growth.** Coupled TR-BDF2 damps the large midpoint oscillation, and
every accepted solution satisfies its own equilibrium and phase
inequalities. Neither ordinary stepping nor the tested local splits
protect a positive held reaction to half its margin. This is a temporal
qualification failure. The substitutions test sensitivity at fixed
fields. They do not establish that a converged solution took a wrong
branch.

## Smallest decisive comparison

At **5.742906026005907 µs** the release rows are still held on both
fixed-parent trajectories. Re-solving the two archived pairs and
replacing the 196 newly formed forces gives the following normalized
reactions. The largest absolute force change is **0.00870644 Pa** or
less. The original row tolerance is 2.40 × 10⁻¹³.

| Row | Own split | Split with refined forces | Own refined | Refined with split forces |
|---|---:|---:|---:|---:|
| 4007 | +2.07031e−11 | −1.88833e−12 | +2.07733e−11 | +4.33647e−11 |
| 3768 | +2.07015e−11 | −1.88992e−12 | +2.07717e−11 | +4.33631e−11 |

Refine only the last interval from the split parent and the adverse
change disappears. Start from the independently integrated parent
and it persists. Both fine solves place release **after** this sample,
in the same 29 fs bracket. More bisections triggered by a change of
mask alone cannot control the incoming error.

![Signed force, separate phase changes, measured substitutions and margin fractions](response.png)

*The fixed-parent comparison spans 7.8125 ns. A shows the old endpoint
oscillation and both new stages. B shows the normalized reaction on two
rows at one tip with the two resolved changes marked. C uses the saved
two-pair replay. D shows the worst directional change at shared clocks
for selected comparisons against local refinements. The dashed limit is
one half. The free and fixed tests have different incoming histories.*

The measured formation set remains **196 keys and 0.0418769071041652 m**.
The next experiment should estimate force-induced reaction error from
two independently integrated histories **before** the first change,
track both release and cessation brackets, and repeat the two-pair
control. Keep the history, laws and physical tolerances fixed. No
production change or longer run is warranted here.

## Review order

Read the equations and limits first, then the measurements, replay
commands and smallest reproducer. The last two programs own the
coupled stage solve and the independent physical audit.

~~~text
refactoring/phase-field-fault/results/aspect-curved-trbdf2/PLAN.md
refactoring/phase-field-fault/results/aspect-curved-trbdf2/EVIDENCE.md
refactoring/phase-field-fault/results/aspect-curved-trbdf2/RUN.md
refactoring/phase-field-fault/results/aspect-curved-trbdf2/minimal.py
refactoring/phase-field-fault/results/aspect-curved-trbdf2/stages.py
refactoring/phase-field-fault/results/aspect-curved-trbdf2/audit_tr.py
~~~
