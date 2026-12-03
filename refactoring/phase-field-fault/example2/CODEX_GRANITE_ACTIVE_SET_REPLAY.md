# Example 2 granite | Can the first phase-field correction reuse last step’s free coefficients?

Work in the existing granite experiment thread. Run this as a private checkpoint replay. The live 0.9/0.2/0.1 continuation should keep its current executable, plugins, inputs, outputs, and checkpoint. Use a separate build or install if the production process can load anything you rebuild.

**Question.** The pulse reportedly takes about 125 active-set passes per step. Determine which solve incurs them, whether it repeatedly releases the same phase coefficients, and whether predicting those releases reduces the elapsed time to the same physical solution.

## 1. Reproduce three consecutive pulse steps

Use a private copy of the saved step-1943 parent from the late timestep qualification, if available. Otherwise use a restartable checkpoint inside the pulse with the reported high pass count. Record the exact parent, source revision, executable, solver backend and effective parameters of the running granite experiment. Keep its 48 strips, mesh, friction method, solver tolerances, and timestep settings (proposal safety 0.9, maximum slip fraction 0.2, maximum logarithmic state change 0.1). Use two MPI ranks, one thread per rank. Run the stock and experimental replays consecutively on the same resources, away from competing jobs on those cores. Use the same build flags and output frequency.

Start with three accepted steps for each version. The first step starts cold in both runs. Steps two and three are the timing comparison. A fourth step or a repeat A/B timing is useful if results are noisy. Aim for 30–45 minutes of total two-rank replay wall time. Record failed attempts and their cost as well as accepted steps.

## 2. Identify what occupies each pass

Trace the actual running revision. Start with `source/simulator/solver/midpoint_fault.cc` and `source/simulator/solver/midpoint_krylov.cc`. Give the timing for continuity restoration, the first physical coupled correction, and all later corrections separately. Within the first physical correction, count active-set passes, distributed linear solves, total Krylov iterations, bound releases and new blocks. Check whether each pass releases or blocks one phase coefficient globally. Identify whether time goes into those distributed solves, building their operators or preconditioners, or other work. Use elapsed wall time across ranks and aggregate counters in memory so diagnostic output does not dominate.

For the first physical correction of each accepted step, save the identities of the phase coefficients ultimately left free. Across successive steps, report how many are shared, how many previous free coefficients would have been wrongly predicted free, and how many new ones would have been missed. Identify repeated blocking and releasing if it occurs. This distinguishes repeatedly discovering the same set from genuinely changing damage during the pulse. If the high pass count belongs to another solve, or the selected window lacks it, locate a representative window from existing logs before interpreting any speedup.

## 3. Test one change

In a private, switchable prototype, initialize the first physical correction with the preceding accepted step’s final free phase coefficients from its first physical correction. This is a guess about **which coefficients may move**. Start from the same feasible phase and displacement as stock. A coefficient predicted free must still be able to hit a bound again, and a coefficient predicted fixed must still be able to leave a bound. Preserve hard constraints, equal bounds, irreversibility, the current step’s bounds, multiplier-sign checks, and the original final residual and optimality checks. Leave the continuity correction and later physical corrections on their existing paths.

Commit the hint only after the whole timestep is accepted. A rejected trial must never supply the next hint. Start cold after restart or a change of mesh or DoF numbering unless an existing validated mapping applies. No new checkpoint format is needed for this experiment. If the warm solve fails, replay cold from the same parent at the same proposed timestep and record the failure and its cost. Keep the switch off by default. If tracing identifies a different bottleneck, report it with evidence before expanding the implementation.

## 4. Check the result and decide

Compare stock and warm runs at matching physical midpoints for strip rates and at matching accepted endpoints for slip, state, phase, and front positions. Report maximum differences across all 48 strips and native phase coefficients, the bound and multiplier-sign violations and free-row residual, the formed-strip flags, and phase ahead of the original seed. Use the existing same-equation replay tolerances and report absolute differences. Record accepted timesteps, retries, and fallbacks. If trajectories diverge, identify the first divergence before comparing timing. A broad timestep-accuracy tolerance is insufficient to qualify a solver-only change.

Return one table per replay or a single paired table with step, timestep, first-correction passes, releases/blocks, Krylov iterations, first-correction seconds, and whole-step seconds. Include the cold startup row, the total seconds for the comparable warm steps, output differences, exact replay commands, and the small code diff. Recommend promotion to a longer private replay only if the original physical and solver checks pass and whole-step time improves beyond timing variability. If it does not, use the counters to say whether the next target should be the number of constraint changes per pass or the cost of each distributed solve. A rank-count sweep can follow once this distinction is measured.
