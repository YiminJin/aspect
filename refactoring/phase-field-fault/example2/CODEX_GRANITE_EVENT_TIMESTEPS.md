# Example 2 — Can we take larger timesteps during the granite slip pulse?

Use the existing Example 2 worktree, executable, plugins and saved rapid-slip history. Find the fastest tested setting that preserves the measured pulse arrivals. This is a checkpoint replay. Keep the live run, its checkpoint generations, and its parameter files untouched. Use two MPI ranks and one thread per rank, run candidates sequentially, and use separate output directories. If the live job occupies the available cores, do the log analysis first and run the timing comparison when those cores are free. Suggested budget: one hour of additional launch wall time in total (two core-hours).

## 1. Identify what is costing time

Read the effective production parameters and the last 200–300 accepted steps through 2363, including all failed attempts. Report the slip and log-state budgets, proposal safety factor, accepted step-size distribution, attempts per accepted step and the causes of the cutbacks. Distinguish a completed step rejected on slip or age, a friction root outside its admissible speed range, and a global nonlinear or linear-solver failure. Inspect the proposals preceding the cuts. A half-sized accepted step alone cannot tell us which occurred. Where available, identify the limiting strip and time spent in failed solves, checkpointing and output.

## 2. Replay one measured stretch of rapid slip

Use a private copy of the latest retained checkpoint comfortably before both reference arrivals. Step 1943 is a known candidate. End at the first archived accepted endpoint at or after 100.068 ms so the endpoint fields can be compared directly. Verify that the restored clock and strip histories agree with the archive. Account for the first pending timestep inherited on restart. Keep the mesh, physical inputs, friction solver, nonlinear tolerances, AMR, output cadence and global timestep ceiling fixed.

Use the archived trajectory as the physics control. Reuse its timing only if it covers the same physical interval under comparable hardware and load. Otherwise time a matched baseline on that interval or a common shorter segment. For throughput, count physical microseconds advanced per wall minute, including rejected solves. Report startup time separately.

## 3. Change one control at a time

- If repeated proposals at the slip limit are followed by friction or slip cutbacks, and the current proposal factor is 1, first test `Proposal safety factor = 0.9` under `Time stepping / Fault RSF`. Keep both acceptance budgets at their production values. This tests whether a slightly smaller first attempt saves a failed solve.
- If slip limits the accepted advances, test `Maximum slip fraction = 0.2` against the production 0.1. Keep `Maximum logarithmic state change = 0.1`. If the 0.9 proposal factor was demonstrably faster, use it for both sides of this comparison and identify the matched 0.1 case. At 0.945 m/s and Dc = 1 µm, the nominal slip-limited step changes from 0.106 to 0.212 µs.
- If the logs instead identify the age limit as the bottleneck, test `Maximum logarithmic state change = 0.15` against 0.1 with the slip fraction fixed. Give priority to the measured bottleneck. If unrelated solver failures or I/O dominate, quantify them before spending the budget on additional candidates.

## 4. Check the physical answer and the wall time

Use the first upward crossing of the signed rate, interpolated between accepted interval midpoints. Retain the bracketing times and match rates by physical time. The saved reference arrivals are:

| Station | Threshold | Reference arrival |
|---|---:|---:|
| Strip 31 | 0.01 m/s | 100.057260202 ms |
| Strip 29 | 0.1 m/s | 100.065283253 ms |

Use these proposed survey tolerances. Each arrival must agree within 1 µs, with sampling brackets narrow enough to make that judgment. Require the window peak rate and the largest stripwise slip increment over the replay to agree within 2%. Also report where the peak occurs, the largest stripwise endpoint slip and log-age differences, and the signed near-tip rate at strip 35. Check both seed-connected phase contours, phase ahead of the original tip, and the formed flags against the reference at the matched endpoint. Investigate a changed formation decision, new damage ahead, or a materially different near-tip response before recommending a setting.

Deliver one table with the actual settings, accepted and rejected steps, throughput, arrival errors and physical checks. End with the exact parameter change you recommend, its measured speedup, and the physical interval tested. If timing differences are within run-to-run variation or the tests are inconclusive within budget, say so. A passing replay qualifies this part of the interior pulse. First tip advance would warrant a new short comparison when it occurs.
