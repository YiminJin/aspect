# Growing Newton verification

The ordinary executable advances a 2 m by 1 m seed with Q2 velocity, Q1 pressure, bounded Bernstein phase and nine signed section equations. One immutable native parent supplies stress, recoverable cohesive strain, age and signed shear throughout each attempt. The mechanical stopping norm uses the free scaled stage rows. The phase stopping norm is the maximum coefficient defect of the mass-scaled box projection. The limits are `1e-9` and `1e-7` on the seed. A change to a prospective plane requires evaluating these physical norms again at the same stage. Published stresses and cohesive strains are endpoint quantities. Section rate is signed native slip increment integrated over area divided by section length and duration. The friction ledger uses the midpoint force times the signed slip increment and section length, in J/m.

## Pinned controls and replay

Baseline `123e84adb28b5986c1ea49889c553e61e60508eb` used executable SHA-256 `0bb6ee1d1b7d9d0da2de33fb32935b0cb1ebb229e1bb7afe496954e00662d3c4`. The growing oracle DSO was `acff7dddc05ba9807d56d6433b50516270eeaf36cb996417ba4a1bcfa737d28e`, the formed-band DSO `7299b5a18c1573dfd22969b03aa341ea3e523b10ce16497ddfe14fe28a542ceb`. The workstation uses Release, direct UMFPACK or distributed FGMRES, one thread per rank, and one or two ranks. Run from the worktree root with a fresh destination for each executable.

```sh
r=refactoring/phase-field-fault/results/shared-fault-newton
w=build-shared-newton-growing
exe=$w/baseline/bin/aspect-release
out=$w/pinned
"$r/growing.sh" "$exe" build-maxwell-curve/growing/libgrowing_fault_checks.release.so \
    build-maxwell-curve/formed-reduction/libformed_reduction.release.so "$out" build-combined-newton-final/mpi-local
"$r/trace-growing.sh" "$exe" "$out/seed-direct-1/input.prm" "$out/seed-trace-final"
"$r/trace-growing.sh" "$exe" "$out/limit/one-needed/case.prm" "$out/limit-trace-final"
```

The first shared-driver executable (`91200a7a827170073db346754be4e5ad4ccdbc16b99071bb5686d80dcce7159e`) and final Release executable (`f8f9eb08748b0ca3ad0eb4483fd0b52a7c872de54180440e530ebdefee6471c9`) each ran the full suite above, including both traces. For the final run set `exe=$w/final-sdk/bin/aspect-release` and `out=$w/final`. All four seed backend/layout combinations had zero defect against the pinned source at 5, 10 and 15 ms. All 88 exported seed physical files and the 28 formed-band physical files matched byte for byte. Across the 3-step seed and the single-correction test, the 115 and 12 trace events respectively matched in order and value, including all trial assemblies, solver calls, reported residuals, RSF evaluation counts and plane changes. The shared loop added zero assemblies and zero linear solves on these measured intervals.

The trace uses a GDB breakpoint at the entry of the Release `MidpointSystem::assemble_stage` on Linux x86-64. It records `EvaluationMode` on every call, including unsuccessful trials and final endpoint recovery. Interleaving those events with the ordinary iteration and linear solver messages identifies the number of trial fractions per proposed direction. A sequence of length $n$ starts at 1 and ends at $2^{1-n}$.

| Positive endpoint, direct, 1 rank | Accepted corrections | Prescribed solves + separate continuity solve | Trial counts by direction | Residual-only / linearization / endpoint assemblies | Returned mechanics / projected phase |
|---|---:|---:|---|---|---|
| 5 ms | 3 | 5 + 1 | 7, 1, 5, 1, 1 | 15 / 5 / 1 | 7.99786e−13 / 1.41772e−11 |
| 10 ms | 3 | 4 + 1 | 6, 1, 1, 1 | 9 / 4 / 1 | 1.10400e−14 / 2.84628e−12 |
| 15 ms | 5 | 8 + 1 | 2, 4, 1, 9, 1, 9, 1, 1 | 28 / 6 / 1 | 3.14947e−12 / 1.01871e−9 |

At 5 ms the first and third directions reached fractions 1/64 and 1/16. Both triggered a comparison with the positive phase model. One prospective plane change caused a second iteration-3 assembly. The returned bulk and cohesive energies were 0.010899455020343903 and 5.26082688137201e−20 J/m, and the signed friction work was 4.6456941425868264e−14 J/m. Source and rank-matched replay compare each native and section record, the endpoint DG fields and the complete published ledger.

## Last correction, physics and lifecycle

| One-rank direct test at 5 ms | Allowed corrections | Final mechanics / projected phase | Publication |
|---|---:|---|---|
| Unloaded, exactly zero mechanical tolerance | 1 | 0 / 0 | Accepted immediately, zero Newton solves and trials (one continuity solve) |
| Initial phase `1e-7`, nonuniform parent stress | 1 | 1.686128278e−12 / 0 | Accepted after one full fraction |
| Initial phase `1e-4`, same stress | 1 | 9.62799e−9 / 0 | Failed, no endpoint |
| Same larger phase | 2 | 6.340837258e−16 / 0 | Accepted after two corrections |
| Prospective sections 7 and 8 turn after correction 1 | 1 | 3.16862e−11 → 1.601543916e−10 / 0 | Accepted at `1e-9`, failed with no endpoint at `1e-10` |

The single-correction success assembled the base linearization, a full trial, the terminal residual and the endpoint once each. The failing larger-phase case with ASPECT timestep recovery cut from 5 ms to 2.5 ms and then to 1.25 ms. The returned norm there was 3.562824530e−10. A clean 1.25 ms start matched the returned fields, sections, native history and balance using the existing `1e-12 + 1e-12*abs(reference)` comparison. The warm-hint failure regression completed the first prescribed correction on both its predicted (77 changed rows) and cold (zero changed rows) attempts, exhausted the same physical step and wrote no endpoint. The prediction regression exercised the accepted hint on subsequent steps through 15 ms.

The fixed-row oracle covered both search matrices, provisional/all-phase-fixed/zero-load prescriptions, both backends and both rank layouts. Across 24 corrections the worst increment error was 4.703e−13, equality error zero, free residual 2.176e−15 and signed reaction error 2.135e−14. The respective budgets were `1e-8`, `1e-12`, `1e-10` and `1e-10`. The maximum physical centered-difference relative defect was 6.613e−11 (`2e-5` allowed). All four bounded manufactured solves released rows 351, 360 and 495 together, retained the lower/upper reactions per unit mass of +0.08 and −0.06, and reached mechanical/phase norms below 1.548e−19 / 2.079e−13 in three solves (both required below `1e-11`).

The stage hook exercised time-dependent walls, changing interior constraints and pressure datums. For parent/endpoint clocks 0/5 and 5/10 ms the queried datums were 102.5 and 107.5 Pa. A rejected 5/15 ms attempt queried 110 Pa, and both repeats used the accepted 5 ms parent. Seconds and years runs passed the pre-existing physical comparisons. The two-rank hanging-row tangent and transpose checks passed for both backends, including four remote faces and 17 off-owner master entries.

The two-rank lifecycle test executed three transport calls on the clean run, five on the run with two rejected attempts, and two after restoring the checkpoint. Each retry produced no accepted output. The accepted 5, 10 and 15 ms records matched the clean run, including endpoint stress, phase, cohesive history, signed work, rate, age and cumulative slip. Checkpoint continuation matched steps 2 and 3. For the four backend/layout seed histories, the independent first-interval reconstruction found at most 5.706e−27 m/s signed-rate defect, 1.422e−14 Pa signed RSF defect and 4.885e−27 J/m work-adjoint defect. The seed's friction coefficient is 0.6, which the replay reads from its resolved inputs.

On the one-rank 4×4 formed strip at 25 ms the mature rate was 1.0008532329789759 m/s (independent 1.00085323297902), and the growing rate was 0.8938403169432224 m/s (independent 0.89384031694296). Each independent absolute rate budget was 4e−10 m/s. The growing model retains a recoverable cohesive shear traction and uses midpoint frictional age. The mature model uses its accepted-age law and zero cohesive storage. The uniform test rechecks both models through 50 ms.

On the prescribed-clock repeat, ASPECT reached an endpoint of 0.0099999999999999985 s, printed as 10 ms. Evaluating `end - dt/2` instead of `accepted_parent + dt/2` shifts the stage clock by two binary64 units in the last place (−1.735e−18 s). At that endpoint the first exported x-velocity on cell `0_0:`, local 0, changed from 0.0031796875000000007 to 0.0031796874999999989 m/s. The largest DG stress coefficient change was 2.274e−13 Pa (`4_0:`, component 6, local 6). The largest rate change was 2.494e−18 m/s. All original field, balance and history budgets passed. A separate nonzero-start control used physical midpoint clocks 3.5 and 8.5 ms, with pressure datums 103.5 and 108.5 Pa. Its side-by-side comparison is in `nonzero-time.md`.

The earlier Increment 1 versus growing combined-Newton discrepancy is reproducible at 10 ms on the two-rank direct seed. Native zz stress at cell `0_0:`, quadrature point 29, changed from 1.0276613778887054 to 1.0276587430296757 Pa (−2.6349e−6 Pa, allowed 1.1028e−6 Pa). The older loaded-remesh, granite and advancing-taper discrepancies retain the budgets and qualification in the combined-Newton record.

To compare the pinned and candidate accepted trajectories (replace `out` and `exe` above for the second run), use the independent per-field absolute and relative budgets already encoded in the benchmark. The replay also compares direct to distributed and one to two ranks on the seed.

```sh
for case in seed-direct-1 seed-direct-2 seed-distributed-1 seed-distributed-2; do
    python3 -B benchmarks/growing_fault/check_linear_backends.py compare \
        "$w/pinned/$case/output" "$w/final/$case/output"
done
python3 -B benchmarks/growing_fault/check_linear_backends.py compare \
    "$w/pinned/constraints/repeat/output" "$w/final/constraints/repeat/output"
diff -u "$w/pinned/formed.csv" "$w/final/formed.csv"
# Historical Increment 1 strict gate, expected to report the 10 ms zz row.
python3 -B benchmarks/growing_fault/check_linear_backends.py compare \
    build-combined-newton/runs/baseline/seed-direct/output "$w/final/seed-direct-2/output"
```
