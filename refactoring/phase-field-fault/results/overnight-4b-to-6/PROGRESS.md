# Overnight checkpoints

Started 2026-12-14 07:53 UTC, reserve from 14:23, deadline 14:53 UTC. Clean tracked c5a7a9e8a70b8d277efa0eb50eae9f50ca377c4d, 112 untracked files preserved. Scratch /tmp/overnight-c5a7a9e8a, initially 12 GiB free, 22 GiB memory available. One thread per rank, at most four workers. Stage 4A SDK and pilot SHA256 matched, as did both section probes. See [Stage 4A environment](../equation-contracts/REPRODUCE.md).

07:53 UTC · Next run the original controls using `bash "$three/production/controls.sh" "$sdk" "$w/prod"` and check reverse departure.

07:54 · 4B reverse reference failed at .3970646748417374, now zero. `python3 -B "$g/4b/departure.py"` passes 18 cases. Next private relink with `python3 -B "$g/4b/build.py" "$b" "$w/overlap"`.

07:55 · Stationary, mirror, repeat and dashpot controls passed, both original moving checker exits 1 as expected. Rebuild the observed DG control with `python3 -B "$g/4b/build.py" "$b" "$w/dg" dg`. Then run paired pilots.

07:57 · Private relinks compiled. Next `bash "$g/4b/pair.sh" "$w" overlap ov64` then dg dg64. Read individual .exit, .result and log files, never count a wrapper exit as a physical pass.

07:58 · 4B physical gates pass at 64 × 32, but publication zz and xy rank checks fail. Next private sensitivity `python3 -B "$g/4b/build.py" "$b" "$w/tight" tight` and common correction. Retain standard criterion for qualification.

07:58 · Next `bash "$g/4b/extra.sh" "$w"` for common direction, veto, clean. Then pair.sh for both methods, 8 ms at 7.5 m/s and 128 × 64 at 6 m/s, all in new directories. DG baseline reproduced.

08:01 · Independent both-leg checks passed. Common correction and repeat passed. 5 ms retry matched clean after veto, next step intentionally rejected by velocity check (spread .00439548 m/s). Save 4B harness before beginning 4C tests. Next `python3 -B "$g/4b/verify.py" "$w" "$g/4b"` when extra cases finish.

08:01 · 4C. A competing direction must not overwrite the two retained errors. First compile the callback regression on the old loop via the 4A link recipe and run `--test 'Fault Newton keeps*'`. Then rebuild both callers and the loop.

08:03 · Old callback instrument returned three evaluations versus one initial evaluation. 4C keeps the test attached to the selected fields, preserves endpoint reassembly. Next `python3 -B "$g/4c/build.py" "$b" "$w/final"` then `bash "$g/4c/verify.sh" "$w"`.

08:06 · Relink found const scalars in the existing Measure prevented copying the selected pair. Use plain value members and rebuild all affected objects. History reference in progress. Then verify.sh ctest/candidate/controls.

08:09 · 4B numerical files complete, 4C baseline history passed including 10 to 20 ms restart. During the 4C build, cross-check the original SDK and fresh Stage 5 input via `python3 "$g/5/crop.py" "$exe" "$w/bp0"`. No historical patches or checkpoints.

08:11 · 4C ordinary Release relink finished. Run `bash "$g/4c/verify.sh" "$w" candidate` alongside scoped CTests. BP3 SDK level 4 stopped at the balanced plugin’s band assertion. Its documented level 5 with bottom patch passed four positive steps, 2750 cells. Next repeat on relink, with a read-only pressure decomposition.

08:14 · 4C 3490 assertions, 98/98 history CSVs byte-identical. Scoped CTests 12/13 with same statistics difference. Next `bash "$g/4c/verify.sh" "$w" controls` then BP3 observation relink `python3 "$g/5/observe.py" "$w"` (7.5 GiB scratch free).

08:15 · 4C static 16-cell direct comparison byte-identical, 86/86 Newton assertions. Next `bash "$g/5/run.sh" "$w" serial` then two-rank runs with split restart, creep and timestep controls when worker slots are free.

08:17 · Verified Newton commit e15225580. BP3 two-rank sequence running. Next Stage 6 private plugin via `bash "$g/6/build.sh" "$w"`, replay manufactured stages against actual fracture and projected rows. About 7 GiB free.

08:20 · 5 all standard cases and restart passed. Initial station shear is not spatially constant to 1 mPa. Inspect tensor contributions via `python3 "$g/5/observe.py" "$w"` then `bash "$g/5/run.sh" "$w" tensor` and rerun check.py. Stage 6 fixture rows assembled by `bash "$g/6/rows.sh" "$w" assemble` on 3 meshes.

08:24 · Tensor observations explain the initial BP3 correction, 101704 samples/clock. Coarsest 4-row phase mesh masks the unadjusted seed residual (minimum +.1 normalized), negative at 8 and 16. Include 32 rows. Next `bash "$g/6/rows.sh" "$w" assemble 32`, section.py, rows.sh replay, section.py verify.

08:28 · 5 passed. Free and split clocks identical through 9686.470258 s, mixed minimum 49997551.108 Pa, no cuts. Stage 6 replay of 60 states passed. On the uniform saturated field use an absolute quadratic roundoff scale for cancelling SIPG terms. Next review numerical tables, plots and reproduction scripts.

08:30 · Final checks from fresh Stage 6 scratch after formatting, ledger and reference repeats for 4B, BP3 check.py on saved raw fields, scoped status comparison. No changes to the solver or physical criteria.

08:31 · 6 passed fresh build and replay. Every numerical CSV from 4B and 5 regenerated byte for byte, as did all three Stage 6 files from a fresh plugin build in final-verification/phase. Shell syntax and Python compilation passed. Next prepare morning index and confirm the final diff and original untracked status.

08:33 UTC · Morning report ready. Extracted both Bash blocks from README.md and ran them together. All 11 CSV comparisons, relative links and git diff --check passed. Project formatter checked the touched production hunks and unit tests. Kept formatting outside the edits intact. The 112 original untracked entries still match. All runs finished. Next independent question is the source of partition sensitivity in the correction. Growth requires an author decision on support and energy.
