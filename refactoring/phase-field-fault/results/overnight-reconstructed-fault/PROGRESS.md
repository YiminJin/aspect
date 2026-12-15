# Stage 11 · Overnight checkpoints

2026-12-15 PST. Start 00:35:59, deadline 07:35:59. Actual and reviewed HEAD `86b6503099526048b9cd4eb30cd03d613df7778e` on `experiment/nodal-cohesive-friction`. No tracked or staged changes. The 131 untracked files included the assignment. SHA-256 of `git status --porcelain -uall` was `57f2eb435032167e749117d4bad807a434481c70ee98eaf5ce50193344042858`. No compatible-history directory. Sources, headers, tests and benchmarks unchanged from `77d4e19bf`. Stage 10D Release SHA-256 `45396fb8ab742a25cf8576a045bf99e256a08e975d10b24f2797b6a07325ea3a`. At launch 24 GiB RAM available, 15 GiB free in /tmp and 2.8 GiB on the worktree volume. One writer, ≤4 local workers including builds, one numerical thread per rank. MPI required local sockets. No cluster or publication.

| PST | Checkpoint |
|---|---|
| 00:38 | First fresh slab, 9D fixture, BP3 observer and baseline started under `/tmp/rf11-86b650309`. |
| 00:46 | Reproduced 9D legs, publication and exchange. Reduced C++ section passed 128 and 256. Compatible stationary pair and restart passed. |
| 00:57 | Integrated signed recovery and station read. Original step two exceeded the stress comparison. Tighter diagnostic input passed with two corrections. Retry and restart matched. |
| 01:05 | Reproduced 10D and oblique locking. Corrected the weak-work failure. Kept near-zero FE differences and unresolved signs. |
| 01:12 | Completed 80-decimal scalar and mixed line checks. Scaled rates fixed the tangent while leaving projection leakage. |
| 01:27 | Resolved the oblique integral discrepancy. Rigid translation passed under the distributed solver. Direct failed row 6. Per-cell pressure accumulation cleared the 45° discrepancy. |
| 01:41 | Six-step signed refinement passed with the private direct lift. Both ordinary fine projections and the second distributed correction with the lift failed. Started fresh replay under `/tmp/rf11-replay-2e397603c`. |
| 01:45–01:52 | Resolved the shrinking test integration, checked between-label queries on evolving ages and bracketed moving and fixed crossings. Three of eight finest shrinking signs remained wrong. |
| 02:04 | Plain elimination passed all mixed cases. The 66 trajectory records agreed except for timing and RSS. |
| 02:07–02:12 | After a live shell edit caused an EOF parsing failure, repeated all four final section groups with a fixed driver under `/tmp/rf11-fixed-driver`. Exit 0, identical 16 tables. |
| 02:14 | Second BP3 pass reproduced station, compression and refinement data. Interleaved times reversed order. |
| 02:17 | Fresh CTest again gave 12/13 with the known pressure discrepancy. |
| 02:19 | All five control groups passed. Unmodified pressure failure confirmed. Long shell had recorded every requested group before reading the live edit and attempting to recreate the baseline directory. Final review run separately, exit 0. All 27 CSV tables matched apart from timing and memory. Both figures identical. |
| 02:25 | Clean Release setup with the final driver matched all four objects and binary. Original controls and units passed. All processes finished before the deadline. |

The completed checks, grouped commands, scoped commit IDs, adverse controls and proposed next nonuniform coupled test are in the morning review. The original approval boundary remains unchanged. No installed equation, tolerance, input, reference output or checkpoint was edited.

```text
refactoring/phase-field-fault/results/overnight-reconstructed-fault/README.md
```
