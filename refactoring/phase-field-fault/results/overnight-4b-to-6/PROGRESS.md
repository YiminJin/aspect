# Overnight checkpoints

Started 2026-12-14 07:53 UTC, reserve from 14:23, deadline 14:53 UTC. Clean tracked c5a7a9e8a70b8d277efa0eb50eae9f50ca377c4d, 112 untracked files preserved. Scratch /tmp/overnight-c5a7a9e8a, initially 12 GiB free, 22 GiB memory available. One thread per rank, at most four workers. Stage 4A SDK and pilot SHA256 matched, as did both section probes. See [Stage 4A environment](../equation-contracts/REPRODUCE.md).

07:53 UTC · Next run the original controls using `bash "$three/production/controls.sh" "$sdk" "$w/prod"` and check reverse departure.

07:54 · 4B reverse reference failed at .3970646748417374, now zero. `python3 -B "$g/4b/departure.py"` passes 18 cases. Next private relink with `python3 -B "$g/4b/build.py" "$b" "$w/overlap"`.

07:55 · Stationary, mirror, repeat and dashpot controls passed, both original moving checker exits 1 as expected. Rebuild the observed DG control with `python3 -B "$g/4b/build.py" "$b" "$w/dg" dg`. Then run paired pilots.

07:57 · Private relinks compiled. Next `bash "$g/4b/pair.sh" "$w" overlap ov64` then dg dg64. Read individual .exit, .result and log files, never count a wrapper exit as a physical pass.

07:58 · 4B physical gates pass at 64 × 32, but publication zz and xy rank checks fail. Next private sensitivity `python3 -B "$g/4b/build.py" "$b" "$w/tight" tight` and common correction. Retain standard criterion for qualification.

07:58 · Next `bash "$g/4b/extra.sh" "$w"` for common direction, veto, clean. Then pair.sh for both methods, 8 ms at 7.5 m/s and 128 × 64 at 6 m/s, all in new directories. DG baseline reproduced.

08:01 · Independent both-leg checks passed. Common correction and repeat passed. 5 ms retry matched clean after veto, next step intentionally rejected by velocity check (spread .00439548 m/s). Save 4B harness before beginning 4C tests. Next `python3 -B "$g/4b/verify.py" "$w" "$g/4b"` when extra cases finish.
