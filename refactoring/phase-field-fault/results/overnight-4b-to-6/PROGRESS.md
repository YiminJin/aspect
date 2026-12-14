# Overnight checkpoints

Started 2026-12-14 07:53 UTC, reserve from 14:23, deadline 14:53 UTC. Clean tracked c5a7a9e8a70b8d277efa0eb50eae9f50ca377c4d, 112 untracked files preserved. Scratch /tmp/overnight-c5a7a9e8a, initially 12 GiB free, 22 GiB memory available. One thread per rank, at most four workers. Stage 4A SDK and pilot SHA256 matched, as did both section probes. See [Stage 4A environment](../equation-contracts/REPRODUCE.md).

07:53 UTC · Next run the original controls using `bash "$three/production/controls.sh" "$sdk" "$w/prod"` and check reverse departure.

07:54 · 4B reverse reference failed at .3970646748417374, now zero. `python3 -B "$g/4b/departure.py"` passes 18 cases. Next private relink with `python3 -B "$g/4b/build.py" "$b" "$w/overlap"`.
