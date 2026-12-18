"""Recover a preempted run from the last checkpoint with audited cost counters."""
import sys

from experiment import case, loading, root, native
from control_paths import equal
sys.path.insert(0, str(native.prior))
from resolve_rows import join_resume

spec = case(*sys.argv[2:])
source = root/"work"/spec.name
n = int(native.table(source/"cost.csv")[0]["accepted"])
overlap = sorted(source.glob("step*.npz"))[n:]
restart = source/f"step{n:04d}.npz"
loading.restore(spec, restart)
print(spec.name, "resume", n, "overlap", len(overlap), flush=True)
loading.main(root/"resumed", spec, restart)
for j, path in enumerate(overlap, 1):
    equal(path, root/"resumed"/spec.name/f"step{j:04d}.npz")
join_resume(root, spec)
print(spec.name, "verified", len(overlap), flush=True)
