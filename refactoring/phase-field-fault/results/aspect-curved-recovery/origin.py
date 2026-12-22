"""Replay the first eight requests from 39 µs and locate the ninth accepted step."""
import hold_fe
from hold_fe import ActivationPlane, checkpoint, solve, root, np, read, same, trace
from pathlib import Path
o=ActivationPlane()
archive=Path(hold_fe.__file__).parent/"data"
parent=checkpoint(o,archive/"coarse/20")
times=np.loadtxt(archive/"coarse/21/targets.txt")[:8].tolist()
q=solve(o,"origin/21",parent,times)
path=root/"origin/21"
assert len(read(path/"stages.csv.gz"))==18
assert read(path/"stages.csv.gz")==read(archive/"coarse/21/stages.csv.gz")[:18]
assert read(path/"events.csv")==read(archive/"coarse/21/events.csv")
for label in ("even0","even1","even2","shift0","shift1"):
    with np.load(archive/"peakWindow"/label/"start.npz") as old,np.load(path/"end.npz") as new:
        for k in old.files:
            assert np.array_equal(old[k],new[k]),(k,label)
print("Exact origin and 18 incoming stages",q[0][1].time)
