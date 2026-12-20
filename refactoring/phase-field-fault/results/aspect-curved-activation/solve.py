"""Fresh independent FE branches. Save every midpoint, endpoint, grant and rejected search."""
from time import perf_counter
import sys
from activation_plane import ActivationPlane
from windows import root, partition
from evolution import ramp, window, integrate, restore


def solve(name):
    start = perf_counter()
    grid = ActivationPlane(8 if name=="strike" else 6,8 if name=="normal" else 6)
    parent = None
    directory = root/"fe"
    directory.mkdir(exist_ok=True)
    if name=="fresh":
        times = list(ramp())+window()
    elif name in ("strike","normal"):
        times = list(ramp())+[x for x in window() if x<=5.71875e-6]+partition("u8",5.71875e-6)
    else:
        free = name[0] in "uv"
        parent = directory/"fresh"/("step100.npz" if free else "step102.npz")
        pair,pending = restore(parent,grid)
        assert len(pending)==(0 if free else 196)
        assert (pair[1].theta>0).sum()==64
        times = partition(name,pair[1].time)
    integrate(grid,directory/name,times,parent)
    print("wall",perf_counter()-start,flush=True)


if __name__=="__main__":
    solve(sys.argv[1])
