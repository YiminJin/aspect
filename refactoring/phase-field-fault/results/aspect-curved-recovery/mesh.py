"""Continue only the mesh's own 20C.10 endpoint on the original nominal target list."""
import argparse
from pathlib import Path
from shutil import disk_usage

import numpy as np

# Load the hold preparation before its imports add older experiments to sys.path.
from spatial import seed
import hold_fe
from hold_fe import ActivationPlane, checkpoint, root, solve, targets
from phase_samples import store_phase

archive = Path(hold_fe.__file__).parent/"data"


def mesh(label, first, last, incoming=None, pack=False):
    nested = label=="time48"
    o = ActivationPlane(n=4)
    print(seed(o))
    with np.load(archive/label/"grid.npz") as grid:
        for key,actual in (("x",o.rays.foot*.0625),("ds",o.ds),("d",o.base),("core",o.core)):
            assert np.array_equal(grid[key],actual)
    assert 17<=first<=last<=32
    source = (archive if first==17 else root)/label/str(first-1)
    parent = checkpoint(o,source if incoming is None else root/incoming)
    for index in range(first,last+1):
        assert disk_usage(root).free>700_000_000
        nominal = archive/"coarse"/f"{index-9:02}"
        original = np.loadtxt(nominal/"targets.txt")
        left = parent[0][1].time
        assert left==(13000+2000*(index-17))/1.e9
        assert np.array_equal(original,list(targets(left,float(original[-1]),len(original),False)))
        times = list(targets(left,float(original[-1]),len(original),nested))
        tag = f"{label}/{index}"
        print("Restart",tag,left,len(times),"steps requested through",times[-1],flush=True)
        parent = solve(o,tag,parent,times)
        store_phase(root/tag)
        if pack:
            from bundle import reduce_block
            reduce_block(root/tag,o)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("label",choices=("mesh48","time48"))
    p.add_argument("first",type=int)
    p.add_argument("last",type=int)
    p.add_argument("--incoming")
    p.add_argument("--pack",action="store_true",help="Verify and compact each closed block before proceeding")
    a = p.parse_args()
    mesh(a.label,a.first,a.last,a.incoming,a.pack)
