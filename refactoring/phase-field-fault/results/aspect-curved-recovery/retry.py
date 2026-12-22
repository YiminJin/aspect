"""Resume only from an accepted prefix, never from the latest failed proposal."""
import argparse

import numpy as np

from hold_fe import ActivationPlane, checkpoint, read, root
from trials import requests, run


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source")
    p.add_argument("label")
    p.add_argument("--n",type=int,choices=(3,4),required=True)
    p.add_argument("--mode",choices=("root","guard","opposite","incoming"),default="guard")
    p.add_argument("--subdivide",type=int,default=1)
    a = p.parse_args()
    source = root/a.source
    assert (source/"failure.txt").is_file() and not (source/"complete").exists()
    o = ActivationPlane(n=a.n)
    parent = checkpoint(o,source)
    left = parent[0][1].time
    assert float(read(source/"cost.csv")[0]["time"])==left
    remaining = [t for t in requests(source) if t>left]
    assert remaining and a.subdivide>=1
    additions = [left+(remaining[0]-left)*k/a.subdivide for k in range(1,a.subdivide)]
    print("Unchanged parent",left,"first target",remaining[0],"insertions",additions,flush=True)
    run(o,a.label,source,additions+remaining,a.mode)
