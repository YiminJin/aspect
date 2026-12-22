"""Restart a bounded clock study from a full accepted state, preserving the two stage clocks."""
import argparse

import numpy as np

from hold_fe import (root, ActivationPlane, restore, solve, read, trace, wide, state, gamma,
                     same, work)
from clocks import compare
from campaign import passage_windows
from phase_samples import store_phase


def parent_at(o,folder,step):
    """Read the complete accepted pair with its possible next grant and cumulative work."""
    assert step>0
    pair,pending = restore(folder/f"pair{step}.npz",o)
    row = read(folder/"stages.csv.gz")[step*2-1]
    h = trace(folder)
    assert pair[1].time==float(row["time"])==h["time"][step*2-1]
    assert int(row["grant"])==len(pending)
    totals = np.array([wide(row[key+"_total"]) for key in ("wall","friction","radiation")])
    areas = np.zeros((2,o.ns),wide)
    areas[:,h["keys"]] = [h[key][step*2-1] for key in work[1:]]
    return pair,pending,totals,areas


def split(start,times):
    grid = []
    for t in times:
        grid.extend([float(start+gamma*(t-start)),t])
        start = t
    return grid


def window(o,name,source,step,initial,count,depth):
    """The shifted grid bisects its first and last intervals. Each child takes two full pairs."""
    folder = root/source
    incoming = parent_at(o,folder,step) if step else state(o,initial)
    left = incoming[0][1].time
    base = read(folder/"stages.csv.gz")
    right = [float(r["time"]) for r in base[step*2+1:2*(step+count):2]]
    assert len(right)==count
    shifted = [(u+v)/2 for u,v in zip([left,*right[:-1]],right,strict=True)]+[right[-1]]
    paths = []
    for tag,times in (("even",right),("shift",shifted)):
        chain = []
        for level in range((depth if tag=="even" else 1)+1):
            label = f"{name}/{tag}{level}"
            path = root/label
            if not (path/"complete").exists():
                solve(o,label,incoming,times)
            if name in passage_windows:
                store_phase(path)
            if tag=="even" and level==0:
                for i in range(1,count+1):
                    reproduced = restore(path/f"pair{i}.npz",o)
                    old = restore(folder/f"pair{step+i}.npz",o)
                    same(old[0],reproduced[0])
                    assert np.array_equal(old[1],reproduced[1])
            if level:
                compare(o,chain[-1],path,root/"comparisons"/f"{name}-{tag}{level}.csv.gz")
            chain.append(path)
            times = split(left,times)
        paths.append(chain)
    for level in (0,1):
        compare(o,paths[0][level],paths[1][level],
                root/"comparisons"/f"{name}-offset{level}.csv.gz")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("source")
    p.add_argument("accepted",type=int)
    p.add_argument("count",type=int)
    p.add_argument("--initial",default="archive/coarse/45")
    p.add_argument("--depth",type=int,default=2)
    a = p.parse_args()
    window(ActivationPlane(),a.name,a.source,a.accepted,a.initial,a.count,a.depth)
