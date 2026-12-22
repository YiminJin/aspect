"""Restart on the committed pair. Advance a fixed-wall interval or reproduce the ramp."""
import argparse
from pathlib import Path
import os
import sys

import numpy as np

here = Path(__file__).resolve().parent
root = Path(os.environ["t"])
sys.path.insert(0,str(root/"lib/aspect-curved-spread"))
from common import (data, same, restore, trace, empty, peak, recover, check_pair, wide,
                    ActivationPlane, write, read, gamma, gate, G, work, energy, validate, save)
from advance import Continuation, Observations, checkpoint, targets

corner = 8.e-6


def archived(o, label, block):
    pair,pending = restore(data/"states"/label/block/"end.npz",o)
    records = data/"blocks"/label/block
    history = trace(records)
    assert pair[1].time==history["time"][-1]
    for stage in (0,1):
        for name in ("theta","V","f","slip","travel","birth"):
            values = getattr(pair[stage],name)[history["keys"]]
            assert np.array_equal(values,history[name][stage-2]),name
    with np.load(records/"ledger.npz") as ledger:
        totals,areas = ledger["totals"],ledger["areas"]
    row = read(records/"stages.csv.gz")[-1]
    assert np.array_equal(totals,[wide(row[k+"_total"]) for k in ("wall","friction","radiation")])
    assert np.array_equal(areas[:,history["keys"]],[history[k][-1] for k in work[1:]])
    return pair,pending,totals,areas


def state(o, name):
    if name.startswith("archive/"):
        _,label,block = name.split("/")
        return archived(o,label,block)
    if name=="initial":
        initial = o.initial_state()
        rows = o.direct(initial.d)
        return (initial,initial,rows,rows),empty,np.zeros(3,wide),np.zeros((2,o.ns),wide)
    return checkpoint(o,root/name)


def solve(o, name, parent, times, baseline=None, solver=None):
    old = parent[0][1]
    path = root/name
    if baseline is None:
        baseline = old
    stream = Observations(o,baseline,parent)
    runner = Continuation(o,stream,path)
    if solver is not None:
        runner.solver = solver
    runner.run(times)
    end = checkpoint(o,path)
    same(end[0],stream.pair)
    assert np.array_equal(end[1],stream.pending)
    assert np.array_equal(end[2],stream.totals) and np.array_equal(end[3],stream.areas)
    if old.time>=corner:
        assert all(r["external"]==r["wall_rule"]==0 and r["wall_total"]==parent[2][0]
                   and r["shear_lift"]==old.shear==82.e6 for r in stream.rows)
    return end


def replay(o, first, last):
    """Reconstruct full nominal FE pairs for the native field comparison."""
    parent = archived(o,"coarse",f"{first-1:02}")
    for index in range(first,last+1):
        block = f"{index:02}"
        folder = data/"blocks/coarse"/block
        times = np.loadtxt(folder/"targets.txt").tolist()
        name = "ramp/"+block
        if (root/name/"complete").exists():
            same(restore(root/name/"start.npz",o)[0],parent[0])
            parent = checkpoint(o,root/name)
        else:
            parent = solve(o,name,parent,times)
        # Only selected old blocks retain full mixed fields. All blocks
        # retain the complete station histories, both masks and work data.
        if (data/"states/coarse"/block/"end.npz").exists():
            reference = archived(o,"coarse",block)
            same(reference[0],parent[0])
            assert np.array_equal(reference[1],parent[1])
        with np.load(folder/"ledger.npz") as f:
            assert np.array_equal(f["totals"],parent[2]) and np.array_equal(f["areas"],parent[3])
        original,now = trace(folder),trace(root/name)
        for key in original.keys()-{"change"}:
            assert np.array_equal(original[key],now[key]),key
        print("Exact nominal ramp replay",block,len(now["time"]),flush=True)


def segment(o, name, parent, end_ns, steps, mode):
    initial = state(o,parent)
    left = initial[0][1].time
    clocks = list(targets(left,end_ns/1.e9,steps,mode=="nested",.5 if mode=="offset" else 0.))
    assert left>=corner or clocks[-1]<=corner
    solve(o,name,initial,clocks)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("operation",choices=("blocks","ramp"))
    parser.add_argument("args",nargs="+")
    args = parser.parse_args()
    plane = ActivationPlane()
    if args.operation=="ramp":
        replay(plane,*map(int,args.args))
    else:
        for arg in args.args:
            label,source,end,count,mode = arg.split(":")
            assert mode in ("equal","nested","offset")
            segment(plane,label,source,int(end),int(count),mode)
