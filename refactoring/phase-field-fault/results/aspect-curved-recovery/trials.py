"""Run the original windows, identical-time challenges and their independent continuations."""
import argparse
from pathlib import Path

import numpy as np

import hold_fe
from hold_fe import ActivationPlane, checkpoint, root, solve, same, read, restore, write, trace
from phase_samples import store_phase
from cycling import ObservedNewton

archive = Path(hold_fe.__file__).parent/"data"
failed = {"even2":"peakWindow/even2","shift1":"peakWindow/shift1",
          "early":"fine/06a","mesh":"mesh48/14a","nested":"time48/14a"}


def unchanged(left, right):
    same(left[0],right[0])
    for a,b in zip(left[1:],right[1:],strict=True):
        assert np.array_equal(a,b) and np.array_equal(np.signbit(a),np.signbit(b))


def equality(o, folder, saved):
    """Check the accepted prefix, pending set, two work ledgers and all stored fields."""
    records = read(saved/"stages.csv.gz")
    assert read(folder/"stages.csv.gz")[:len(records)]==records
    n = len(records)//2
    pair,pending = restore(folder/f"pair{n}.npz",o)
    old = checkpoint(o,saved)
    same(pair,old[0])
    assert np.array_equal(pending,old[1])
    new,h = trace(folder),trace(saved)
    assert np.array_equal(h["keys"],new["keys"])
    for key,values in h.items():
        actual = new[key] if key=="keys" else new[key][:2*n]
        assert np.array_equal(values,actual),key
    totals = [np.longdouble(records[-1][key+"_total"]) for key in ("wall","friction","radiation")]
    assert np.array_equal(old[2],totals)
    assert np.array_equal(old[3][:,h["keys"]],[new[k][2*n-1] for k in ("friction","radiation")])
    write(folder/"prefix.csv",[dict(steps=n,time=pair[1].time,exact=1)])
    print("Matched all",n,"prefix pairs, final state, permission and ledger",flush=True)


def run(o, label, source, times, mode, prefix=None):
    initial = checkpoint(o,source)
    folder = root/label
    solver = ObservedNewton(o,mode,folder)
    try:
        solve(o,label,initial,times,solver=solver)
    finally:
        solver.dump(folder)
        unchanged(initial,checkpoint(o,source))
        if (folder/"failure.txt").exists() and not (folder/"stages.csv.gz").exists():
            unchanged(initial,checkpoint(o,folder))
        if prefix is not None:
            equality(o,folder,prefix)
    store_phase(folder)
    return folder


def requests(path):
    return np.loadtxt(path/"targets.txt",ndmin=1).tolist()


def next_target(path, o):
    start = checkpoint(o,path)[0][1].time
    return next(x for x in requests(path) if x>start)


def experiment(a):
    o = ActivationPlane(n=4 if a.case in ("mesh","nested") else 3)
    saved = archive/failed.get(a.case,"peakWindow/"+a.case)
    if a.test=="window":
        assert o.nx==36 and a.case!="early"
        run(o,a.label,root/"origin/21",requests(saved),a.mode,saved if a.mode not in ("incoming","unpivoted") else None)
    elif a.test=="request":
        run(o,a.label,saved,[next_target(saved,o)],a.mode)
    elif a.test in ("resume","next"):
        source = root/a.source
        left = checkpoint(o,source)[0][1].time
        remaining = [x for x in requests(saved) if x>left]
        run(o,a.label,source,remaining[:1] if a.test=="next" else remaining,a.mode)
    elif a.test=="suffix":
        source = root/a.source
        left = checkpoint(o,source)[0][1].time
        assert left==requests(archive/"peakWindow/even0")[-1]
        times = [t for j in (21,22,23) for t in requests(archive/"coarse"/str(j)) if t>left]
        assert times==sorted(set(times)) and times[-1]==44.e-6
        run(o,a.label,source,times,a.mode)
    else:
        raise ValueError(a.test)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("test",choices=("window","request","resume","next","suffix"))
    p.add_argument("case",choices=(*failed,"even0","even1","shift0"))
    p.add_argument("label")
    p.add_argument("--mode",choices=("original","root","guard","opposite","incoming","unpivoted"),default="original")
    p.add_argument("--source")
    experiment(p.parse_args())
