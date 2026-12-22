"""Add one physical target to a failed block. Reproduce the original accepted prefix."""
import argparse

import numpy as np

from hold_fe import ActivationPlane, root, state, same, restore, solve, read, gamma


def again(o,failed,previous,label,fraction,before):
    folder = root/failed
    assert "ArithmeticError: ('Newton'" in (folder/"failure.txt").read_text()
    parent,pending = restore(folder/"end.npz",o)
    left = parent[1].time
    times = np.loadtxt(folder/"targets.txt",ndmin=1).tolist()
    j = next(i for i,t in enumerate(times) if t>left)
    records = read(folder/"stages.csv.gz")
    if before:
        # If repeated shortening of the outgoing step fails, refine the
        # incoming interval too. Compare only the unchanged common prefix.
        assert 0<before<j
        j -= before
        left = times[j-1]
        records = [r for r in records if float(r["time"])<=left]
        assert len(records)%2==0 and float(records[-1]["time"])==left
        parent,pending = restore(folder/f"pair{len(records)//2}.npz",o)
    new = float(left+fraction*(times[j]-left))
    assert left<new<times[j]
    print("Insertion",left,new,times[j],flush=True)
    times.insert(j,new)
    incoming = state(o,previous)
    same(restore(folder/"start.npz",o)[0],incoming[0])
    try:
        solve(o,label,incoming,times)
    finally:
        expected = records
        actual = read(root/label/"stages.csv.gz")
        assert actual[:len(expected)]==expected
        pair,grant = restore(root/label/f"pair{len(expected)//2}.npz",o)
        same(pair,parent)
        assert np.array_equal(grant,pending)
        print("Reproduced accepted prefix",len(expected),"stages",flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("failed")
    p.add_argument("previous")
    p.add_argument("label")
    p.add_argument("--n",type=int,default=3)
    p.add_argument("--order",type=int,default=6)
    p.add_argument("--fraction",type=float,default=gamma)
    p.add_argument("--before",type=int,default=0,help="Refine this many requests earlier.")
    a = p.parse_args()
    again(ActivationPlane(a.order,a.order,n=a.n),a.failed,a.previous,a.label,a.fraction,a.before)
