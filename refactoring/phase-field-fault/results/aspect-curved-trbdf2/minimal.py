"""Replay two complete pairs and substitute only the forces at one shared physical clock."""
from copy import copy
from pathlib import Path
import sys
import numpy as np
from audit_tr import ActivationPlane, check_pair, keys, recover, restore
from stages import Coupled, peak

saved = Path(__file__).resolve().parent/"data"/"counterexample"


def endpoint(o,name):
    parent,pending = restore(saved/(name+"-parent.npz"),o)
    trial,grant = restore(saved/(name+"-pair.npz"),o)
    assert not len(grant) and not len(pending)
    old = parent[1]
    if "--solve" in sys.argv:
        solver = Coupled(o)
        solver.incoming_stage = parent[0]
        fresh = solver.trial(old,trial[1].time,pending)
        for a,b in zip(fresh[:2],trial[:2]):
            assert peak(a.f-b.f)<1.e-6 and peak(a.V-b.V)<1.e-10
            assert np.array_equal(a.theta>0,b.theta>0)
        trial = fresh
    for _,s,_,_,_ in check_pair(o,old,trial,recover(o,old)):
        assert s.d[4007]==s.d[3768]==0
    return s


def substitute(o,a,b,reverse):
    assert a.time==b.time
    other = copy(a)
    other.f = a.f.copy()
    other.f[keys] = b.f[keys]
    assert peak(a.f-b.f)<.01
    r,s = (recover(o,x)["phase"]/o.mass for x in (a,other))
    for j in (4007,3768):
        tol = o.tol[j]/o.mass[j]
        print(f"{a.time:.17g} s, row {j}, own {r[j]:+.8g}, swapped {s[j]:+.8g}, tolerance {tol:.4g}")
        assert r[j]>tol and (s[j]>tol if reverse else s[j]<-tol)


if __name__=="__main__":
    plane = ActivationPlane()
    a,b = (endpoint(plane,n) for n in ("split","refined"))
    substitute(plane,a,b,False)
    substitute(plane,b,a,True)
