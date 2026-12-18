"""Discard and retry a live proposal across a cold process restart in the ramp."""
import ctypes
from pathlib import Path
import os
import sys
import numpy as np
from steering import Steering
from parents import parent, checkpoint, masks, digest
from evolve import attempt, key, manifest
from balance19c import recover, audit
from chart import loading, save


def replay(root):
    name,dose = "3_f_0_split",2
    spec,_,_ = parent(root,name,dose)
    folder = root/"work"/key(name,dose)
    path = checkpoint(folder,30)
    old,release,queue = loading.restore(spec,path)
    before = digest(path)
    solver = Steering(spec.plane(),spec)
    solver.library = ctypes.CDLL(os.environ["UMFPACK"])
    # Compute the trial and discard it before acceptance.
    raw = solver.trial(old,queue[0],spec.shear(queue[0]),release)
    assert loading.same(old,loading.restore(spec,path)[0])
    first,_,events,mask,todo = attempt(spec,solver,old,queue,release)
    assert not events and all(loading.same(a,b) for a,b in zip(raw[:2],first[:2]))
    dest = root/"interrupted.npz"
    loading.snapshot(dest,spec,old,*first[:2],mask,todo)
    result = checkpoint(folder,30.125)
    mid,end = loading.read(result)
    masks(result,old,mid,end)
    _,pending,targets = loading.restore(spec,result)
    assert np.array_equal(mask,pending) and targets==todo
    assert loading.same(first[0],mid) and loading.same(first[1],end)
    assert before==digest(path)
    checks,w,_ = audit(spec,solver,old,recover(solver,old),mid,end)
    try:
        loading.restore(parent(root,name,-dose)[0],result)
    except ValueError:
        pass
    else:
        raise AssertionError("cross-load checkpoint accepted")
    save(root/"data/restart.csv",[dict(parent=before,cold=digest(result),retry=digest(dest),
                  corrections=solver.corrections,ratio=max(r["ratio"] for r in checks),**w)])


if __name__=="__main__":
    replay(Path(sys.argv[1]))
