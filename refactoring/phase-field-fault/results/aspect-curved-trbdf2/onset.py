"""Entry probes from a solved pending low. No trial is an accepted continuation."""
import os
from time import perf_counter
from pathlib import Path
import numpy as np
from stages import ActivationPlane, Unpredicted, keys, root, save, restore, table, peak
from activation_plane import moments, section_error

previous = Path(os.environ["prev"])/"fe/fresh"


def parent_file(index):
    return previous/f"step{index:03}.npz"


def growth(o,solver,path,label):
    pair,pending = restore(path,o)
    state = pair[1]
    assert np.array_equal(np.flatnonzero(state.theta),np.arange(1154,1218))
    assert np.array_equal(pending,keys)
    before = state.slip.copy()
    data = []
    for n in (8,16,32,64,128,256,512,1024,2048,4096):
        end = state.time+7.8125e-9/n
        start = perf_counter()
        trial = solver.trial(state,end,pending)
        elapsed = perf_counter()-start
        save(root/"probes"/f"{label}{n}",trial,np.empty(0,int))
        for k,(s,old,rows) in enumerate(((trial[0],state,trial[2]),(trial[1],trial[0],trial[3]))):
            C,D = moments(o,s)
            live = np.flatnonzero((C>0)&(state.theta==0))
            assert np.array_equal(live,keys)
            assert peak(section_error(C,D,s.f,s.slip))<1.e-11
            assert np.array_equal(state.slip,before) and np.all(s.birth[live]==state.time)
            assert o.violation(s.d,old.d,rows)<1
            dt = s.time-state.time
            for j in keys:
                data.append(dict(run=label,n=n,stage=k,dt=dt,key=j,C=C[j],D=D[j],f=s.f[j],V=s.V[j],
                                 U=s.slip[j],age=s.theta[j],travel=s.travel[j],wall=elapsed))
            print(label,n,k,dt,peak(D[keys]/dt),peak(s.V[keys]),peak(s.f[keys]),s.d[4086],flush=True)
        table(root/(label+".csv"),data)


if __name__=="__main__":
    import sys
    o = ActivationPlane()
    (root/"probes").mkdir(exist_ok=True)
    if sys.argv[1]=="cold":
        path = parent_file(102)
    else:
        path = root/"fe"/sys.argv[1]/"step002.npz"
    growth(o,Unpredicted(o),path,sys.argv[1])
