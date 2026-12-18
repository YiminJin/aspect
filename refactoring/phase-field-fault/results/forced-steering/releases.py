"""One-sided entry on all inactive columns, including staggered ends."""
from itertools import groupby
import ctypes
import os
import sys
from pathlib import Path
import numpy as np
from history19c import History
from chart import G, table, save, loading, columns, peak
from balance19c import recover
from propagate import minimum
from release19 import variation


def entries(h,challenge=False):
    o,folder,solver = h.o,h.folder,h.solver
    solver.library = ctypes.CDLL(os.environ["UMFPACK"])
    data = table(folder/"events.csv")
    for k,group in groupby(data,key=lambda row:int(row["step"])):
        group = list(group)
        prior = folder/f"step{k-1:04d}.npz"
        old,previous,queue = loading.restore(h.spec,prior)
        low,mask,targets = loading.restore(h.spec,h.paths[k])
        high = loading.read(folder/f"high{k}.npz")[1]
        dt = queue[0]-old.time
        assert 0<high.time-low.time<2.e-6*dt and targets==queue
        assert set(np.flatnonzero(mask))==set(int(r["column"]) for r in group)
        assert np.array_equal(columns(low.d,o)&~columns(old.d,o),previous)
        release = mask[o.x.cell]
        assert not low.theta[release].any()
        mid,end = h.read(k+1)
        assert np.all(mid.birth[release]==low.time) and np.array_equal(end.birth,mid.birth)
        left,right,after = [recover(solver,s) for s in (low,high,mid)]
        a,b = minimum(o,low,left["phase"]),minimum(o,high,right["phase"])
        C = o.integral(after["F"]*o.R)/G
        assert min(C[release])>0
        indices = [int(r["row"]) for r in group]
        assert min(a)>=-1.e-12 and max(a[indices])<2.e-9+1.e-12
        assert max(b[indices])<1.e-12 and min(b)<=1.e-12
        assert set(indices)==set(np.flatnonzero((b<=min(b)+1.e-12)&(a<=min(a)+1.e-12)))
        probe = challenge and k==int(data[0]["step"])
        if probe:
            fields = []
            for sign in (-1,1):
                t = low.time+sign*min(.001*dt,(low.time-old.time)/2,(queue[0]-low.time)/2)
                s = solver.trial(old,t,h.spec.shear(t),previous)[1]
                fields.append((s,recover(solver,s)))
        for i in indices:
            row = dict(name=h.tag,step=k,row=i,us=low.time*1.e6,relative_width=(high.time-low.time)/dt,
                       tied=len(indices),columns=int(mask.sum()),pending=int(previous.sum()),
                       low=a[i],high=b[i],min_C=min(C[release]),probes=group[0]["probes"],
                       before="",after="",variation_error="")
            if probe:
                slopes = [variation(o,s,w,i) for s,w in fields]
                err = max(abs(value-w["phase"][i]/o.mass[i]) for value,(s,w) in zip(slopes,fields))
                assert slopes[0]>0>slopes[1] and err<1.e-9,(i,slopes,err)
                row.update(before=slopes[0],after=slopes[1],variation_error=err)
            yield row


if __name__=="__main__":
    root = Path(sys.argv[1])
    h = History(root,sys.argv[2],int(sys.argv[3]))
    records = list(entries(h,"--challenge" in sys.argv))
    save(root/"data"/f"release-{h.tag}.csv",records)
    print(h.tag,len(records),records[0],flush=True)
