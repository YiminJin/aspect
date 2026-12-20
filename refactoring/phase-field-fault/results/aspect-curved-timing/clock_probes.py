"""Observe a reference at off-grid clocks. None of the probes advance the reference."""
import sys
import numpy as np

from probes import Probes
from trajectories import track, file, match, write
from stages import restore
from grids import interval


def clocks(source,ref,requested):
    a = track(requested)
    b = track(ref)
    common,_ = match(a,b)
    missing = np.ones(len(a.t),bool)
    missing[common] = False
    left,right = interval(source)
    for i in np.flatnonzero(missing):
        # Compare independent formation brackets separately. A low point
        # of the proposal may already lie inside the peer search interval.
        if a.first and i==a.first-1:
            continue
        t = a.t[i]
        # Sample complete aligned candidate histories against the primary
        # reference. Resolve all flagged intervals on the other placements.
        primary = requested in ("pending_e64-4","r8_u64-4") and ref.endswith("a256")
        critical = left-2.e-10<t<right+2.e-10
        entry = abs(i-a.first)<=3
        if primary or critical or entry or i in (0,len(a.t)//2,len(a.t)-2,len(a.t)-1):
            yield i,t


def observe(p,ref,targets):
    source = ref.split("_")[0]
    b = track(ref)
    observations = sorted((t,name,i) for name in targets for i,t in clocks(source,ref,name))
    last = 0.
    for t,name,i in observations:
        if t-last>4*np.spacing(t):
            j = np.searchsorted(b.t[1::2],t)
            old = restore(file(ref,j),p.o)
            assert old[0][1].time<t<=b.t[2*j+1]
            p.test(ref,j,old,t,"clock")
            last = t
        yield dict(run=name,index=i,other=ref,step=j,time=t,probe=len(p.cost))


if __name__=="__main__":
    ref,*targets = sys.argv[1:]
    tag = "at_"+ref
    trial = Probes(tag)
    write(tag,observe(trial,ref,targets))
    trial.finish()
