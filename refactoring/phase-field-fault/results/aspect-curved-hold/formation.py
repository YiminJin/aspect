"""Re-solve a rejected successor on a measured ladder. Never publish these trials."""
import sys
from time import perf_counter

import numpy as np

from hold_fe import (root, read, write, check_pair, recover, restore, same, save,
                     ActivationPlane, validate, solve, state, peak)
from common import Coupled, gate, permissions, empty


def probe(o, folder):
    events = read(folder/"events.csv")
    event = events[-1]
    j = int(event["step"])
    low,possible = restore(folder/"end.npz",o)
    before = restore(folder/(f"pair{j-1}.npz" if j>1 else "start.npz"),o)[0]
    high = restore(folder/f"high{len(events)}.npz",o)[0]
    denied = restore(folder/f"rejected{len(events)}.npz",o)[0]
    solver = Coupled(o)
    solver.incoming_stage = before[0]
    for previous in (denied,high,low):
        same(previous,solver.trial(before[1],previous[1].time,empty))
    grant,record = permissions(o,before[1],low,high,denied[1].time)
    assert np.array_equal(grant,possible)
    tied = np.fromstring(record["ties"],dtype=int,sep=" ")
    assert np.array_equal(tied,np.fromstring(event["ties"],dtype=int,sep=" "))
    old = low[1]
    original = restore(folder/"unaccepted.npz",o)[0]
    dt = original[1].time-old.time
    assert original[1].time==float(event["proposal"])
    prior = recover(o,old)
    rows = []
    print("low",old.time,"tied",tied,"permission",len(grant),flush=True)
    for depth in (0,1,2,3,4,5,6,7,8,9):
        start = perf_counter()
        fresh = Coupled(o)
        fresh.incoming_stage = low[0]
        trial = fresh.trial(old,old.time+dt/2**depth,possible)
        if depth==0:
            same(trial,original)
        same(restore(folder/"end.npz",o)[0],low)
        validate(o,old,trial)
        formed = np.flatnonzero((trial[0].theta>0)&(old.theta==0))
        assert np.all(np.isin(formed,possible))
        unused = np.setdiff1d(possible,formed)
        for k,(r,s,C,D,f) in enumerate(check_pair(o,old,trial,prior)):
            assert np.array_equal(formed,np.flatnonzero((C>0)&(old.theta==0)))
            for v in (C,D,s.theta,s.V,s.slip,s.travel,s.f):
                assert not np.any(v[unused])
            assert np.all(np.isinf(s.birth[unused]))
            ids = np.flatnonzero((s.d>0)&(old.d==0))
            touched = np.flatnonzero((o.meet[ids//9].sum(axis=0).A1>0)&(old.theta==0))
            assert np.array_equal(touched,formed)
            rows.append(dict(depth=depth,dt=r["dt"],time=s.time,stage=k,available=len(possible),
                             positive=len(formed),min_C=min(C[formed]),unused=len(unused),
                             unused_keys=" ".join(map(str,unused)),unused_m=sum(o.ds[unused]),
                             moved=" ".join(map(str,ids)),tied=event["ties"],
                             tied_movement=min(s.d[tied]-old.d[tied]),
                             tied_margin=min((f["phase"]/o.mass)[tied]),
                             reassembly=r["phase"],kkt=r["ratio"],virgin=r["minimum"],
                             check=not len(unused),new_speed=peak(s.V[formed]),
                             factors=fresh.corrections,elapsed=perf_counter()-start))
        print(depth,rows[-2],flush=True)
        write(folder/"permission_test.csv",rows)


def resume(o, source, destination, depth):
    """Take one smaller outgoing interval. Still hit every original requested time."""
    pair = state(o,source)
    start = pair[0][1].time
    clocks = [t for t in np.loadtxt(root/source/"targets.txt",ndmin=1) if t>start]
    first = start+(clocks[0]-start)/2**depth
    assert start<first<clocks[0]
    solve(o,destination,pair,[first,*clocks])


if __name__=="__main__":
    path,n,q,*args = sys.argv[1:]
    o = ActivationPlane(int(q),int(q),n=int(n))
    if args:
        resume(o,path,args[0],int(args[1]))
    else:
        probe(o,root/path)
