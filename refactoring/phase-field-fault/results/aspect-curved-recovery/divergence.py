"""Inspect apparent branch differences before advancing any window past 40.625 µs."""
from itertools import combinations

import numpy as np

from hold_fe import ActivationPlane, restore, root, trace, write
from fields import states
from paths import schedules
from window_checks import window
from front import front
from phase_samples import phases


def observations(o, names):
    for name in names:
        previous = restore(root/"origin/21/end.npz",o)[0][1]
        for path in window(name):
            h = trace(path)
            for j,(s,rows) in enumerate(states(o,path,False)):
                for i,key in ((3644,287),(4131,2084)):
                    side = -1 if key==287 else 1
                    k = np.searchsorted(h["keys"],key)
                    assert h["keys"][k]==key and o.meet[i//9,key]
                    C,D = h["C"][j,k],h["D"][j,k]
                    assert C>0
                    x,reach,radius = front(s.d,o.nx,side)
                    yield dict(name=name,time=s.time,stage=j%2,key=key,row=i,d=s.d[i],
                               moved=int(s.d[i]>previous.d[i]),increment=s.d[i]-previous.d[i],
                               signed=rows[i],tolerance=o.tol[i],lower=previous.d[i],
                               friction=h["friction"][j,k],radiation=h["radiation"][j,k],
                               theta=s.theta[key],birth=s.birth[key],V=s.V[key],f=s.f[key],C=C,D=D,
                               slip=s.slip[key],travel=s.travel[key],weight=o.ds[key],
                               reserve=(s.slip[key]+C*s.f[key]-D)/(abs(D)+abs(s.slip[key])+abs(C*s.f[key])),
                               x20=x[-1],s20=reach[-1],radius=radius[-1])
                previous = s


def transitions(name):
    """Count all transitions in the instantaneous mobility of every phase coefficient."""
    result = {}
    with np.load(root/"origin/21/end.npz") as start:
        initial = start["ed"]
        prior = start["ed"]>start["md"]
    tally = np.zeros_like(prior,dtype=int)
    for path in window(name):
        h = trace(path)
        for t,packed,d in zip(h["time"],h["masks"][:,0],phases(path),strict=True):
            now = np.unpackbits(packed,count=len(prior)).astype(bool)
            tally += now!=prior
            result[t] = now,tally.copy(),d
            prior = now
    return initial,result


def contrast():
    changes = []
    for a,b in combinations(schedules,2):
        start,x = transitions(a)
        other,y = transitions(b)
        assert np.array_equal(start,other)
        zero = np.zeros(len(start),int)
        s,t = zero,zero
        for time in sorted(x.keys() & y.keys()):
            m,i,d = x[time]
            n,j,e = y[time]
            net = (d>start)!=(e>other)
            excess = (i-s)-(j-t)
            ids = np.flatnonzero(m!=n)
            changes.append(dict(first=a,second=b,time=time,different=len(ids),
                                moving=" ".join(map(str,ids)),net=net.sum(),
                                net_ids=" ".join(map(str,np.flatnonzero(net))),
                                extra_left=np.maximum(excess,0).sum(),extra_right=np.maximum(-excess,0).sum(),
                                transitions=" ".join(f"{v}:{excess[v]}" for v in np.flatnonzero(excess))))
            if len(ids) or net.any() or np.any(excess):
                print(changes[-1],flush=True)
            s,t,start,other = i,j,d,e
    return changes


if __name__=="__main__":
    o = ActivationPlane()
    changes = contrast()
    rows = list(observations(o,schedules))
    assert max(abs(row["reserve"]) for row in rows)<1.e-11
    write(root/"guarded/motion.csv",changes)
    write(root/"guarded/focus.csv",rows)
    for r in rows:
        if r["key"]==287 and r["time"] in (4.05e-5,4.0625e-5):
            print(*(r[k] for k in ("name","time","moved","d","signed","C","f","V","slip","s20")))
