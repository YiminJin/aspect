"""Bracket actual sign changes before comparing with the physical front.

Two nested 256-way subdivisions use only the previous FE signs. Estimate
which point decisions are resolved from adjacent meshes before consulting
the continuum. Neither diagnostic is part of the material law.
"""
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import brentq

from cut_reference import physical, drive
from queries import grids, directions, fixed, fronts, front, schedule
from scalar_check import save

root=Path(sys.argv[1])
level=int(sys.argv[2])
entries=list(dict.fromkeys(schedule()))
prior=None
rows=[]


def positions(angle,shift,moving,points):
    return [(angle,shift,p if moving else front,1.,.5 if moving else p,0.,8) for p in points]


def bracket(points,margin):
    changes=np.flatnonzero(np.diff(np.signbit(margin)))
    assert len(changes)==1
    j=changes[0]
    return points[j],points[j+1]


def refined(n,step):
    data=root/f"refine-{step}"
    one=np.loadtxt(data/f"cuts-{n}-1/cuts.txt")
    two=np.loadtxt(data/f"cuts-{n}-2/cuts.txt")
    np.testing.assert_allclose(one,two,rtol=1.e-9,atol=1.e-10)
    np.testing.assert_array_equal(np.signbit(one[:,10]-1),np.signbit(two[:,10]-1))
    return 1-one[:,10].reshape(len(directions),2,257)


for n in grids:
    original=np.loadtxt(root/f"precise/cuts-{n}-1/cuts.txt")
    measured=dict(zip(entries,1-original[:,10]))
    refined_signals=[refined(n,j) for j in range(level)]
    queries=[]
    margins=[]
    for i,(a,b) in enumerate(directions):
        for moving in (0,1):
            points=fronts if moving else fixed
            margin=np.array([measured[q] for q in positions(a,b,moving,points)])
            lo,hi=bracket(points,margin)
            margins.extend(margin)
            for trial in refined_signals:
                points=np.linspace(lo,hi,257)
                lo,hi=bracket(points,trial[i,moving])
            if level<2:
                queries.extend(positions(a,b,moving,np.linspace(lo,hi,257)))
            else:
                rows.append(dict(n=n,angle=a,shift=b,moving=moving,low_m=lo,high_m=hi,
                                 half_range_m=(hi-lo)/2))
    if level<2:
        np.savetxt(root/f"refine-{level}/queries-{n}",queries,fmt="%.17g")
        continue
    current=np.array(margins)
    envelope=max(abs(current-prior)) if prior is not None else np.inf
    prior=current
    resolved=abs(current)>envelope
    truth=np.tile([1-drive(physical(s,front)[1]) for s in fixed]+
                  [1-drive(physical(.5,p)[1]) for p in fronts],len(directions))
    wrong=np.signbit(truth)!=np.signbit(current)
    assert not np.any(wrong & resolved)
    for j,r in enumerate(rows[-2*len(directions):]):
        def signal(p):
            return 1-drive(physical(.5,p)[1] if r["moving"] else physical(p,front)[1])
        target=brentq(signal,.32,.56,xtol=1.e-15)
        first=(j//2)*(len(fronts)+len(fixed))
        indices=slice(first+len(fixed),first+len(fixed)+len(fronts)) if r["moving"] else slice(first,first+len(fixed))
        r.update(target_m=target,error_m=(r["high_m"]+r["low_m"])/2-target,
                 envelope=envelope,resolved=sum(resolved[indices]),wrong=sum(wrong[indices]),
                 resolved_wrong=sum((wrong & resolved)[indices]))
if rows:
    save(root/"measure/crossings.csv",rows)
