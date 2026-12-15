"""Resolve the integration error of the adverse, shrinking virgin test.

Subdivide at all changes of the cut topology. Compare at a fixed physical
width as well as a tenth of the cell size. The mesh still limits the field.
"""
import csv
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import brentq

from queries import grids, front, rule, directions
from cut_reference import physical, row

root=Path(sys.argv[1])
work=root/"narrow"
crossing=brentq(lambda s: physical(s,front)[1]-10.e6,front,front+.18)


def breaks(n,angle,shift,left,right):
    t=np.array([np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))])
    normal=np.array([-t[1],t[0]])
    grid=2./n*(np.arange(n+1)[:,None]-n/2+[shift,-.7*shift])
    vertices=np.stack(np.meshgrid(*grid.T),axis=-1).reshape(-1,2)
    points=list(.5+vertices[abs(vertices@normal)<.4]@t)
    for z in (-.4,.4):
        for j in range(2):
            if t[j]!=0.:
                points.extend(.5+(grid[:,j]-z*normal[j])/t[j])
    ends=np.sort([left,right]+[s for s in points if left<s<right])
    return [(a,b-a) for a,b in zip(ends,ends[1:]) if b-a>2.e-15]


def tests(n):
    for angle,shift in directions:
        for scale in sorted({16,n}):
            span=.2/scale
            center=crossing+1.e-4/scale
            pieces=breaks(n,angle,shift,center-span/2,center+span/2)
            for order in (4,12):
                x,w=np.hstack([rule(1,order,a,length) for a,length in pieces])
                assert abs(w.sum()-span)<2.e-14
                yield angle,shift,scale,center,span,x,w


rows=[]
for n in grids:
    points=list(tests(n))
    keys=[(a,b,front,1.,s,0.,8) for a,b,_,_,_,x,_ in points for s in x]
    if sys.argv[2]=="prepare":
        np.savetxt(work/f"queries-{n}",keys,fmt="%.17g")
        continue
    tables=[np.loadtxt(work/f"cuts-{n}-{ranks}/cuts.txt") for ranks in (1,2)]
    np.testing.assert_allclose(*tables,rtol=1.e-9,atol=1.e-10)
    assert len(tables[0])==len(keys)
    start=0
    for i,(angle,shift,scale,center,span,x,w) in enumerate(points):
        f=tables[0][start:start+len(x),6]
        start+=len(x)
        value,onset=row(x,w,f,center,span)
        if i%2==0:
            coarse=value
            continue
        s,weights=rule(1,64,center-span/2,span)
        true=np.array([physical(p,front)[1] for p in s])
        target,critical=row(s,weights,true,center,span)
        rows.append(dict(n=n,angle=angle,shift=shift,scale=scale,center_m=center,span_m=span,
                         raw_J_m=value,target_J_m=target,line_J_m=abs(value-coarse),
                         error_J_m=abs(value-target),onset_Pa=onset,physical_Pa=critical,
                         wrong=int(np.signbit(value)!=np.signbit(target)),frozen=0.))
if rows:
    for r in rows:
        envelope=max(q["line_J_m"]+q["error_J_m"] for q in rows
                     if (r["scale"],r["n"])==(q["scale"],q["n"]))
        r.update(envelope_J_m=envelope,resolved=int(abs(r["target_J_m"])>envelope))
        assert not (r["resolved"] and r["wrong"])
    with (root/"measure/narrow.csv").open("w") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
