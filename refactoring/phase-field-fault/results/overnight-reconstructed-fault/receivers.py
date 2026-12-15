"""Original middle Bernstein row on a physical Cartesian FE cell.
Integrate along the actual normal intersection, then in s. The test
vanishes on all four faces and the whole cell is a virgin plateau.
"""
from pathlib import Path
import csv
import sys
import numpy as np

from queries import directions, rule
from cut_reference import physical, drive, K, critical


def cell_rule(n, angle, shift, target, order):
    pitch = 2/n
    t = np.array([np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))])
    normal = np.array([-t[1],t[0]])
    offsets = np.array([shift,-.7*shift])
    lo = pitch*(np.floor(((target-.5)*t-.29*normal)/pitch-offsets)+offsets)
    corners = lo+pitch*np.array([[0,0],[0,1],[1,0],[1,1]])
    assert min(corners@normal)>-.4 and max(corners@normal)<-.16
    ends = np.unique(.5+corners@t)
    q,w = rule(1,3)
    points, weights = [],[]
    for a,b in zip(ends,ends[1:]):
        if b-a<1.e-14:
            continue
        x, ds = rule(4,order,a,b-a)
        for s, length in zip(x,ds):
            origin = (s-.5)*t
            bounds = [(lo-origin)[i]/normal[i] for i in range(2) if normal[i]!=0.]
            other = [(lo+pitch-origin)[i]/normal[i] for i in range(2) if normal[i]!=0.]
            bottom = max(np.minimum(bounds,other))
            top = min(np.maximum(bounds,other))
            assert bottom<top
            z = bottom+q*(top-bottom)
            u,v = ((origin+z[:,None]*normal-lo)/pitch).T
            points.append(s)
            weights.append(length*(top-bottom)*(w@(4*u*(1-u)*v*(1-v))))
    assert abs(sum(weights)-pitch*pitch/9)<1.e-15
    return np.array(points),np.array(weights)


def tests(n):
    for angle,shift in directions:
        for name, head, center in (("fixed",.371,.431),("ahead",.44,.44+.031),
                                    ("behind",.32,.32+.065),("near",.371,.41854)):
            for order in (4,12):
                x,w = cell_rule(n,angle,shift,center,order)
                keys = [(angle,shift,head,1.,s,0.,8) for s in x]
                yield keys, w, dict(n=n,angle=angle,shift=shift,name=name,order=order,front=head,center=center)


def measure(f,w):
    mean = (f@w)/sum(w)
    onset = mean+np.sqrt(critical**2-((f-mean)**2@w)/sum(w))
    return K*((1-drive(f))@w),onset


root = Path(sys.argv[1])
rows = []
for n in (32,64,128):
    file = root/"precise"/f"receivers-{n}"
    unique = list(dict.fromkeys(q for queries,w,meta in tests(n) for q in queries))
    if sys.argv[2]=="prepare":
        np.savetxt(file,unique,"%.17g")
        continue
    table = np.loadtxt(root/f"precise/receivers-{n}-1/cuts.txt")
    assert len(table)==len(unique)
    values = dict(zip(unique,table))
    for queries,w,meta in tests(n):
        f = np.array([values[q][6] for q in queries])
        ref = np.array([physical(q[4],q[2])[1] for q in queries])
        raw,onset = measure(f,w)
        target,actual = measure(ref,w)
        assert abs(raw-K*(w@np.array([1-values[q][10] for q in queries])))<1.e-12
        rows.append(dict(**meta,raw_J_m=raw,physical_J_m=target,margin=abs(target),
                         error=abs(raw-target),onset_Pa=onset,target_Pa=actual,
                         release=int(raw<0),wrong=int(raw*target<0),frozen=0.))
if rows:
    for j,k in enumerate(rows):
        k["line_error"] = abs(k["raw_J_m"]-rows[j^1]["raw_J_m"])
        k["physical_quad"] = abs(k["physical_J_m"]-rows[j^1]["physical_J_m"])
    # Use a common error envelope from all angles/offsets in this grid.
    for test in rows:
        group = [r for r in rows if (r["n"],r["order"])==(test["n"],test["order"])]
        limit = max(r["error"]+r["line_error"]+r["physical_quad"] for r in group)
        test["envelope"] = limit
        test["resolved"] = int(test["margin"]>limit)
        assert not (test["wrong"] and test["resolved"])
    with (root/"measure/cells.csv").open("w") as out:
        writer=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
