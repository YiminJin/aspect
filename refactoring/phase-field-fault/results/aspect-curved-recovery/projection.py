"""Predict each grant directly from the four corners of tied DG cells, independently of cut lists."""
import argparse
from functools import lru_cache
import math
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from readback import load, save, geometry, arc, elevation, bend


def normal_x(s,y):
    """Abscissa at height y of the normal through the signed foot coordinate s, in m."""
    t = (abs(s)-bend)/(.25-bend)
    if t<=0. or t>=1.:
        return s
    slope = 1.28*t*t*(1-t)**2
    return s-slope*(y-math.copysign(elevation(abs(s)),s))


@lru_cache(None)
def project(nx,i,j):
    """x(s,y) increases with s because 1+p²−p'·(y−H) is positive here."""
    h = .75/nx
    x,y = i*h-.375,j*h-.25
    s = brentq(lambda q:normal_x(q,y)-x,-.375,.375,xtol=1.e-17)
    assert abs(normal_x(s,y)-x)<2.e-16
    return s


def interval(nx,cell):
    j,i = divmod(cell,nx)
    feet = [project(nx,i+di,j+dj) for di in (0,1) for dj in (0,1)]
    return min(feet),max(feet)


def union(pieces):
    cover = []
    for a,b in sorted(pieces):
        if cover and a<=cover[-1][1]:
            a1,b1 = cover.pop()
            a,b = a1,max(b1,b)
        cover.append((a,b))
    return cover


def material(coverage,x):
    return np.logical_or.reduce([(x>a)&(x<b) for a,b in coverage])


def length(coverage, side):
    total = 0.
    for a,b in coverage:
        left,right = sorted((side*a,side*b))
        if right>0:
            total += arc(right)-arc(max(left,0.))
    return total


def audit(archive,folder):
    name = folder.name
    nx,x,ds = geometry(archive,name)
    h = .75/nx
    first = load(folder/"blocks.csv")[0]["block"]
    assert first.startswith("20C10/")
    with np.load(archive/first[6:]/"start.npz") as a:
        live = a["etheta"]>0
        cells = np.flatnonzero((a["ed"]>0).reshape(-1,9).any(axis=1))
    coverage = union(interval(nx,int(cell)) for cell in cells)
    assert np.array_equal(live,material(coverage,x))
    events = load(folder/"formations.csv")
    for r,u in zip(events[::2],events[1::2],strict=True):
        assert int(r["side"])==-1 and int(u["side"])==1 and r["time"]==u["time"]
        assert r["ties"]==u["ties"]
        fired = sorted({int(key)//9 for key in r["ties"].split()})
        pieces = [interval(nx,cell) for cell in fired]
        next_cover = union(coverage+pieces)
        added = material(next_cover,x)&~live
        for event in (r,u):
            side = int(event["side"])
            selected = np.flatnonzero(added & (side*x>0))
            expected = np.fromstring(event["keys"],dtype=int,sep=" ")
            assert np.array_equal(selected,expected),(name,event["time"],selected,expected)
            weight = ds[selected].sum()
            assert abs(weight-float(event["length"]))<1.e-14
            after = length(next_cover,side)
            before = length(coverage,side)
            projected = after-before
            cells = [k for k in fired if side*(k%nx+.5-nx/2)>0]
            assert len(cells)==1
            j,i = divmod(cells[0],nx)
            ix,iy = (i,j) if side>0 else (nx-1-i,2*nx//3-1-j)
            x0,y0 = ix*h-.375,iy*h-.25
            yield dict(name=name,time=event["time"],side=side,cell=cells[0],row=iy,column=ix,
                       x0=x0,y0=y0,x1=x0+h,y1=y0+h,width=h,count=len(selected),weight=weight,
                       projected=projected,difference=projected-weight,before=before,after=after,
                       cells=projected/h,coverage_intervals=len(next_cover))
        live |= added
        coverage = next_cover


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive",type=Path)
    p.add_argument("measure",type=Path)
    p.add_argument("names",nargs="+")
    a = p.parse_args()
    for name in a.names:
        out = a.measure/name
        records = list(audit(a.archive,out))
        save(out/"projection.csv",records)
        print(name,len(records),"sides, max |length difference| (m)",
              max(abs(r["difference"]) for r in records),flush=True)
        for r in records:
            if r["side"]==1 and r["cells"]>.5:
                print(" ",float(r["time"])*1.e6,r["x0"],r["y0"],r["cells"],r["after"],flush=True)
