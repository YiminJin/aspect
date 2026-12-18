"""Connected traces at z=0 and through the center. Positive distances on either side."""
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import brentq

from chart import guide, joins, ell, H, peak, save, loading
from propagate import case
from observe import front

levels = (.002,.020)
markers = (1.75,2.25,2.40,2.50,2.75)


def values(t):
    return np.array([(1-t)**2,2*t*(1-t),t*t])


def restriction(a,b):
    """Control points of a quadratic Bernstein polynomial restricted to [a,b]."""
    return np.array([[(1-a)**2,2*a*(1-a),a*a],
                     [(1-a)*(1-b),a+b-2*a*b,a*b],
                     [(1-b)**2,2*b*(1-b),b*b]])


def curve(o,xi):
    return o.chart.ordinate(xi,guide(xi,o.chart.alpha)[0])


def panels(o,side):
    # rho(xi) on z=0 is monotone since its derivative is proportional to
    # alpha/.08 - beta*(1-rho^2/H^2), with constant sign for this family.
    knots = list(o.x.edges[o.nx//2:])+[1.5*ell,4*ell]
    for rho in o.y.edges:
        if min(0.,curve(o,side*6*ell)) < rho < max(0.,curve(o,side*6*ell)):
            knots.append(brentq(lambda x: curve(o,side*x)-rho,0.,6*ell,xtol=1.e-16))
    edges = sorted(set(knots))
    for l,r in zip(edges,edges[1:]):
        if r-l < 1.e-13:
            continue
        xi = side*(l+r)/2
        j = np.searchsorted(o.x.edges,xi)-1
        rho = curve(o,xi)
        contact = np.flatnonzero(abs(o.y.edges-rho)<1.e-14)
        rows = (contact[0]-1,contact[0]) if len(contact) else (np.searchsorted(o.y.edges,rho)-1,)
        for i in rows:
            yield l,r,i,j
        # An isolated meeting with a horizontal face at the join also
        # requires the other trace of the new strike cell.
        for x in (l,r):
            face = np.flatnonzero(abs(o.y.edges-curve(o,side*x))<1.e-14)
            if len(face):
                for i in (face[0]-1,face[0]):
                    if i not in rows:
                        yield x,x,i,j


def connected(o,d,side,level,segments):
    """Enclose each trace in restricted control hulls. Search left to right."""
    field = np.asarray(d,float).reshape(o.shape)
    stop = 6*ell
    for l,r,i,j in segments:
        if l >= stop:
            continue
        block = field[i,j]
        if block.min() >= level:
            continue
        def point(x):
            return (side*x-o.x.edges[j])/o.x.h,(curve(o,side*x)-o.y.edges[i])/o.y.h
        def gap(a,b):
            s,z = point(a)
            t,w = point(b)
            local = restriction(z,w)@block@restriction(s,t).T
            if np.min(local) >= level:
                return None
            if local[0,0] < level or b-a < 1.e-11*ell:
                return a
            m = (a+b)/2
            first = gap(a,m)
            return gap(m,b) if first is None else first
        found = gap(l,r)
        if found is not None:
            stop = min(stop,found)
    return stop/ell


def axial(o,d,side,segments):
    block = np.asarray(d,float).reshape(o.shape)
    if side < 0:
        block = block[::-1,::-1,::-1,::-1]
    nx,ny = o.nx//2,o.ny//2
    result = {}
    for level,key in zip(levels,("002","020")):
        result["r"+key] = min(front(block[ny:,nx, :,0],level,o.y.h/ell),
                             front(block[ny:,nx-1,:,2],level,o.y.h/ell))
        result["s"+key] = connected(o,d,side,level,segments)
        if o.chart.alpha == o.chart.beta*.08:
            check = min(front(block[ny,nx:,0],level,o.x.h/ell),
                        front(block[ny-1,nx:,2],level,o.x.h/ell))
            assert abs(check-result["s"+key])<1.e-9
    return result


def station(o,side,x):
    return int(np.flatnonzero(side*o.x.x >= x*ell)[::side][0])


def observe(o,fields,tag):
    """Keep finite markers distinct from the first material clocks."""
    times,passes,targets = [],[],[]
    pieces = {s:list(panels(o,s)) for s in (1,-1)}
    end = fields[0]
    for side in (1,-1):
        for x in markers:
            j = station(o,side,x)
            assert not np.isfinite(end.birth[j])
    found = set()
    last = 0.
    for k,end in enumerate(fields):
        for side in (1,-1):
            fronts = axial(o,end.d,side,pieces[side])
            core = end.slip[station(o,side,0.)]*1.e6
            times.append(dict(name=tag,step=k,side=side,us=end.time*1.e6,core=core,**fronts))
            for x in markers:
                j = station(o,side,x)
                slip = end.slip[j]*1.e6
                travel = end.travel[j]*1.e6
                exact = np.interp(side*x,o.x.x/ell,end.slip.astype(float))*1.e6
                exact_travel = np.interp(side*x,o.x.x/ell,end.travel.astype(float))*1.e6
                joint = fronts["s020"]>=x and slip>=.01 and travel>=1
                checks = dict(formed=np.isfinite(end.birth[j]),signed=slip>=.01,travel=travel>=1,
                              trace002=fronts["s002"]>=x,trace020=fronts["s020"]>=x,joint=joint,
                              exact=fronts["s020"]>=x and exact>=.01 and exact_travel>=1)
                values = dict(name=tag,side=side,x=x,station=j,xi=side*o.x.x[j]/ell,
                              arc=o.chart.arc(x*ell)/ell if k==0 else 0.)
                if k==0:
                    targets.append(values)
                for test,ok in checks.items():
                    key = (side,x,test)
                    if ok and key not in found:
                        found.add(key)
                        passes.append(dict(**dict(values,arc=o.chart.arc(x*ell)/ell),test=test,
                            step=k,lower=last*1.e6,upper=end.time*1.e6,birth=end.birth[j]*1.e6,
                            slip=slip,travel=travel,exact=exact,exact_travel=exact_travel,**fronts))
                    if test in ("formed","travel","trace002","trace020","joint") and key in found:
                        assert ok,key
        last = end.time
    for row in targets:
        for test in checks:
            if (row["side"],row["x"],test) not in found:
                passes.append(dict(**row,test=test,step="",lower=last*1.e6,upper="",birth="",
                                   slip="",travel="",exact="",exact_travel="",
                                   **{k:"" for k in fronts}))
    return times,passes


def run(root,name,check=False):
    folder = root/"work"/name
    o = case(name).plane()
    paths = [folder/"start.npz",*sorted(folder.glob("step*.npz"))]
    from types import SimpleNamespace
    fields = []
    for path in paths:
        with np.load(path) as raw:
            fields.append(SimpleNamespace(**{k:raw["e"+k] for k in ("time","d","slip","travel","birth")}))
    times,passes = observe(o,fields,name)
    save(folder/"front.csv",times)
    save(folder/"passages.csv",passes)
    print(name,times[-2],flush=True)
    if check:
        assert abs(float(fields[-1].time)-24.e-6) < 1.e-16
        for row in times[-2:]:
            j = station(o,row["side"],1.75)
            assert row["s002"] >= 1.75 and fields[-1].slip[j]>=1.e-8


if __name__ == "__main__":
    run(Path(sys.argv[1]),sys.argv[2],"--gate" in sys.argv)
