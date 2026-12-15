"""Physical front at zero, translated mesh. Only the fixture knows the front."""
from pathlib import Path
import sys

import numpy as np

from reference import save, positions, exact, local, strength, speed, check, Kf
from columns import Columns, grid, resistance, age_trial


def observe(h, bulk, fraction, order, origin=None, direction=1):
    cut = -fraction*h
    knots = grid(-1.,1.,bulk,cut if origin is None else origin)
    mesh = Columns.build(knots,order)
    # Supply a piecewise affine rate at the native samples.
    prescribed = direction*speed*np.maximum(mesh.x,0.)
    V,f,power = mesh.evaluate(mesh.field(prescribed))
    check(V,prescribed,0.,2.e-14)
    check(f,resistance(prescribed)[0])
    # Account for each line segment by exact intersection. A column's
    # weight can straddle a geometric knot without mixing two different V.
    vertices = grid(-1.,1.,h,cut)
    ends = np.minimum(vertices[1:,None],mesh.edges[None,1:])
    starts = np.maximum(vertices[:-1,None],mesh.edges[None,:-1])
    lengths = np.maximum(0.,ends-starts)
    check(lengths.sum(axis=1),np.diff(vertices))
    check(lengths.sum(axis=0),mesh.length)
    check(np.sum(lengths@(V*f)),power)
    by_point = np.histogram(mesh.x,vertices,weights=mesh.length)[0]
    last = np.flatnonzero(V==0.)[-1]
    location = mesh.edges[last+1]
    record = dict(h=h,bulk=bulk,fraction=fraction,order=order,direction=direction,
                  location=location,left=mesh.x[last],right=mesh.x[last+1],
                  min_f=min(f),max_f=max(f),power=power,error=power-exact(0.,speed)[1],
                  count=len(V),segment_error=max(abs(lengths.sum(axis=1)-np.diff(vertices))),
                  by_point_error=max(abs(by_point-np.diff(vertices))))
    for name,a,b in [("fixed",-.1875,-.0625),("track",3*cut/8,cut/8)]:
        drive,onset,raw = mesh.phase(f,a,b)
        native,_,_ = mesh.phase(f,a,b,True)
        if np.isfinite(native):
            check(native,local)
        record.update({name:drive,name+"_onset":onset,name+"_raw":raw,
                       name+"_wrong":int(drive<=1.),name+"_sampled":int(np.isfinite(native))})
    return record


def sweep(root):
    # Move line and native mesh together at four scales. Keep the physical front,
    # thickness and both outer walls fixed. A second series fixes the bulk mesh.
    rows = [observe(1/n,1/n,z,8,direction=sign)
            for n in (1,2,4,8,16,32) for z in positions() for sign in (1,-1)]
    save(root,"translated",rows)
    separate = []
    for axis in ("line","bulk","order"):
        for level in (1,2,4,8,16,32):
            h = 1./level if axis=="line" else 1.
            bulk = 1./level if axis=="bulk" else 1./3
            order = level if axis=="order" else 8
            for z in (.08,.37,.75,.93):
                r = observe(h,bulk,z,order,origin=-.37 if axis=="line" else -z)
                separate.append(dict(axis=axis,level=level,**r))
    save(root,"separate",separate)


def inside(root):
    # Same geometry as the isolated Q1 experiment, including small end cuts.
    rows = []
    for z in positions():
        for split in (True,False):
            for order in (4,8,16,32):
                knots = np.array([0.,z,1.]) if split else np.array([0.,1.])
                mesh = Columns.build(knots,order,height=1.)
                q = speed*np.maximum(0.,mesh.x-z)
                V,f,power = mesh.evaluate(mesh.field(q))
                drive,onset,raw = mesh.phase(f,5*z/8,7*z/8)
                if split:
                    check(drive,local)
                physical = (1-z)*exact(0.,speed*(1-z))[1]
                # The last zero and first mobile sample give a bracket only.
                boundary = mesh.edges[np.count_nonzero(V==0.)]
                native = mesh.phase(f,5*z/8,7*z/8,True)[0]
                weights = mesh.length
                rows.append(dict(z=z,split=int(split),order=order,location=boundary,
                                 error=boundary-z,drive=drive,onset=onset,raw=raw,
                                 sampled=int(np.isfinite(native)),wrong=int(drive<=1.),
                                 power=power,power_error=power-physical,ratio=max(weights)/min(weights)))
    save(root,"inside",rows)


def ambiguous(root):
    # A continuous step in slope or a ramp with unresolved transition can give
    # exactly the same sampled array. The stationary test lies inside the gap.
    rows = []
    for n in (1,2,4,8,16,32):
        mesh = Columns.build(np.linspace(0.,1.,n+1),8,height=1.)
        j = 8*(n//2)+3
        left,right = mesh.x[j:j+2]
        gap = right-left
        interval = left+gap*np.array([.6,.8])
        for fraction in (.1,.9):
            z = left+fraction*gap
            # Linear join to a unit plateau. Neither version changes any sample.
            start = z
            end = z+.08*gap
            rates = np.where(mesh.x<start,0.,speed)
            # Supply the slip in the upper half only. A virgin test in
            # the lower quarter receives the common reaction in both states.
            q = np.zeros((len(rates),8))
            q[:,4:] = 2.*rates[:,None]
            V,f,work = mesh.evaluate(q)
            observed,onset,raw = mesh.phase(f,*interval)
            raw *= .25
            actual = speed if end<interval[0] else 0.
            physical = ((95.e6-resistance(actual)[0])/strength)**2
            exact_row = .25*Kf*(interval[1]-interval[0])/3*(1-physical)
            if fraction==.1:
                previous = V.copy()
            else:
                assert np.array_equal(V,previous)
            rows.append(dict(n=n,z=z,left=left,right=right,a=interval[0],b=interval[1],
                             inferred=mesh.edges[j+1],observed=observed,physical=physical,
                             onset=onset,raw=raw,exact_row=exact_row,power=work,station_V=mesh.at(interval.mean(),V),
                             exact_V=actual,trial_age=float(age_trial(1.,mesh.at(interval.mean(),V))),
                             actual_age=float(age_trial(1.,actual)),wrong=int((observed>1)!=(physical>1))))
    save(root,"ambiguity",rows)


if __name__=="__main__":
    root = Path(sys.argv[1])
    inside(root)
    sweep(root)
    ambiguous(root)
