"""Reopen native entry brackets. Challenge signs with independent energy differences."""
from pathlib import Path
import sys
from itertools import groupby
import numpy as np
from scipy.sparse.linalg import splu

from chart import loading, G, wide, magnitude, table, save, scale
from mechanics import Mechanics
from propagate import case, minimum
from physical import recover


def variation(o,s,fields,index):
    """One-sided energy difference after displacement and pressure equilibration.

    Hold f fixed, including zero in the intact candidate. Evaluate the exact
    quadratic bulk minimum increment in factored form to avoid subtracting
    two nearly equal large energies. The initial station support is empty.
    """
    v = np.zeros_like(s.d)
    v[index] = 1.
    p = o.N@v
    assert not fields["F"][p>0].any()
    Z = fields["Z"]-o.R*s.f[o.station]/G
    def forward(t):
        d = t*p
        H = magnitude*d*(1+d)/(1-d)**2
        delta = H/(1+H)
        A = o.K-o.B.T@scale(np.asarray(o.w*(fields["F"]+delta),float),o.B)
        rhs = o.B.T@(o.w*delta*Z)
        q = splu(A.tocsc(),permc_spec="MMD_AT_PLUS_A",diag_pivot_thresh=.001).solve(rhs.astype(float))
        elastic = -G/2*(o.w@(delta*Z**2)+q@rhs)
        fracture = t*(o.direct(s.d)[index]+.5*t*o.surface[index,index])
        return (elastic+fracture)/t/o.mass[index]
    a,b,c = (forward(wide(t)) for t in (2.e-6,1.e-6,5.e-7))
    return (4*(2*c-b)-(2*b-a))/3


def release(root,name,wide_probes=False):
    spec = case(name)
    o = spec.plane()
    solver = Mechanics(o,spec.pressure_MPa*1.e6,spec.birth_age)
    folder = root/"work"/name
    events = table(folder/"events.csv")
    rows = []
    for k,group in groupby(events,key=lambda row:int(row["step"])):
        group = list(group)
        parent,previous,queue = loading.restore(spec,folder/f"step{k-1:04d}.npz")
        assert not previous.any()
        low,mask,left = loading.restore(spec,folder/f"step{k:04d}.npz")
        high = loading.read(folder/f"high{k}.npz")[1]
        dt = queue[0]-parent.time
        assert (high.time-low.time)/dt < 2.e-6 and queue==left
        assert np.array_equal(mask,mask[::-1]) and mask.sum()==2
        release = mask[o.x.cell]
        assert not low.theta[release].any()
        mid,end = loading.read(folder/f"step{k+1:04d}.npz")
        assert np.all(mid.birth[release]==low.time) and np.all(end.birth==mid.birth)
        indices = [int(r["row"]) for r in group]
        lo,hi = [recover(o,s) for s in (low,high)]
        a,b = minimum(o,low,lo["phase"]),minimum(o,high,hi["phase"])
        assert min(a)>=-1.e-12 and max(a[indices])<2.e-9+1.e-12
        assert max(b[indices])<1.e-12 and min(b)<=1.e-12
        assert set(indices)==set(np.flatnonzero((b<min(b)+1.e-12)&(a<min(a)+1.e-12)))
        test = wide_probes and k in (int(events[0]["step"]),int(events[-1]["step"]))
        if test:
            states = []
            for sign in (-1,1):
                time = low.time+sign*min(.001*dt,(low.time-parent.time)/2,(queue[0]-low.time)/2)
                s = solver.trial(parent,time,spec.shear(time))[1]
                states.append((s,recover(o,s)))
        weights = o.metric.J
        now = recover(o,mid)
        capacity = o.integral(now["F"]*o.R)/G
        for i in indices:
            row = dict(name=name,step=k,row=i,us=low.time*1.e6,width=(high.time-low.time)/dt,
                       tied=len(group),low=a[i],high=b[i],min_C=min(capacity[release]),
                       min_slip=min(mid.slip[release]),min_age=min(mid.theta[release]))
            shape = o.N[:,[i]].toarray().ravel()
            row["surface"] = lo["surface"][i]/o.mass[i]
            row["driving"] = row["surface"]-a[i]
            row["Z_MPa"] = G*(o.w@(shape*lo["Z"]))/(o.w@shape)/1.e6
            row["J"] = (o.w@(shape*weights))/(o.w@shape)
            for key in ("before","after","fd_before","fd_after"):
                row[key] = ""
            if test:
                for key,(s,rec) in zip(("before","after"),states):
                    reaction = rec["phase"][i]/o.mass[i]
                    estimate = variation(o,s,rec,i)
                    row[key],row["fd_"+key] = reaction,estimate
                    assert abs(reaction-estimate)<1.e-10
                assert row["fd_before"]>0>row["fd_after"],row
            rows.append(row)
    save(folder/"release.csv",rows)
    print(name,len(rows),"tied rows",min(r["min_C"] for r in rows),flush=True)


if __name__=="__main__":
    release(Path(sys.argv[1]),sys.argv[2],"--probe" in sys.argv)
