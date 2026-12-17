"""Check the two physical equilibria independently of iteration stopping."""
from pathlib import Path
import csv
import sys

import numpy as np

from resolve import Continuation, D, beta, incoming, pair, peak
from driver_checks import surface_rows
from damage_reference import age, magnitude, modulus, write
from measure import force


def check(s,left,lower,p,h,mode,v,midpoint):
    state = p.state
    old = left.state
    a = s.a if mode!="locked" else 0.
    f = force(s,p)
    rm,rd,_,_ = s.rows(state.x,state.b,state.load,old,a,h if midpoint else 0.,old.slip+h*v)
    d = s.d0+s.N@state.b
    _,_,_,A,tau = s.local(state.x,state.b)[:5]
    drive = magnitude*(1+3*d)/(1-d)**3*tau**2/(2*modulus)
    direct = surface_rows(s,state.b)-s.N.T@(s.op.w*drive)
    gap = state.b-lower.state.b
    assert min(gap)>=0 and max(state.b+s.initial)<1 and peak(state.b[~s.admissible])==0
    free = s.admissible & (gap>0)
    lower_rows = s.admissible & ~free
    mask = (s.initial==0) & s.admissible
    active = np.where(free,abs(direct),np.maximum(0.,-direct))*s.admissible
    worst = np.argmax(active)
    raw = np.where(free,abs(rd),np.maximum(0.,-rd))*s.admissible
    proj = peak(np.minimum(gap,direct/s.scale)[s.admissible])
    if mode=="frozen":
        assert peak(gap)==0
    else:
        assert proj<5.e-10
    prev_A = s.local(lower.state.x,lower.state.b)[3]
    assert peak(state.absolute-lower.state.absolute-abs(A-prev_A))<1.e-16
    assert peak(state.age-age(old.age,v,h))<1.e-14 and min(state.age)>0
    assert peak(state.slip-old.slip-v*h)<1.e-20
    assert peak(state.travel-old.travel-abs(v)*h)<1.e-20
    compat = peak(s.integrate(A-s.A0)-state.slip)
    assert peak(rm)<1.e-13 and compat<1.e-15
    if a:
        scale = 2.e-6*np.exp(-(.75+.01*np.log(state.age))/a)
        residual = 70.e6*a*np.arcsinh(p.rate/scale)+4203173.4*p.rate-f
        assert peak(residual)<1.e-6 and min(p.rate*f)>=0
    else:
        assert peak(p.rate)==0
    return dict(q=p.q,mode=mode,stage="m" if midpoint else "e",momentum=peak(rm[:s.nu]),
                continuity=peak(rm[s.nu:-s.ns]),compatibility=compat,free=int(free.sum()),
                virgin=int((mask & (state.b>0)).sum()),min_intact=min(direct[mask]),
                max_phase=max(state.b+s.initial),min_lower=min(direct[lower_rows]),projection=proj,
                i=worst,assembled=rd[worst],trace=direct[worst],raw=peak(raw),direct=peak(active),
                cancellation=peak(rd-direct))


def verify(root,n,law,group,hold):
    s = Continuation(root/"input",n,law)
    job = root/group/f"{n}-{law}"
    before,parents = {},{}
    rows = []
    # All solves already test the KKT system and work identity. For the
    # refined clocks repeat the independent field audit at the milestones
    # and the disputed coarse endpoint. Retest every native replay stage.
    full_r2 = n==16 and law=="weak"
    milestones = (group=="r4" or (group=="r2" and not full_r2) or
                  (group=="r1" and n==16 and law=="strength"))
    previous_step = {}
    with (job/"steps.csv").open() as stream:
        for record in csv.DictReader(stream):
            mode,name = record["mode"],record["name"]
            if milestones:
                key = (mode,float(record["left"]))
                if name.startswith(mode):
                    previous_step[mode,float(record["q"])] = name
                if not name.startswith("event") and name!="coupled127":
                    continue
                if key in previous_step:
                    left = pair(job,previous_step[key])[1]
                else:
                    left = incoming(root,n,law,int(group[1:]),mode)
            elif mode not in before:
                if hold:
                    refine = int(group.split("-")[0][1:])
                    before[mode] = pair(root/f"r{refine}"/job.name,"event4-coupled")[1]
                else:
                    before[mode] = incoming(root,n,law,int(group[1:]),mode)
            if not milestones:
                left = parents[mode] if name.startswith(("probe","event")) and mode=="coupled" else before[mode]
            assert float(record["left"])==left.q,(name,record["left"],left.q)
            mid,end = pair(job,name)
            dt = (end.q-left.q)*D
            assert mid.q==(end.q+left.q)/2
            for p,lower,h,center in [(mid,left,dt/2,True),(end,mid,dt,False)]:
                assert p.state.load==(left.state.load if hold else beta(p.q*D))
                row = check(s,left,lower,p,h,mode,mid.rate,center)
                rows.append(dict(name=name,**row))
            if name.startswith(mode):
                parents[mode] = left
                before[mode] = end
    write(job/"rows.csv",rows)
    evolving = [r for r in rows if r["mode"]!="frozen"]
    worst = max(evolving,key=lambda r:r["direct"])
    print(job,len(rows),max(r["virgin"] for r in rows),worst)
    assert worst["direct"]<s.tol


if __name__=="__main__":
    root,n,law,group = sys.argv[1:]
    verify(Path(root),int(n),law,group,group.startswith("h"))
