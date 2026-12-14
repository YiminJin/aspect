"""Fixed recoverable slip. All controls start with zero accepted damage."""
from pathlib import Path
import sys
import time

import numpy as np

from equilibrium import Section, precision, save, G, strength, toughness, slope
from measure import phase, shear, observe
from newton import solve

marks = (.05,.2,.5,1.,1.8,2.4,2.55,2.87,3.05,3.2)


def virgin(s):
    lower = np.zeros(s.count,dtype=precision)
    lower.setflags(write=False)
    return lower


def guess(s,u,width):
    if s.cells<=512:
        initial = s.initial(u,width)
        # Reduce the intact drive mismatch without prescribing a peak or width.
        threshold = np.sqrt(2*G*s.Kf/slope(0,s.m))
        for _ in range(6):
            initial *= s.evaluate(initial,u)["t"]/threshold
        return initial
    # Only the first iterate uses a solved coarser field.
    coarse = Section(128,s.ell,s.order,s.m)
    start,trace = solve(coarse,u,virgin(coarse),guess(coarse,u,width))
    assert start is not None,trace[-1]
    return phase(coarse,start["D"],s.control_x)


def loads(step):
    return sorted(set(np.round(np.arange(step,3.2+step/2,step),10)).union(marks))


def follow(folder,name,s,step,width=1.4):
    start = time.perf_counter()
    lower = virgin(s)
    rows,fields,profiles,failed,residuals = [],[],[],[],[]
    last = 0.
    t0 = np.sqrt(2*G*s.Kf/slope(0,s.m))
    work = 0.
    targets = loads(step)
    points = np.array([0.,.025,.05,.075,.1,.125,.25,.5,1.,1.5,2.])
    previous_a = np.zeros_like(points)
    while targets:
        u = targets.pop(0)
        initial = (guess(s,u,width) if not rows else
                   lower+(lower-previous)*(u-last)/(last-earlier))
        state,trace = solve(s,u,lower,initial)
        if state is None:
            failed.extend(trace)
            save(folder,name+"-failed",failed)
            assert rows and u-last>1.e-5,(name,u,trace[-1])
            targets[:0] = [(last+u)/2,u]
            continue
        row = observe(s,state,lower,trace)
        work += .5*(t0+state["t"])*(u-last)*toughness/strength
        rows.append(dict(**row,work=work,deficit=toughness-work))
        fields.append(state["D"])
        residuals.append(state["R"])
        a = shear(s,state,points)
        for x,d,value,change in zip(points,phase(s,state["D"],points),a,a-previous_a):
            profiles.append(dict(u=u,x=x,z=s.ell*x,d=d,a=value,delta_a=change))
        previous_a = a
        previous,lower = lower,state["D"]
        lower.setflags(write=False)
        earlier,last,t0 = last,u,state["t"]
    save(folder,name,rows)
    save(folder,name+"-points",profiles)
    np.savez_compressed(folder/(name+".npz"),coeff=np.array(fields),u=[r["u"] for r in rows],
                        residual=np.array(residuals),n=s.cells,ell=s.ell,m=s.m,q=s.order)
    print(name,len(rows),sum(r["iterations"] for r in rows),
          sum(r["iteration"]==0 for r in failed),round(time.perf_counter()-start,3),
          float(rows[-1]["D"]),float(rows[-1]["x50"]),flush=True)


def read(folder,name):
    with np.load(folder/(name+".npz")) as fields:
        s = Section(*(fields[key].item() for key in ("n","ell","q","m")))
        D = fields["coeff"]
        D.setflags(write=False)
        return s,fields["u"],D


def starts(folder):
    # Preserve failed attempts. Do not use either as accepted history.
    failures = []
    for n in (64,128,256,512):
        s = Section(n)
        old = virgin(s)
        state,trace = solve(s,.05,old,s.initial(.05,1.4))
        lower = state["D"]
        lower.setflags(write=False)
        for label,u,bound,initial in (("reuse",.1,lower,lower),("broad",.05,old,s.initial(.05,2.1))):
            result,trace = solve(s,u,bound,initial)
            save(folder,f"{label}-{n}",trace)
            failures.append(dict(test=label,n=n,accepted=result is not None,**trace[-1]))
    s = Section(64)
    state,trace = solve(s,.025,virgin(s),s.initial(.025,1.4))
    save(folder,"first-small",trace)
    failures.append(dict(test="small",n=64,accepted=state is not None,**trace[-1]))
    save(folder,"attempts",failures)


if __name__=="__main__":
    folder = Path(sys.argv[1])
    for name in sys.argv[2:]:
        if name=="starts":
            starts(folder)
            continue
        key,n = name.split("-")
        s = Section(int(n),ell={"wide":1/16,"thin":1/64,"wrong":1/16}.get(key,1/32),
                    order=12 if key=="quad" else 8,m=24 if key=="wrong" else None)
        follow(folder,name,s,{"coarse":.05,"fine":.0125}.get(key,.025),
               1.9 if key=="other" else 1.4)
