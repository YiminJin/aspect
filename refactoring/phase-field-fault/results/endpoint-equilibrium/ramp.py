"""Apply M and TR to prescribed slip. Each intermediate phase limits the next phase."""
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
from endpoint import advance, initial, Slab, check, save
from line import section_data, integrate, reference, errors, counts
from evolution import G, L, gamma, alpha, b, aging, strength, State

speed = .0006


def age_stages(law,method,age,h):
    if law=="linear":
        return age,age
    if method=="M":
        return aging(age,speed,h/2),aging(age,speed,h)
    rate = speed/.001
    first = (age+alpha*h*(2-rate*age))/(1+alpha*h*rate)
    end = (age+h*(b*(2-rate*(age+first))+alpha))/(1+alpha*h*rate)
    assert min(first,end)>0
    return first,end


def prescribed(slab, method, n):
    h = 1/n
    t0 = perf_counter()
    parent = initial(slab,2.4)[0]
    states = []
    for i in range(n):
        stage = .5 if method=="M" else gamma
        middle,r1 = advance(slab,parent,.0024+speed*(i+stage)*h,grow=True)
        end,r2 = advance(slab,middle,.0024+speed*(i+1)*h,grow=True)
        states.append((parent,middle,end,r1,r2))
        parent = end
    return states,perf_counter()-t0


def measure(slab, method, law, states, seconds):
    n = len(states)
    h = 1/n
    age = 10.
    work = fric = row_work = local = changes = compatibility = 0.
    coeff = (0.,1.,0.) if method=="M" else (b,b,alpha)
    def energy(z,T):
        return z["bulk"]+L*(T*T-z["T"]**2)/(2*G),z["spring"],z["surface"]
    for i,(parent,mid,end,r1,r2) in enumerate(states):
        stage_age,after = age_stages(law,method,age,h)
        f = np.array([strength(law,speed,a) for a in (age,stage_age,after)])
        T = np.array([z["T"] for z in (parent,mid,end)])+f
        if i==0:
            incoming = energy(parent,T[0])
        for z,traction in zip((mid,end),f[1:]):
            d = slab.s.P@z["D"]
            H = 24*d*(1+d)/(1-d)**2
            compatibility = max(compatibility,max(abs(z["a"]-H*((z["t"]+traction)-traction)/G)))
        work += h*speed*(coeff@T)+L*(T[-1]**2-T[0]**2)/(2*G)
        fric += h*speed*(coeff@f)
        row_work += r1["obstacle"]+r2["obstacle"]
        local += r1["local"]+r2["local"]
        changes += np.count_nonzero((parent["D"]==0)&(end["D"]>0))
        age = after
    bulk,spring,surface = np.subtract(energy(end,T[-1]),incoming)
    wall = end["U"]+L*T[-1]/G
    return dict(cells=slab.s.cells,method=method,law=law,n=n,age=age,J=r2["J"],T=T[-1],wall=wall,
                age_error=age-(aging(10.,speed,1.) if law=="signed" else 10.),
                bulk=bulk,spring=spring,surface=surface,work=work,fric=fric,obstacle=row_work,
                defect=work-fric-bulk-spring-surface,local=local,compat=compatibility,opened=changes,
                kkt=max(r["kkt"] for *_,p,q in states for r in (p,q)),
                corrections=sum(r["iteration"] for *_,p,q in states for r in (p,q)),seconds=seconds)


def returns(slab, loaded, entry):
    model, signs = section_data(slab,loaded,entry["law"])
    start = State(.003,entry["age"],float(entry["wall"]))
    target = start.wall/2
    ref_parent, ru = reference(model,start,target,1.e-10)
    _, rh = reference(model,ref_parent,target,1.e-10)
    for n in counts:
        state = start
        for part,ref in (("unload",ru),("hold",rh)):
            state,result,peak = integrate(model,entry["method"],state,target,n)
            yield dict(cells=slab.s.cells,method=entry["method"],law=entry["law"],ramp=entry["n"],
                       n=n,part=part,U=state.U,age=state.age,travel=result["travel"],
                       fric=result["fric"],defect=result["defect"],**signs(peak),**errors(result,ref))


if __name__=="__main__":
    base,out = map(Path,sys.argv[1:3])
    paths,relaxation = [],[]
    for mesh in ("base-1024","fine-2048"):
        slab = Slab(base,mesh,"Q2")
        for method in ("M","TR"):
            for n in (6,12,24,48,96):
                states,sec = prescribed(slab,method,n)
                for law in ("signed","linear"):
                    path = measure(slab,method,law,states,sec)
                    paths.append(path)
                    relaxation.extend(returns(slab,states[-1][2],path))
                save(out,"loaded",paths)
                save(out,"relaxation",relaxation)
                print(mesh,method,n,sec,flush=True)
