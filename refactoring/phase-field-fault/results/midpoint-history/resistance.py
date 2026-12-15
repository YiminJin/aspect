"""Matched resistance controls. Only the signed area integral drives line friction."""
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import brentq

from history import (G, L, mm, Slab, initial, advance, inventory, obstacle, save, check)

distance = .001
impedance = 2.5e5
ramp_rate = .0006


def aging(age,V,dt):
    x = abs(V)*dt/distance
    return age*np.exp(-x)+dt*(-np.expm1(-x)/x if x else 1.)


def resistance(law,age,V,h):
    if law=="linear":
        return impedance*V
    theta = aging(age,V,h)
    return 200*.015*np.arcsinh(V/.0002*np.exp((.06+.01*np.log(theta*.1))/.015))


def wall_rate(law,U,J,wall,age,dt):
    """Bracket V using the scalar wall work pair, at fixed retained damage."""
    def balance(V):
        um = U+V*dt/2
        return G*((wall-um)/L-um/J)-resistance(law,age,V,dt/2)
    return brentq(balance,-1.,1.,xtol=1.e-19)


def line(law,U,J,wall,age,n):
    dt = 1/n
    result = []
    for stage in ("unload","hold"):
        travel = 0.
        for i in range(n):
            target = wall*(1-(i+.5)*dt/2) if stage=="unload" else wall/2
            V = wall_rate(law,U,J,target,age,dt)
            U += dt*V
            travel += dt*abs(V)
            if law=="signed":
                age = aging(age,V,dt)
        result.append((U,travel,age))
    return result


def run(slab,law,du,n,callback=None):
    s = slab.s
    base,_ = initial(slab,2.4)
    age = 10.
    f = resistance(law,age,ramp_rate,0.)
    parent = inventory(slab,base["D"],base["t"]+f,base["T"]+f,base["a"])
    check(parent["a"]-slab.evaluate(parent["D"],parent["U"])["H"]*(parent["t"]-f)/G,0.)
    steps = []
    count = round(.6/du)
    for k in range(count+2*n):
        old_age = age
        if k<count:
            stage = "ramp"
            dt = 1/count
            u = 2.4+(k+.5)*du
            mid,test = slab.solve(parent["D"],u*mm,"slip",slab.guess(u),"ramp")
            V = ramp_rate
        else:
            # The resistance tests prescribe frozen phase after growth.
            if k==count:
                wall = parent["wall"]
                J = slab.evaluate(parent["D"],parent["U"])["J"]
                loaded = (parent["U"],J,wall,age)
            j = k-count
            dt = 1/n
            stage = "unload" if j<n else "hold"
            target = wall*(1-(j+.5)*dt/2) if j<n else wall/2
            V = wall_rate(law,parent["U"],J,target,age,dt)
            mid = slab.evaluate(parent["D"],parent["U"]+dt*V/2)
            test = dict(iteration=0,**obstacle(s,mid,parent["D"]))
        f = resistance(law,age,V,dt/2)
        mid["T"] += f
        mid["t"] = mid["t"]+f
        end,row = advance(slab,parent,mid,test,dt,stage,f=f)
        check(row["V"],V,1.e-14)
        if k>=count:
            check((end["wall"]+parent["wall"])/2,target,1.e-14)
        if law=="signed":
            age = aging(age,V,dt)
        # The nonuniform part of a at fixed d flips even with coherent line relaxation.
        distribution = mid["a"]/(s.weights@mid["a"])
        shape_error = s.weights@abs(end["a"]-end["U"]*distribution)
        if k>=count:
            check(end["a"]-end["U"]*distribution,-(parent["a"]-parent["U"]*distribution))
        if callback:
            callback(k,parent,mid,end,row,old_age,age)
        steps.append(dict(law=law,du=du,n=n,k=k,f=f,age=age,shape_error=shape_error,**row))
        parent = end
    return loaded,steps


def fixed_entry(law,U,J,wall,age,n):
    """Resolve only the hold, using the identical unload endpoint for every n."""
    travel = 0.
    for _ in range(n):
        V = wall_rate(law,U,J,wall,age,1/n)
        U += V/n
        travel += abs(V)/n
        if law=="signed":
            age = aging(age,V,1/n)
    return U,travel,age


def compare(slab,out):
    rows,detail = [],[]
    for law in ("linear","signed"):
        for du in (.1,.0125):
            for n in (4,16,64):
                loaded,steps = run(slab,law,du,n)
                U,J,wall,age = loaded
                if n==4:
                    coarse = line(law,*loaded,2048)
                    ref = line(law,*loaded,4096)
                if law=="linear":
                    stiffness = G*(1/L+1/J)
                    tau = impedance/stiffness
                    steady = wall*J/(L+J)
                    speed = -steady/2
                    entry = steady/2-speed*tau+(U-steady+speed*tau)*np.exp(-1/tau)
                    check(ref[0][0],entry,1.e-10)
                    check(ref[1][0],steady/2+(entry-steady/2)*np.exp(-1/tau),1.e-10)
                hold = steps[-n:]
                if n==4:
                    detail.extend(steps)
                step = hold[-1]
                entry = steps[-n-1]
                params = (law,entry["U"],J,wall/2,entry["age"])
                first = fixed_entry(*params,1024)
                last = fixed_entry(*params,2048)
                rows.append(dict(law=law,du=du,n=n,wall=wall,J=J,entry=steps[-n-1]["U"],
                                 U=step["U"],reference=ref[-1][0],travel=sum(r["travel"] for r in hold),
                                 ref_travel=ref[-1][1],ref_change=abs(ref[-1][1]-coarse[-1][1]),
                                 net=sum(r["change"] for r in hold),first=hold[0]["change"],
                                 last=step["change"],shape=step["shape_error"],
                                 local=sum(r["local"] for r in hold),age=step["age"],
                                 ref_age=ref[-1][2],age_change=abs(ref[-1][2]-coarse[-1][2]),
                                 same_entry_U=last[0],same_entry_travel=last[1],same_entry_age=last[2],
                                 hold_ref_error=abs(first[1]-last[1]),hold_age_error=abs(first[2]-last[2]),
                                 work=sum(r["friction"] for r in hold),minimum=min(r["lowest"] for r in steps[-2*n:]),
                                 error=sum(r["discrepancy"] for r in hold)))
    save(out,"resistance",rows)
    save(out,"friction_steps",detail)


def mesh_check(folder,out):
    slab = Slab(folder,"base-1024","Q2")
    rows = []
    for law in ("linear","signed"):
        for du in (.1,.0125):
            for n in (4,64):
                loaded,steps = run(slab,law,du,n)
                rows.append(dict(cells=slab.s.cells,law=law,du=du,n=n,
                                 travel=sum(r["travel"] for r in steps[-n:]),
                                 local=sum(r["local"] for r in steps[-n:]),
                                 age=steps[-1]["age"],U=steps[-1]["U"]))
    save(out,"resistance_mesh",rows)


if __name__=="__main__":
    folder,out = map(Path,sys.argv[1:3])
    compare(Slab(folder,"fine-2048","Q2"),out)
    mesh_check(folder,out)
