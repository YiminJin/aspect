"""Independent inputs and comparisons for the private C++ M endpoint probe."""
from pathlib import Path
import sys

import numpy as np

from endpoint import Slab, advance, initial, check, save, mm
from evolution import G, L, State, Section, aging, strength, step


def cases(slab):
    for law in ("elastic", "signed"):
        signed = law == "signed"
        def point(U, age, d, v):
            data = slab.evaluate(d,U)
            f = strength(law,v,age) if signed else 0.
            data["f"] = f
            data["t"] += f
            data["wall"] = U+L*(data["T"]+f)/G
            return data
        age = 10.
        dt = 1/6
        base = initial(slab,2.4)[0]
        v = .0006
        parent = point(.0024,age,base["D"],v)
        for i in range(6):
            u = 2.4+i*.1
            middle,_ = advance(slab, base, (u+.05)*mm, grow=True)
            base,_ = advance(slab, middle, (u+.1)*mm, grow=True)
            after = aging(age,v,dt) if signed else age
            mid = point((u+.05)*mm,aging(age,v,dt/2),middle["D"],v)
            end = point((u+.1)*mm,after,base["D"],v)
            if i in (0,5):
                yield law+str(i), (parent,mid,end,dt,age,after,v,v,signed)
            parent, age = end, after

        d = base["D"]
        J = float(parent["J"])
        state = State(.003,age,float(parent["wall"]))
        half = state.wall/2
        model = Section(law,J,1.,1.)
        for i in range(8):
            dt = .25
            wall = half*max(1.,2-(i+1)/4)
            if signed:
                result = step(model,"M",state,wall,dt)
                midstate = result.stages[0].state
                v, instant = result.stages[0].speed,result.end.speed
                new = result.end.state
            else:
                new = State(J*wall/(L+J),age,wall)
                midstate = State((new.U+state.U)/2,age,(wall+state.wall)/2)
                v = instant = (new.U-state.U)/dt
            mid = point(midstate.U,midstate.age,d,v)
            end = point(new.U,new.age,d,instant)
            if i in (0,3,4,5,7):
                yield law+str(i+6), (parent,mid,end,dt,age,new.age,v,instant,signed)
            parent, state, age = end, new, new.age


def export(s, samples, path):
    with path.open("w") as stream:
        for label,(parent,mid,end,dt,age,after,v,instant,signed) in samples.items():
            print(label,dt,age,-1 if signed else 0,instant,file=stream)
            def strain(z):
                return (z["t"]-parent["t"])/G+z["a"]-parent["a"]
            for array in (parent["D"][s.ids], mid["D"][s.ids], parent["t"], parent["a"],
                          strain(mid), strain(end), end["D"][s.ids]):
                print(*array,file=stream)


def verify(s, samples, out, ranks):
    records = {key:[] for key in samples}
    for rank in range(ranks):
        path = out/f"replay-{ranks}"/"output"/f"section-{rank}.txt"
        rows, points = [], []
        for line in path.read_text().splitlines():
            kind,*fields = line.split()
            if kind=="case":
                label,*values = fields
                assert rows and points
                records[label].append((rows,points,np.array(values,float)))
                rows, points = [], []
            else:
                (rows if kind=="row" else points).append(list(map(float,fields)))
    for label, parts in records.items():
        parent,mid,end,dt,age,after,v,instant,signed = samples[label]
        width = .25
        j,mass,surface,residual,projection = np.vstack([p[0] for p in parts]).T
        j = j.astype(int)
        i,w,t,a,t1,a1,Y,delta,spring,rate = np.vstack([p[1] for p in parts]).T
        i = i.astype(int)
        w /= width
        assert np.all(np.bincount(i)==16) and np.all(np.bincount(j)==24)
        check(np.bincount(i,w),s.weights)
        summary = np.vstack([p[2] for p in parts])
        energy,change = summary[:,:2].sum(axis=0)/width
        left,right,f0,f1,travel,age_change,end0,end1 = summary[0,2:]
        check(summary[:,2:],np.tile(summary[0,2:],(ranks,1)))
        lower = mid["D"][s.ids]
        d = end["D"][s.ids]
        R = end["R"]
        expected = d-np.clip(d-R/(s.mass*s.Kf),lower,1.)
        scale = width/(24*s.Kf)
        from measure import energy as stored
        check(mass,width*s.dz/(24*3))
        check(surface/scale,end["surface"][j])
        check(residual/scale,R[j])
        check(projection,expected[j])
        check([energy,change],[stored(s,end["D"])[0],stored(s,end["D"])[0]-stored(s,parent["D"])[0]])
        check([left,right,w@rate,w@delta/dt],[v]*4)
        check([f0,f1,end0,end1],[mid["f"]]*2+[end["f"]]*2)
        check(age+age_change,after)
        if signed:
            check(travel,dt*abs(v))
        for actual,target in ((t,mid["t"]),(a,mid["a"]),(t1,end["t"]),(a1,end["a"]),
                              (Y,end["Y"]),(delta,end["a"]-parent["a"])):
            check(actual,target[i])
        check(w@spring,s.weights@(end["a"]*(end["t"]-end["f"])/2))
        check(w@(rate*f0),mid["f"]*v)
        yield dict(case=label,ranks=ranks,rows=len(j),mean=left,instant=instant,age=age+age_change,
                   age_error=abs(age+age_change-after),line_error=abs(left-v),
                   reaction_error=max(abs(f0-mid["f"]),abs(end0-end["f"])),
                   stress=max(abs(t1-end["t"][i])),shear=max(abs(a1-end["a"][i])),
                   drive=max(abs(Y-end["Y"][i])/(1+end["Y"][i])),
                   physical=max(abs(residual/scale-R[j])),projected=max(abs(projection-expected[j])),
                   power=abs(w@(rate*f0)-mid["f"]*v),signed=w@delta,local=w@abs(delta),
                   reflected=max(abs(2*a-parent["a"][i]-a1)))


if __name__ == "__main__":
    base,out = map(Path,sys.argv[1:3])
    slab = Slab(base,"base-128","Q2")
    samples = dict(cases(slab))
    if sys.argv[3] == "export":
        export(slab.s,samples,out/"states.txt")
    else:
        save(out,"operators",[row for ranks in (1,2) for row in verify(slab.s,samples,out,ranks)])
