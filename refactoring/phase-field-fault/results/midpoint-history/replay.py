"""Compare the local C++ update, line condensation and ASPECT DG rows."""
from pathlib import Path
import sys
import numpy as np

from history import Slab, G, ramp, branch, check, save
from resistance import run, impedance

base,out = map(Path,sys.argv[1:3])


def cases():
    sample = {}
    for space in ("uniform","Q2"):
        slab = Slab(base,"base-128",space)

        def capture(i,parent,mid,end,row):
            if row["stage"]=="ramp" and i not in (0,5):
                return
            sample[f"{space}{row['stage']}{i}"] = slab,parent,mid,end,row,10.,10.,0.

        loaded,_ = ramp(slab,.1,record=capture)
        branch(slab,loaded,"wall",1,4,record=capture)
    for law in ("linear","signed"):
        def station(i,parent,mid,end,row,age,accepted):
            if i in (0,5,6,9,10,11,13):
                eta = impedance if law=="linear" else -1.
                sample[f"{law}{i}"] = slab,parent,mid,end,row,age,accepted,eta
        run(slab,law,.1,4,station)
    return sample


def export(sample):
    with (out/"states.txt").open("w") as stream:
        for label,(slab,parent,mid,end,row,age,accepted,eta) in sample.items():
            print(label,row["dt"],age,eta,file=stream)
            ids = slab.s.ids
            half_strain = (mid["t"]-parent["t"])/G+mid["a"]-parent["a"]
            for field in (parent["D"][ids],mid["D"][ids],parent["t"],parent["a"],half_strain):
                print(*field,file=stream)


def compare(sample,ranks):
    gathered = {key:[] for key in sample}
    for rank in range(ranks):
        rows,points = [],[]
        path = out/f"replay-{ranks}"/"output"/f"section-{rank}.txt"
        for line in path.read_text().splitlines():
            kind,*data = line.split()
            if kind=="case":
                label,*data = data
                gathered[label].append((np.array(rows),np.array(points),np.array(data,float)))
                rows,points = [],[]
            else:
                (rows if kind=="row" else points).append(list(map(float,data)))
    for key,records in gathered.items():
        slab,parent,mid,end,row,age,accepted,eta = sample[key]
        s = slab.s
        assert len(records)==ranks
        width = .25
        j,mass,surface,residual,p = np.vstack([r[0] for r in records]).T
        j = j.astype(int)
        assert np.all(np.bincount(j)==24)
        scale = width/(24*s.Kf)
        R = mid["R"]
        lower = parent["D"][s.ids]
        d = mid["D"][s.ids]
        expected = d-np.clip(d-R/(s.mass*s.Kf),lower,(1+lower)/2)
        i,w,t,a,t1,a1,Y,da,storage,remainder = np.vstack([r[1] for r in records]).T
        i = i.astype(int)
        w /= width
        assert np.all(np.bincount(i)==16)
        check(np.bincount(i,w),s.weights)
        sums = np.vstack([r[2] for r in records])
        E,change = sums[:,:2].sum(axis=0)/width
        left,right,f0,f1,travel,age_change = sums[0,2:]
        f = 0. if eta==0. else row["friction"]/row["change"]
        yield dict(case=key,ranks=ranks,rows=len(j),rate=left,rate_error=abs(left-row["V"]),
                   force_error=abs(f0-f),age_error=abs(age_change+age-accepted),
                   travel=travel if eta<0 else abs(left)*row["dt"],change=w@da,local=w@abs(da),
                   t_error=max(abs(t1-end["t"][i])),a_error=max(abs(a1-end["a"][i])),
                   drive=max(abs(Y-mid["Y"][i])/(1+mid["Y"][i])),
                   row_error=max(abs(residual/scale-R[j])),projection=max(abs(p-expected[j])),
                   surface=E,spring=w@storage,remainder=w@remainder,
                   energy_error=abs(E-end["surface"]),work_error=abs(w@remainder-row["remainder"]))
        check(mass,width*s.dz/(24*3))
        check(surface/scale,mid["surface"][j])
        check(residual/scale,R[j])
        check(p,expected[j])
        for actual,target in ((t,mid["t"]),(a,mid["a"]),(t1,end["t"]),(a1,end["a"]),
                              (Y,mid["Y"]),(da,end["a"]-parent["a"])):
            check(actual,target[i])
        check([E,change,w@storage,w@remainder,w@da,w@abs(da)],
              [end["surface"],end["surface"]-parent["surface"],end["spring"],
               row["remainder"],row["change"],row["local"]])
        check([left,right],row["V"])
        check([f0,f1],f)
        check(age_change,accepted-age)
        if eta<0:
            check(travel,row["travel"])


sample = cases()
if sys.argv[3]=="export":
    export(sample)
else:
    results = []
    for ranks in (1,2):
        for result in compare(sample,ranks):
            results.append(result)
            save(out,"operators",results)
