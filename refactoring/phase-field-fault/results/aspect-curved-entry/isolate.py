"""Keep the accepted low and grants fixed. Change only the duration of the next pair."""
from check_entry import root, Plane, restore, recover, stage, work, table, checks, peak
from evolution import Equations
from plane import G, density
import numpy as np

o = Plane()
pair,pending = restore(root/"ref/step102.npz",o)
old = pair[1]
start = recover(o,old)
# Both DG traces at both tips, and the grounded reaction immediately
# across each horizontal and vertical face, include both consistency terms.
solver = Equations(o)
rows = []
for ns in (.66,2.6,4.56,6.,7.8125,9.,10.,11.,12.,(5.75e-6-old.time)*1.e9,15.625):
    before = start
    end_time = old.time+ns*1.e-9
    mid,end,_,_ = solver.trial(old,end_time,pending)
    h = (end_time-old.time)/2
    for k,(previous,s) in enumerate(((old,mid),(mid,end))):
        f = recover(o,s)
        stats = stage(o,old,previous,before,s,f,mid,h,h*(k+1))
        if k:
            stats.update(work(o,old,mid,end,start,f))
        checks(stats)
        for i in (3689,3768,4007,4086):
            keys = o.meet[i//9].indices
            changes = (s.d-old.d).copy()
            local = np.zeros_like(changes)
            local[i//9*9:i//9*9+9] = changes[i//9*9:i//9*9+9]
            interior = (o.surface@local)[i]/o.mass[i]
            neighbors = (o.surface@(changes-local))[i]/o.mass[i]
            drive = (f["surface"][i]-f["phase"][i])/o.mass[i]
            # Same FE field with local f artificially removed only from this row.
            intact = 1-(o.N[:,i].T@(o.w*(f["Z"]*G/85.e6)**2))[0]*density/o.mass[i]
            rows.append(dict(ns=ns,stage=k,row=i,new=stats["added"],damage=s.d[i],
                             live=(s.theta[keys]>0).sum(),margin=f["phase"][i]/o.mass[i],
                             own=interior,neighbor=neighbors,drive=drive,zero_force=intact+f["surface"][i]/o.mass[i]-1,
                             ratio=stats["ratio"],min_C=stats["min_C"],inventory=stats["inventory"],
                             identity=stats.get("identity",0)))
        print(ns,k,stats["added"],s.d[4086],s.d[3768],stats["ratio"],flush=True)
        before = f
    table(root/"isolate.csv",rows)
