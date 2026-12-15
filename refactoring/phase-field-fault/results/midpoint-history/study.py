"""Fixed physical durations. Every branch starts at its own immutable accepted state."""
from pathlib import Path
import sys
import time
import numpy as np
from history import Slab, initial, ramp, branch, obstacle, save


def experiments(folder,output,name,space):
    slab = Slab(folder,name,space)
    rows,summary,starts,failures = [],[],[],[]
    inputs = (.1,.05,.025,.0125,.00625)
    if name in ("base-128","base-512"):
        inputs = inputs[:-1]
    if name in ("base-4096","quad-2048"):
        inputs = (.1,.0125)

    def path(label,steps):
        error,work,signed,absolute,travel = (0.,)*5
        for j,row in enumerate(steps):
            error += row["discrepancy"]
            work += row["wall_work"]
            signed += row["change"]
            absolute += row["local"]
            travel += row["travel"]
            rows.append(dict(label=label,step=j,du=du,**row,center=row.get("center_pct",np.nan),
                             endpoint_l1=row.get("L1",np.nan),cumulative_error=error,
                             cumulative_work=work,cumulative_change=signed,cumulative_local=absolute,
                             cumulative_travel=travel))

    def failure(e,stage):
        failures.append(dict(du=du,stage=stage,reason=str(e)))

    for du in inputs:
        before = time.perf_counter()
        raw = []
        def record(i,old,mid,new,row):
            raw.append(mid["R"])
        try:
            incoming,test = initial(slab,2.4)
            loaded,steps = ramp(slab,du,record=record)
        except ArithmeticError as e:
            failure(e,"ramp")
            continue
        path("ramp",steps)
        starts.append(dict(name=name,space=space,du=du,initial_weak=incoming["weak"],
                           initial_compat=incoming["error"],initial_kkt=test["kkt"],
                           T0=incoming["T"],end_T=loaded["T"],end_wall=loaded["wall"],
                           peak=loaded["D"].max(),max_mid_spread=max(r["spread_mid"] for r in steps),
                           max_end_spread=max(r["spread_end"] for r in steps),
                           max_weak=max(r["weak"] for r in steps),kkt=max(r["kkt"] for r in steps),
                           free=max(r["free"] for r in steps),wrong=max(r["wrong"] for r in steps),
                           work=sum(r["wall_work"] for r in steps),error=sum(r["discrepancy"] for r in steps),
                           obstacle=sum(r["obstacle"] for r in steps),remainder=sum(r["remainder"] for r in steps),
                           corrections=sum(r["iteration"] for r in steps)))
        for mode in ("slip","wall"):
            cases = [(1,4,"midpoint"),(1,4,"quiet")]
            if name in ("fine-2048","base-1024"):
                cases += [(1,4,"damped"),(2,4,"midpoint"),(4,4,"midpoint")]
                cases += [(1,n,"midpoint") for n in sorted({8,16,round(.6/du)})]
            for unloads,holds,control in cases:
                label = f"{mode}-{unloads}-{holds}-{control}"
                try:
                    trace,result = branch(slab,loaded,mode,unloads,holds,control,
                                          record if (unloads,holds,control)==(1,4,"midpoint") else None)
                except ArithmeticError as e:
                    failure(e,label)
                    continue
                if control=="quiet":
                    assert result["travel"]<1.e-12 and result["total_local"]<1.e-12
                path(label,trace)
                summary.append(dict(name=name,space=space,du=du,**result))
        np.savez_compressed(output/f"{name}-{space}-{du}-physical.npz",rows=raw)
        print(name,space,du,len(failures),round(time.perf_counter()-before,3),flush=True)
    prefix = name+"-"+space
    if rows:
        # All raw physical rows are evaluated. Keep extrema in the step table.
        for row in rows:
            for key in ("center_pct","L1","U_error"):
                row.pop(key,None)
        save(output,prefix,rows)
    for suffix,records in (("ramps",starts),("holds",summary),("failed",failures),("trace",slab.failures)):
        if records:
            save(output,prefix+"-"+suffix,records)


def diagnostics(folder,output):
    records = []
    slab = Slab(folder,"fine-2048","uniform")
    for start,du in ((1.8,.1),(1.8,.05),(1.8,.025),(2.4,.1)):
        try:
            end,rows = ramp(slab,du,3.2,start)
        except ArithmeticError as e:
            records.append(dict(start=start,du=du,result="ramp failed",detail=str(e)))
            continue
        target = (1. if start==1.8 else .75)*end["U"]
        test = obstacle(slab.s,slab.evaluate(end["D"],target),end["D"])
        records.append(dict(start=start,du=du,result="retained",detail=str(test)))
        try:
            mid,test = slab.solve(end["D"],target,"slip",end["D"].copy(),"post")
            records.append(dict(start=start,du=du,result="growth",detail=str(test)))
        except ArithmeticError as e:
            records.append(dict(start=start,du=du,result="post failed",detail=str(e)))
    save(output,"secondary",records)
    if slab.failures:
        save(output,"secondary_trace",slab.failures)


if __name__=="__main__":
    folder,out = map(Path,sys.argv[1:3])
    for name in sys.argv[3:]:
        if name=="secondary":
            diagnostics(folder,out)
        else:
            for space in ("uniform","Q2"):
                experiments(folder,out,name,space)
