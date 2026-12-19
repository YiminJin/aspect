"""Condense the checked trajectories and retain all exceptions for review."""
from pathlib import Path
import argparse
import gzip
import numpy as np
from check20b import save, table, cases, bounds, wide, inputs, archive as neutral, source, common
from chart import Axis, L, H
from passage import selected, sides, marks


def archive(path,data):
    data.mkdir(exist_ok=True,parents=True)
    (data/(path.name+".gz")).write_bytes(gzip.compress(path.read_bytes(),mtime=0))


def locations(run,rows):
    """Map the normalized comparison indices back to the physical box."""
    spec = inputs(cases.get(run,cases["A"]))
    nx,ny = 12*spec.grid,8*spec.grid
    x,y = Axis(nx,L,spec.order,True),Axis(ny,H,spec.normal)
    for row in rows:
        key,index = row["quantity"],int(row["index"])
        where,a,b = "global","",""
        if key in ("V","theta","birth","f","slip","travel"):
            where,a,b = "station",x.x[index],0
        elif key in ("A","T","tau","pressure","local"):
            normal,strike = divmod(index,len(x.x))
            where,a,b = "section sample",x.x[strike],y.x[normal]
        elif key=="d":
            iy,ix,j,i = np.unravel_index(index,(ny,nx,3,3))
            where = "Bernstein coefficient"
            a,b = x.edges[ix]+i*x.h/2,y.edges[iy]+j*y.h/2
        elif key=="displacement":
            component,node = divmod(index,(2*nx-1)*(2*ny-1))
            j,i = divmod(node,2*nx-1)
            where = ("Q2 x","Q2 y")[component]
            a,b = x.edges[0]+(i+1)*x.h/2,y.edges[0]+(j+1)*y.h/2
        row.update(location=where,x_m=a,y_m=b)


def compare(run,metric,t,ref,other,side="",method=""):
    original,changed = map(wide,(ref,other))
    return dict(run=run,side=side,method=method,metric=metric,us=t,A=original,value=changed,
                change=changed-original,absolute=abs(changed-original),
                percent=100*(changed-original)/abs(original) if original else "")


def refinement(data):
    rows = []
    histories = table(data/"history.csv")
    traces = table(data/"traces.csv")
    observations = table(data/"passage.csv")
    hold = {r["run"]:r for r in table(data/"energy.csv") if r["start"]=="8" and r["end"]=="44"}
    for run in ("B","C"):
        def add(sample,k,t,side="",method=""):
            rows.append(compare(run,k,t,sample("A"),sample(run),side,method))
        for k in ("wall","bulk","spring","fracture","friction","radiation","signed","absolute"):
            add(lambda name:hold[name][k],"hold_"+k,44)
        for us in (0,8,11,28,40,44):
            for side in sides:
                def trace(name):
                    return selected([r for r in traces if r["run"]==name],us,side)
                for k in ("s020","s002","r020","r002","core_um"):
                    add(lambda name:trace(name)[k],k,us,side)
            def history(name):
                return selected([r for r in histories if r["run"]==name],us)
            for k in ("center_phase","center_um","center_age","center_V","center_Pa","end_V",
                      "wall","bulk","spring","fracture","friction","radiation","signed","absolute"):
                add(lambda name:history(name)[k],k,us)
            for k in ("mid_V","end_V"):
                def maximum(name):
                    return max(wide(r[k]) for r in histories if r["run"]==name and float(r["us"])<=us+1.e-9)
                add(maximum,"peak_"+k,us)
        for side in sides:
            for x in marks:
                for mode in ("0","1"):
                    def event(name):
                        result, = (r for r in observations if r["event"]=="joint" and r["run"]==name and
                                   float(r["x"])==x and int(r["side"])==side and r["interpolated"]==mode)
                        return result
                    for k in ("final_slip","final_travel","lower","upper"):
                        if event(run)["upper"] or k.startswith("final"):
                            add(lambda name:event(name)[k],k+"_"+str(x),44,side,mode)
    return rows


def balances(history):
    for start,end in ((0,8),(8,11),(8,28),(8,40),(8,44),(0,44)):
        a,b = (selected(history,t) for t in (start,end))
        changes = {k:wide(b[k])-wide(a[k]) for k in
                   ("wall","bulk","spring","fracture","friction","radiation","signed","absolute")}
        assert start!=8 or changes["wall"]==0
        yield dict(start=start,end=end,**changes)


def accumulated(run,history):
    """Compare sums from preparation only when both integrations have landed."""
    reference = table(source(neutral,cases[run])/"audit.csv")[1::2]
    assert len(reference)==len(history)
    work = dict.fromkeys(("wall","friction","radiation","defect"),wide(0))
    defect = wide(0)
    for actual,other in zip(history,reference):
        for key in work:
            work[key] += wide(other[key])
        defect += wide(actual["defect"])
        if common(wide(actual["time"]),wide(other["time"])):
            differences = {key:wide(actual[key])-work[key] for key in ("wall","friction","radiation")}
            differences["defect"] = defect-work["defect"]
            for key in ("bulk","spring","fracture"):
                differences[key] = wide(actual[key])-wide(other[key])
            yield dict(run=run,step=actual["step"],seconds=actual["time"],**differences)


def collect(root,data,runs):
    data.mkdir(exist_ok=True,parents=True)
    records = {}
    def append(name,rows):
        records.setdefault(name,[]).extend(rows)
    gates = dict(bounds,equation=1.e-11,capacity=1.e-11,transfer=1.e-11,row_error=1.e-12,virtual=1.e-9,
                 line_work=1.e-9,ratio_age=.43,wall_margin=0,min_C=0,slope=0)
    for name in runs:
        direct = name in cases
        dest = root/("stream" if direct else "checks")/name
        for key in ("events","errors","masks","differences","probes"):
            path = dest/(key+".csv")
            if path.exists():
                rows = table(path)
                if key in ("errors","differences"):
                    locations(name,rows)
                if key=="differences":
                    for r in rows:
                        if r["group"]!="unmatched":
                            print("At common clock or in same-parent replay",name,r)
                append(key,[dict(run=name,**r) for r in rows])
        checks = table(dest/"gates.csv")
        assert len(checks)==2*len(table(dest/"trajectory.csv"))
        for k,bound in gates.items():
            best = (min if bound==0 else max)(checks,key=lambda r:wide(r[k]))
            value = wide(best[k])
            assert (value>0 if bound==0 else value<=bound),(name,k,value)
            row = {"equation":"eq_station","min_C":"C_station","row_error":"row","wall_margin":"wall_row"}.get(k)
            append("extrema",[dict(run=name,quantity=k,value=value,limit=bound,
                                   step=best["step"],stage=best["stage"],seconds=best["time"],
                                   location=best[row] if row else "")])
        assert all(int(r["components"])==1 and wide(r["dt"])>0 for r in checks)
        for key in ("untouched","excursion","moving","relative","reaction","error_S","error_P","dt"):
            measure = min if key=="untouched" else max
            worst = measure(checks,key=lambda r:wide(r[key]))
            append("diagnostics",[dict(run=name,quantity=key,value=worst[key],step=worst["step"],
                                       stage=worst["stage"],seconds=worst["time"])])
        if direct:
            obs = root/"observations"/name
            history = table(obs/"history.csv")
            assert len(history)==1+len(checks)//2 and abs(wide(history[-1]["us"])-44)<1.e-9
            append("energy",[dict(run=name,**r) for r in balances(history)])
            trajectory = table(dest/"trajectory.csv")
            append("cumulative",accumulated(name,trajectory))
            append("stations",[dict(run=name,**r) for r in trajectory if int(r["grant"])])
            for key in ("history","traces","passage","growth"):
                append(key,table(obs/(key+".csv")))
            points = table(obs/"observations.csv")
            append("new",[r for r in points if float(r["x"])==2.5 and r["interpolated"]=="0"])
            archive(obs/"observations.csv",data/name)
        for file in ("gates.csv","trajectory.csv"):
            archive(dest/file,data/name)
        archive(root/"logs"/name,data/"logs")
    for key,rows in records.items():
        save(data/(key+".csv"),rows)
    if set(cases).issubset(runs):
        save(data/"refinement.csv",refinement(data))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("root","data"):
        parser.add_argument(field,type=Path)
    parser.add_argument("runs",nargs="+")
    args = parser.parse_args()
    collect(args.root,args.data,args.runs)
