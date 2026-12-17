"""Summarize the matched histories at fixed clocks and the integrated rates."""
from collections import defaultdict
from pathlib import Path
import sys

from hold import D, modes
from resolve import Continuation, peak
from measure import phase
from review_tables import archive, native_checks, read, si_checks
from verify import frames


def difference(end,start,key):
    return float(end[key])-float(start[key])


def window(series,start,end,key):
    return difference(series[end],series[start],key)/difference(series[end],series[start],"elapsed_s")


def analyze(root,n,law,refine,parts,tables):
    job = root/f"h{refine}-{parts}"/f"{n}-{law}"
    case = dict(n=n,law=law,refine=refine,parts=parts)
    records = read(job/"stations.csv")
    si_checks(job,case,tables)
    selected = refine==1 and parts==(8 if n==16 else 16)
    first = {}
    for mode in modes:
        path = [r for r in records if r["mode"]==mode]
        assert len(path)==parts+1 and float(path[parts]["elapsed_s"])==D/64
        p,q = path[0],path[parts]
        quarter = parts//4
        early = window(path,0,quarter,"mid_integral")
        late = window(path,parts-quarter,parts,"mid_integral")
        assert all(r["beta"]==p["beta"] and r["k"]==p["k"] for r in path)
        change = difference(q,p,"V")
        changes = [difference(b,a,"V") for a,b in zip(path[:parts],path[1:parts+1])]
        first[mode] = dict(mode=mode,k=p["k"],x=p["x"],q=p["q"],V0=p["V"],V=q["V"],
                           dV=change,V_early=early,V_late=late,dmean=late-early,
                           dVfixed=difference(q,p,"fixed_V"),dVlinear=difference(q,p,"linear_V"),
                           dVpeak=difference(q,p,"Vpeak"),increasing=sum(c>0 for c in changes),
                           fixed_early=window(path,0,quarter,"fixed_mid"),
                           fixed_late=window(path,parts-quarter,parts,"fixed_mid"),
                           d=q["d"],surface=q["surface"],f=q["f"],theta=q["theta"],U=q["U"])
        for i,r in enumerate(path):
            if i in (0,quarter,parts//2,parts-quarter,parts) and selected:
                tables["windows"].append(dict(**case,**r))
            if selected:
                tables["trajectory"].append(dict(**case,mode=mode,**{name:r[name] for name in
                    "q elapsed_s V speed Vpeak peak_k fixed_V d f theta cohesive U friction surface".split()}))
    effect = first["coupled"]["dV"]-first["frozen"]["dV"]
    for row in first.values():
        tables["refinement"].append(dict(**case,**row,effect=effect))
    for name in ("log","mechanism"):
        for row in read(job/(name+".csv")):
            if int(row["step"]) in (parts//4,parts) and selected:
                tables[name].append(dict(**case,**row))
    for mode in modes:
        path = [r for r in records if r["mode"]==mode]
        r = path[-1]
        tables["energy"].append(dict(**case,mode=mode,elapsed_s=r["elapsed_s"],
                **{k:r[k] for k in ("body","bulk","spring","surface","friction","defect")}))


def native_history(root,tables):
    """Pair C++ velocities with phase measured in the same endpoint exports."""
    s = Continuation(root/"input",16,"weak")
    folder = root/"hold/16-weak"
    for suffix in (".state",".bin"):
        name = "event4-coupled"+suffix
        assert (folder/name).read_bytes()==(root/"ramp/16-weak"/name).read_bytes()
    _,origin = frames(s,folder/"event4-coupled.bin")
    speeds = read(folder/"speeds.csv")
    for work,row in zip(read(folder/"work.csv"),speeds,strict=True):
        assert work["mode"]==row["mode"] and float(work["q"])==float(row["q"])
        _,end = frames(s,folder/(work["name"]+".bin"))
        k = int(row["k"])
        assert end[2][k]==float(row["after"])
        delta = end[0].b-origin[0].b
        assert min(delta)>=0 and (peak(delta)==0)==(row["mode"]=="frozen")
        row["d"] = phase(s,delta)[len(s.op.r)//2,k]
        row["max_b"] = peak(delta)
        row["theta"] = end[0].age[k]
        row["U"] = end[0].travel[k]
        tables["native_speeds"].append(row)
        tables["native_work"].append(work)


def collect(root,folder):
    tables = defaultdict(list)
    clocks = {(8,"weak"):[(1,4),(1,16),(1,32),(4,16)],
              (16,"weak"):[(1,4),(1,8)],
              (8,"strength"):[(1,16)]}
    for (n,law),runs in clocks.items():
        for refine,parts in runs:
            analyze(root,n,law,refine,parts,tables)
    native_checks(root,16,"weak","hold",tables)
    native_history(root,tables)
    archive(folder,tables)


if __name__=="__main__":
    collect(Path(sys.argv[1]),Path(sys.argv[2]))
