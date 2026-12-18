"""Condense native evidence. Keep both tips. Files use SI unless labeled otherwise."""
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np
from chart import table, save, loading, here
from propagate import case


def chain(paths):
    digest = sha256()
    for path in paths:
        digest.update(sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def controls(root):
    old = table(here.parent/"finite-seed-entry/data/samples.csv")
    results = []
    for name,key in (("3_f_0_weak","3-0-6-30-64"),("3_f_0_strong","3-0-70-82-64")):
        folder = root/"work"/name
        new, = [r for r in table(folder/"samples.csv") if r["tag"]=="t16" and int(r["side"])==1]
        ref, = [r for r in old if r["case"]==key and float(r["us"])==16]
        start = loading.read(folder/"start.npz")[1]
        state = loading.read(sorted(folder.glob("step*.npz"))[-1])[1]
        audit = table(folder/"audit.csv")
        change = float(audit[-1]["fracture"])-float(table(folder/"preparation.csv")[0]["phase"])
        errors = dict(tip_error=abs(float(new["s020"])-float(ref["inner"])),
                      outer_error=abs(float(new["s002"])-float(ref["outer"])),
                      travel_error=abs(max(state.travel)-float(ref["travel"])),
                      # The 18B audit has already reflected its quadrant.
                      fracture_error=abs(change-float(ref["fracture"])))
        row = dict(name=name,reference=key,peak_change=max(state.d-start.d),
                   tip=new["s020"],outer=new["s002"],travel=max(state.travel),
                   clocks0=sum(start.theta>0),clocks=sum(state.theta>0),fracture_change=change,**errors)
        results.append(row)
        assert max(errors.values())<1.e-8,errors
    save(root/"data/controls.csv",results)


def physical(folder):
    rows = table(folder/"audit.csv")
    assert len(rows)%2==0
    data = dict(name=folder.name,steps=len(rows)//2,us=float(rows[-1]["time"])*1.e6)
    for key in ("momentum","divergence","gauge_Pa","ratio","projection","inventory","relative",
                "law_Pa","age","local","travel","weak","counterflow","excursion","moving",
                "ratio_age","identity","wall_error","reaction","components"):
        data[key] = max(float(r[key]) for r in rows)
    for key in ("untouched","wall_margin","min_C","dt"):
        data[key] = min(float(r[key]) for r in rows)
    data["dt_max"] = max(float(r["dt"]) for r in rows)
    for key in ("bulk","spring","fracture"):
        data[key] = float(rows[-1][key])
    for key in ("wall","radiation","friction","defect"):
        data[key] = sum(float(r[key]) for r in rows[1::2])
    data["abs_defect"] = sum(abs(float(r["defect"])) for r in rows[1::2])
    return data


def cost(folder):
    records = table(folder/"cost.csv")
    for r in records:
        if "backend" not in r:
            r.update(backend="SuperLU",reduced=0,symbolic="")
    runs = {r["from_step"]:r for r in records}.values()
    last = records[-1]
    data = dict(name=folder.name,steps=int(last["step"]),retries=int(last["retries"]))
    assert data["steps"]==sum(int(r["step"])-int(r["from_step"]) for r in runs)
    for k in ("probes","calls","iterations","corrections","reduced"):
        data[k] = sum(int(r[k]) for r in runs)
    for k in ("cpu","wall","build","assembly","factor","solve"):
        data[k] = sum(float(r[k]) for r in runs)
    data["umf_symbolic"] = sum(float(r["symbolic"]) for r in runs if r["symbolic"])
    data["umf_numeric"] = sum(float(r["factor"])-float(r["symbolic"]) for r in runs if r["symbolic"])
    data["superlu"] = sum(float(r["factor"]) for r in runs if not r["symbolic"])
    for key in ("peak_KiB","fill","bytes"):
        data[key] = max(int(r[key]) for r in runs)
    data["entry_rows"] = last["entries"]
    data["backend"] = "+".join(sorted({r["backend"] for r in runs}))
    return data


def collect(root,names):
    folders = [root/"work"/n for n in names]
    refs = [root/"reflected/work"/(k+"_f_0") for k in ("3","4","4s","3h")]
    dest = root/"data"
    save(dest/"physical.csv",[physical(f) for f in folders])
    save(dest/"cost.csv",[cost(f) for f in folders])
    records,retries,budgets = [],[],[]
    for folder in folders:
        paths = sorted(folder.glob("step*.npz"))
        spec = case(folder.name)
        s,release,targets = loading.restore(spec,paths[-1])
        assert not release.any() and abs(s.time-(16 if folder.name.endswith(("weak","strong")) else 44)*1.e-6)<1.e-16
        failed = sorted(folder.glob("unconverged*.npz"))
        if (folder/"retries.csv").exists():
            for row in table(folder/"retries.csv"):
                retries.append(dict(name=folder.name,**row))
        costs = table(folder/"cost.csv")
        first = next((r for r in costs if int(r["entries"])>0),None)
        latest = {}
        for r in costs:
            latest[r["from_step"]] = r
            if r is first or abs(float(r["time"])-16.e-6)<1.e-16:
                budgets.append(dict(name=folder.name,when="entry" if r is first else "16us",
                    step=r["step"],time=r["time"],
                    **{k:sum(float(run[k]) for run in latest.values())
                       for k in ("probes","corrections","cpu","wall")},
                    peak_KiB=max(int(run["peak_KiB"]) for run in latest.values()),bytes=r["bytes"]))
        records.append(dict(name=folder.name,steps=len(paths),time=s.time,
                            seed=chain([folder/"seed.npz"]),initial=chain([folder/"start.npz"]),
                            native=chain(paths),brackets=chain(sorted(folder.glob("high*.npz"))),
                            failed=chain(failed) if failed else ""))
    save(dest/"native.csv",records)
    save(dest/"budgets.csv",budgets)
    if retries:
        save(dest/"retries.csv",retries)
    save(dest/"suffix.csv",[dict(grid=f.name,steps=len(list(f.glob("step*.npz"))),
        native=chain(sorted(f.glob("step*.npz")))) for f in sorted((root/"old").iterdir())])
    for key in ("samples","centroid","profiles","passages","stress","events","release","preparation",
                "support","line"):
        rows = []
        for folder in [*folders,*refs]:
            src = folder/(key+".csv")
            if not src.exists():
                if key in ("support","line") and folder in refs:
                    continue
                assert key in ("events","release") or folder.name.endswith(("weak","strong"))
                continue
            for row in table(src):
                if key=="events":
                    row = dict(name=folder.name,**row)
                if folder in refs:
                    row["name"] += "_ref"
                rows.append(row)
        save(dest/(key+".csv"),rows)


if __name__=="__main__":
    base = Path(sys.argv[1])
    controls(base)
    if sys.argv[2:]:
        collect(base,sys.argv[2:])
