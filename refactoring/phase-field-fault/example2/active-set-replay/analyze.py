"""Verify the private replays against the recorder and summarize timing and phase history."""
import csv
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import sys

import numpy as np
from replay import ROOT, WINDOWS, WORK
from attempt_history import attempts, traces

os.environ.setdefault("MPLCONFIGDIR", "/tmp/granite-active-set-mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(ROOT / "benchmarks/granite_fault_growth/amr"))
from granite_history import Case, compact, phase_summary

HERE = Path(__file__).resolve().parent
ARCHIVE = ROOT / "build-granite-event-timesteps/late/slip/output"
PRODUCTION = ROOT / "build-granite-pulse-front/stage2-from-2511/output"
LABELS = ("cold", "warm", "warm-repeat", "cold-repeat")



def write_csv(name, rows):
    with (HERE/name).open("w") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def parameters(node, path=()):
    if not isinstance(node, dict):
        yield path,node
    elif "value" in node:
        yield path,node["value"]
    else:
        for key, val in node.items():
            yield from parameters(val,(*path,key))


@lru_cache(maxsize=None)
def frame(folder, step):
    clock, strips, cells = compact(folder,step,2)
    np.testing.assert_array_equal(strips["section"],np.arange(48))
    coeff = {tuple([*base,*width]): patch.ravel() for base,width,patch in cells}
    return clock,strips,coeff,phase_summary(Case(folder),cells,16)


def phase_arrays(a,b):
    keys = sorted(a.keys() | b.keys())
    zero = np.zeros(9)
    return np.array([a.get(k,zero) for k in keys]), np.array([b.get(k,zero) for k in keys])


def rate_front(strips):
    v,x = strips["V"],strips["xi"]
    active = np.flatnonzero((strips["formed"]==1) & (v>=0.01))
    i,j = active[[0,-1]]
    assert np.array_equal(active,np.arange(i,j+1)) and i>0 and j<len(v)-1
    def cross(a,b):
        return x[a]+(.01-v[a])*(x[b]-x[a])/(v[b]-v[a])
    return np.array([cross(i-1,i),cross(j,j+1)])


@lru_cache(maxsize=None)
def tip_rows(folder,step):
    rows = {}
    for rank in range(2):
        with (folder/f"tip-rows-{step}-r{rank}.csv").open() as f:
            for row in csv.DictReader(f):
                key = row["cell"],int(row["row"])
                assert key not in rows
                rows[key] = float(row["residual_J_m"])
    assert len(rows)==18
    return rows


def check(reference, test, parent_dir, first, last=None):
    parent = frame(parent_dir,first)
    prev_x = prev_y = parent
    rows = []
    for step in range(first+1,(first+3 if last is None else last)+1):
        x,y = frame(reference,step),frame(test,step)
        t,ref,cr,fr = x
        u,alt,ca,fa = y
        data = dict(step=step,mid_s=(u+prev_y[0])/2,endpoint_s=u)
        failed = []
        def delta(key, old, new, atol, rtol=1e-7):
            d = np.abs(new-old)
            data[key] = np.max(d).item()
            if np.any(d>atol+rtol*np.abs(old)):
                failed.append(key)
        delta("endpoint_delta_s",t,u,1e-15,0.)
        delta("mid_delta_s",(t+prev_x[0])/2,(u+prev_y[0])/2,1e-15,0.)
        delta("dt_delta_s",t-prev_x[0],u-prev_y[0],1e-15,0.)
        np.testing.assert_array_equal(ref["xi"],alt["xi"])
        delta("flags_changed",ref["formed"],alt["formed"],0,0)
        data["formed_count"] = int(alt["formed"].sum())
        for key,name,atol in (("V","rate_delta_m_s",1e-11),("slip","slip_delta_m",1e-11),
                              ("age_s","age_delta_s",1e-11),("beta","angle_delta_rad",1e-7)):
            delta(name,ref[key],alt[key],atol)
        a,b = phase_arrays(cr,ca)
        delta("phase_delta",a,b,1e-9)
        old,new = phase_arrays(prev_y[2],ca)
        data["endpoint_bound_violation"] = max(0.,-new.min(),new.max()-1.)
        data["healing"] = max(0.,(old-new).max())
        if max(data["endpoint_bound_violation"],data["healing"])>128*np.finfo(float).eps:
            failed.append("endpoint_bounds")
        tr,ta = tip_rows(reference,step),tip_rows(test,step)
        assert tr.keys()==ta.keys()
        keys = sorted(tr)
        delta("tip_row_delta_J_m",np.array([tr[k] for k in keys]),np.array([ta[k] for k in keys]),1e-8)
        for level in ("001","005"):
            for axis in ("x","y"):
                key = axis+level+"_m"
                data[key] = fa[key]
                delta(key+"_delta",fr[key],fa[key],1e-11)
        for key in ("ahead_phi_sample_max","ahead_phi_abs_bound"):
            data[key] = fa[key]
            delta(key+"_delta",fr[key],fa[key],1e-9)
        for side,v,w in zip(("left","right"),rate_front(ref),rate_front(alt)):
            data[side+"_front_m"] = w
            delta(side+"_front_delta_m",v,w,1e-11)
        data["checks_failed"] = " ".join(failed)
        rows.append(data)
        prev_x,prev_y = x,y
    return rows


def timing(label, root, first):
    steps = range(first+1,first+4)
    dest = root/label
    log = (dest/"solver.log").read_text()
    assert json.loads((dest/"timing.json").read_text())["exit_code"]==0
    archive = dict(parameters(json.loads((PRODUCTION/"parameters.json").read_text())))
    actual = dict(parameters(json.loads((dest/"output/parameters.json").read_text())))
    differences = {p:(archive.get(p),actual.get(p)) for p in actual.keys()|archive.keys()
                   if actual.get(p)!=archive.get(p)}
    assert differences == {("Termination criteria","Termination criteria"):("end time","end step"),
                           ("Termination criteria","End step"):("100",str(steps[-1])),
                           ("Material model","Phase field fault","Allow filtered prescribed contact closure"):("false",None)}
    assert "Number of active cells: 738" in log and "36,829" in log
    history = attempts(dest)
    attempts_by_id = traces(dest,history)
    accepted = [r for r in history if r["outcome"]=="accepted"]
    assert [r["step"] for r in accepted]==list(steps)
    sets,records,ids = {},{},{}
    compare = []
    for i,row in enumerate(accepted):
        step = row["step"]
        out = dest/"output"
        with (out/f"granite-strips-{step}.csv").open() as f, (out/f"granite-strips-{step-1}.csv").open() as previous_frame:
            accepted_clock = float(next(csv.DictReader(f))["time_s"])
            prior_clock = float(next(csv.DictReader(previous_frame))["time_s"])
        assert abs(row["endpoint_s"]-accepted_clock)<=1e-15 and abs(accepted_clock-prior_clock-row["dt_s"])<=1e-15
        r = attempts_by_id[step,row["attempt"]]
        first_solve = r["solves"][0]
        assert first_solve["predict"]==int(label.startswith("warm") and i>0)
        for corr,s in r["solves"].items():
            records[step,corr] = s
            for event in ("release","block"):
                ids[(step,corr),event] = r[event][corr]
        releases,blocks = r["release"][0],r["block"][0]
        free = r["free"]
        previous = sets.get(step-1)
        sets[step] = free
        suffix = dict(free=len(free),shared=len(previous & free) if previous is not None else "",
                      wrong=len(previous-free) if previous is not None else "",
                      missed=len(free-previous) if previous is not None else "",
                      repeated_changes=len(releases+blocks)-len(set(releases+blocks)))
        timings = {k:row[k] for k in ("continuity_s","first_physical_s","later_physical_s","physical_corrections",
                                       "whole_step_s","returned_mechanics","projected_phase","slip_fraction","abs_log_age")}
        compare.append(dict(run=label,step=step,dt_us=1e6*row["dt_s"],**first_solve,releases=len(releases),
                            blocks=len(blocks),**suffix,**timings))
    return compare,sets,records,ids


def plot(rows):
    fig,axes = plt.subplots(2,2,figsize=(10.3,7.1),layout="constrained")
    colors = ["#205a85","#b84e22"]
    for (window,(first,_,_,_)),(ax,field) in zip(WINDOWS.items(),axes):
        steps = range(first+1,first+4)
        root = WORK if window=="1943" else WORK/window
        for i,base in enumerate(("cold","warm")):
            for rep in (False,True):
                label = base+("-repeat" if rep else "")
                r = [v for v in rows if v["run"]==label and v["step"] in steps]
                ax.plot(list(steps),[v["whole_step_s"] for v in r],"o--" if rep else "o-",
                        color=colors[i],alpha=.65 if rep else 1,label=label.capitalize())
        ax.set(xticks=list(steps),xlabel="Accepted step",ylabel="Whole-step wall time (s)",
               title=f"Restart after step {first}")
        ax.ticklabel_format(useOffset=False,axis="x")
        ax.legend(frameon=False,ncol=2)
        _,s,_,_ = frame(root/"cold/output",steps[-1])
        _,w,_,_ = frame(root/"warm/output",steps[-1])
        field.plot(s["xi"],s["V"],"-",color=colors[0],label="Cold")
        field.scatter(w["xi"],w["V"],s=17,facecolors="none",edgecolors=colors[1],label="Warm")
        field.axhline(.01,color=".5",lw=.8,ls=":",label="0.01 m/s")
        field.set(xlabel="Strip center (m)",ylabel="Signed midpoint slip rate (m/s)",title=f"Step {steps[-1]}, all 48 strips")
        field.legend(frameon=False)
    fig.savefig(HERE/"active-set-replay.png",dpi=175)
    plt.close(fig)


def main():
    rows,checks,solves,identities = [],[],[],{}
    for window,(first,parent,_,_) in WINDOWS.items():
        root = WORK if window=="1943" else WORK/window
        archive = ARCHIVE if window=="1943" else PRODUCTION
        known_sets = None
        for label in LABELS:
            times,sets,records,ids = timing(label,root,first)
            rows.extend(times)
            if known_sets is None:
                known_sets = sets
            for (step,correction),record in records.items():
                solves.append(dict(run=label,step=step,correction=correction,**record))
            identities[window+"/"+label] = {step:dict(free=sorted(free),
                                  cold_only=sorted(known_sets[step]-free),test_only=sorted(free-known_sets[step]),
                                  released=ids[(step,0),"release"],blocked=ids[(step,0),"block"])
                                  for step,free in sets.items()}
            for name,reference in (("archive",archive),("cold",root/"cold/output")):
                checks.extend(dict(run=label,reference=name,**r) for r in check(reference,root/label/"output",parent,first))
    write_csv("timings.csv",rows)
    write_csv("solves.csv",solves)
    write_csv("fields.csv",checks)
    (HERE/"coefficient-ids.json").write_text(json.dumps(identities,separators=(",",":"))+"\n")
    plot(rows)
    failed = [r for r in checks if r["checks_failed"]]
    different_ids = any(r["cold_only"] or r["test_only"] for steps in identities.values() for r in steps.values())
    print(f"Compared {len(checks)} frames. Failed field checks: {len(failed)}. Different terminal active sets: {different_ids}.")
    if failed or different_ids:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
