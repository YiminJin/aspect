"""Compare installed granite output on geometric keys and physical clocks."""
import csv
import importlib
import json
from pathlib import Path
import re
import statistics
import sys

case=importlib.import_module("continue")
sys.path.insert(0,str(case.ROOT/"benchmarks/granite_fault_growth/amr"))
from granite_history import compact, Case, phase_summary
import numpy as np


def parameters(node,path=()):
    if not isinstance(node,dict) or "value" in node:
        yield path,node["value"] if isinstance(node,dict) else node
    else:
        for k,v in node.items():
            yield from parameters(v,(*path,k))


def settings(dest,label,last):
    load=lambda folder:dict(parameters(json.loads((folder/"parameters.json").read_text())))
    ref=load(case.ARCHIVE/"output")
    ref[("Solver parameters",case.OPTION)]="false" if label=="default" else "true"
    ref[("Additional shared libraries",)]=str(case.PLUGIN)
    if label=="rollback":
        ref[("Additional shared libraries",)]+=f", {case.WORK}/reject/libreject.release.so"
        ref[("Time stepping","List of model names")]+=", reject granite trial"
    if last is not None:
        ref[("Termination criteria","Termination criteria")]="end step"
        ref[("Termination criteria","End step")]=str(last)
    got=load(dest/"output")
    diff={str(k):(ref.get(k),got.get(k)) for k in ref.keys()|got.keys() if ref.get(k)!=got.get(k)}
    assert not diff,diff


def frame(folder,step,ranks):
    t,s,c=compact(folder,step,ranks)
    return t,s,{tuple([*o,*w]):b.flatten() for o,w,b in c},phase_summary(Case(folder),c,16)


def compare(label):
    dest,parent,_,last=case.CASES[label]
    metadata=json.loads((dest/"identities.json").read_text())
    ranks=metadata["ranks"]
    settings(dest,label,last)
    assert (dest/"launcher.exit").read_text().strip()=="0"
    log=(dest/"launcher.stdout").read_text()
    assert f"running with {ranks} MPI processes" in log and "738 (on 3 levels)" in log
    parts=re.split(r"(?=^\*\*\* Timestep \d+:)",log,flags=re.M)[1:]
    starts=[float(r["wall_s"]) for r in csv.DictReader((dest/"events.csv").open()) if r["event"].startswith("*** Timestep") or r["event"]=="process exit"]
    assert len(starts)==len(parts)+1
    rows=[]; attempts=[]
    prev_t,_,prev_coeff,_=frame(case.ARCHIVE/"output",parent,2)
    prev_ref=prev_t
    for i,chunk in enumerate(parts):
        step=int(chunk.split()[2][:-1])
        passes=list(map(int,re.findall(r"active-set passes (\d+)",chunk)))
        residuals=list(map(float,re.findall(r"maximum true relative residual (\S+)",chunk)))
        mech,kkt=map(float,re.findall(r"Midpoint iteration \d+, mechanics (\S+), projected phase (\S+)",chunk)[-1])
        assert max(residuals)<=8e-13 and mech<=1e-12 and kkt<=1e-7 and "retrying cold" not in chunk
        mode=re.findall(r"First midpoint phase working set: ([^\n]+)",chunk)
        assert mode==([] if label=="default" else ["cold" if i==0 else "previous accepted step"])
        accepted="Granite history accepted" in chunk
        assert accepted != ("Repeating the current time step" in chunk)
        a=dict(step=step,accepted=accepted,mode=mode[0] if mode else "default cold",passes=passes,
               wall_s=starts[i+1]-starts[i],max_true_relative=max(residuals),mechanics=mech,kkt=kkt)
        attempts.append(a)
        if not accepted:
            continue
        assert step==parent+len(rows)+1
        reference=case.ARCHIVE/"output" if label!="rollback" or step==2568 else case.ROOT/"build-granite-active-set-followup/cold-control/output"
        t,s,c,front=frame(dest/"output",step,ranks)
        rt,rs,rc,rf=frame(reference,step,2)
        row=dict(step=step)
        def check(name,val,baseline,floor,rel=1e-7):
            diff=np.abs(np.asarray(val)-baseline)
            row[name]=float(diff.max())
            assert np.all(diff<=floor+rel*np.abs(baseline)),(label,step,name,row[name])
        check("mid_s",(t+prev_t)/2,(rt+prev_ref)/2,1e-15,0)
        check("endpoint_s",t,rt,1e-15,0)
        assert len(s["section"])==48
        for key in ("section","formed","xi"):
            np.testing.assert_array_equal(s[key],rs[key])
        for col,floor in (("V",1e-11),("slip",1e-11),("age_s",1e-11),("beta",1e-7)):
            check(col,s[col],rs[col],floor)
        keys=sorted(c.keys()|rc.keys()|prev_coeff.keys())
        array=lambda v:np.array([v.get(k,np.zeros(9)) for k in keys])
        vals=array(c)
        check("phase",vals,array(rc),1e-9)
        row["bound"]=float(max(0.,-vals.min(),vals.max()-1))
        row["healing"]=float(max(0.,(array(prev_coeff)-vals).max()))
        assert max(row["healing"],row["bound"])<=128*np.finfo(float).eps
        for k in ("x001_m","x005_m","y001_m","y005_m","ahead_phi_abs_bound"):
            check(k,front[k],rf[k],1e-9 if "phi" in k else 1e-11)
        rows.append(row)
        prev_t,prev_ref,prev_coeff=t,rt,c
    assert len(rows)==last-parent
    counts=[a["passes"][0] for a in attempts]
    if label=="default":
        assert counts==[127,129],counts
    elif label=="rollback":
        assert counts==[127,3,3,1] and [a["accepted"] for a in attempts]==[True,False,True,True],counts
    elif label in ("warm","four"):
        assert counts[:3]==[127,3,1],counts
    if label!="rollback":
        assert all(a["accepted"] for a in attempts)
    result=dict(label=label,ranks=ranks,attempts=attempts,
                max_errors={k:max(r[k] for r in rows) for k in rows[0] if k!="step"})
    if label in ("warm","four"):
        warm_s=[a["wall_s"] for a in attempts[1:]]
        result.update(warm_median_s=statistics.median(warm_s),warm_mean_s=statistics.mean(warm_s))
    (dest/"verification.json").write_text(json.dumps(result,indent=2)+"\n")
    print(label,"verified",counts,flush=True)


if __name__=="__main__":
    compare(sys.argv[1])
