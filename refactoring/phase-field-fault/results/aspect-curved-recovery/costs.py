"""Separate solve costs from verification, including failed attempts and localization work."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from hold_fe import root, read, write, wide


def optional(path,filename):
    return read(path/filename) if (path/filename).is_file() else []


def one(location,path):
    family = path.relative_to(location).parts[0]
    native = family=="native"
    cost, = read(path/"cost.csv")
    rows = optional(path,"stages.csv.gz")
    attempts = optional(path,"attempts.csv")
    events = optional(path,"events.csv")
    seeds = optional(path,"seeds.csv")
    scalar = optional(path,"scalar.csv.gz")
    trials = optional(path,"trials.csv")
    searches = optional(path,"backtrack.csv.gz")
    with np.load(path/"start.npz") as start,np.load(path/"end.npz") as end:
        left,right = float(start["etime"]),float(end["etime"])
    assert (path/"complete").is_file() != (path/"failure.txt").is_file()
    assert right==float(cost["time"]) and len(rows)==2*int(cost["steps"])
    result = dict(group=family,path=str(path.relative_to(location)),closed=int((path/"complete").is_file()),
                  parent=left,endpoint=right,duration=right-left,elapsed=cost["elapsed"],
                  KiB=int(cost["KiB"]),steps=int(cost["steps"]),pairs=int(cost["pairs"]),
                  factors=int(cost["factors"]),formations=len(events),seeds=len(seeds),
                  discarded=int((path/"discard.csv").exists()),
                  failed_newton=sum(int(r["limit"]) for r in trials),
                  seed_factors=sum(int(r.get("factors",0)) for r in seeds),
                  scalar=sum(int(r["probes"]) for r in seeds),
                  search_probes=len(searches),descent=sum(int(r["accepted"]) for r in searches))
    if family=="pilot":
        # Pilot is the uninstrumented 20C.10 diagnostic. Each seed implies a limit.
        result["failed_newton"] = len(seeds)+int((path/"failure.txt").is_file())
    if trials:
        assert len(trials)==result["pairs"]
        assert sum(int(r["factors"]) for r in trials)+result["seed_factors"]==result["factors"]
        assert all(int(r["unchanged"]) for r in trials)
        assert len(scalar)==result["scalar"]
    for k in ("factor","assembly","backsolve","cpu","audit","evaluations","corrections","true_residual"):
        result[k] = cost.get(k,"")
    result["audit_in_elapsed"] = int(not native)
    if attempts:
        result["proposals"] = len(attempts)
        result["inserted_probes"] = sum(int(r["probes"]) for r in attempts)
        result["denials"] = sum(not int(r["accepted"]) for r in attempts)
    if rows:
        dt = [wide(r["dt"]) for r in rows[1::2]]
        assert abs(sum(dt)-(right-left))<1.e-17
        result.update(min_dt=min(dt),max_dt=max(dt))
        for k in ("momentum","divergence","gauge","ratio","raw_ratio","law","slip","travel",
                  "age","equation","variation","inventory","external","identity","wall_rule","raw"):
            result[k] = max(abs(wide(r[k])) for r in rows)
        for k in ("virgin","minimum","min_C","min_held","min_rebuilt"):
            result[k] = min(wide(r[k]) for r in rows)
        result["opposed"] = sum(int(r["opposed"]) for r in rows)
        assert result["external"]==result["wall_rule"]==0
        assert max(result["raw_ratio"],result["ratio"])<1
        assert min(result["virgin"],result["minimum"])>=0
        assert result["min_C"]>0
    return result


def summarize(location, folders, output):
    entries = [one(location,path.parent) for family in folders
               for path in sorted((location/family).glob("*/cost.csv"))]
    assert entries
    groups = defaultdict(list)
    for r in entries:
        groups[r["group"]].append(r)
    totals = []
    for family,rows in groups.items():
        row = dict(group=family,blocks=len(rows),failures=sum(not r["closed"] for r in rows))
        for k in ("steps","pairs","factors","failed_newton","formations","seeds","scalar",
                  "seed_factors","search_probes","descent","discarded"):
            row[k] = sum(int(r[k]) for r in rows)
        for k in ("elapsed","audit","assembly","factor","backsolve","evaluations"):
            row[k] = sum(float(r[k]) for r in rows if r[k]!="")
        row["peak_KiB"] = max(r["KiB"] for r in rows)
        for k in ("ratio","raw_ratio","law","momentum","age","equation","identity","raw"):
            row[k] = max([r[k] for r in rows if k in r],default="")
        totals.append(row)
    output.mkdir(parents=True,exist_ok=True)
    write(output/"costs.csv",entries)
    write(output/"cost_groups.csv",totals)
    print(len(entries),"intervals",sum(r["steps"] for r in totals),"accepted steps",
          sum(r["factors"] for r in totals),"factorizations",max(r["peak_KiB"] for r in totals),"KiB",
          round(sum(r["elapsed"] for r in totals),1),"solve seconds")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,default=root)
    parser.add_argument("--output",type=Path,default=root/"summary")
    args = parser.parse_args()
    groups = ("origin","pilot","guard","guarded","retry","incoming","opposite","other","cold","veto","repeat",
              "suffix","mesh48","time48","native")
    summarize(args.data,groups,args.output)
