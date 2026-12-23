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
    if family=="time48" and not trials and not result["closed"]:
        # The uninstrumented fine history stops before recording its failed proposal.
        assert "ArithmeticError: ('Newton'," in (path/"failure.txt").read_text()
        assert result["pairs"]==1+len(attempts)+sum(int(r["probes"]) for r in attempts)
        result["failed_newton"] = 1
        result["failed_factors"] = result["factors"]-int(attempts[-1]["factors"])
        assert result["failed_factors"]>0
    if trials:
        assert len(trials)==result["pairs"]
        assert sum(int(r["factors"]) for r in trials)+result["seed_factors"]==result["factors"]
        assert all(int(r["unchanged"]) for r in trials)
        assert len(scalar)==result["scalar"]
    for k in ("factor","assembly","backsolve","cpu","audit","evaluations","corrections","true_residual",
              "prefix_factors","prefix_pairs","reported_time","reported_steps"):
        result[k] = cost.get(k,"")
    result["audit_in_elapsed"] = int(not native)
    if attempts:
        result["proposals"] = len(attempts)
        result["inserted_probes"] = sum(int(r["probes"]) for r in attempts)
        result["denials"] = sum(not int(r["accepted"]) for r in attempts)
    if native:
        # Each low replaced one discarded proposal. The native call count
        # includes localization and, on the refused block, the excluded tail.
        result["denials"] = len(events)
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


def verify_nested_restart(prefix, resumed):
    """Charge both Newton limits and require a restart on the identical parent and target."""
    with np.load(prefix/"end.npz") as old,np.load(resumed/"start.npz") as new:
        assert set(old.files)==set(new.files)
        for k in old.files:
            assert np.array_equal(old[k],new[k]) and np.array_equal(np.signbit(old[k]),np.signbit(new[k]))
        left = float(old["etime"])
    requested = np.loadtxt(prefix/"targets.txt")
    remaining = np.loadtxt(resumed/"targets.txt")
    assert np.array_equal(requested[requested>left],remaining)
    cold = read(resumed/"trials.csv")[0]
    assert int(cold["limit"]) and cold["stage"]=="e" and cold["unchanged"]=="1"
    assert float(cold["parent"])==left and float(cold["end"])==float(cold["time"])==remaining[0]
    # The first solve did not instrument pivots. Its exception still records
    # the mixed residual and maximum free phase residual at the limit.
    iterations = [r for r in read(resumed/"iterations.csv.gz") if r["pair"]==cold["pair"]]
    failed = iterations[-1]
    message = (prefix/"failure.txt").read_text().splitlines()[-1]
    assert failed["time"]==cold["time"] and failed["stage"]=="e"
    assert failed["mixed"] in message and str(abs(wide(failed["reaction"]))) in message
    accepted = read(prefix/"attempts.csv")[-1]
    cost, = read(prefix/"cost.csv")
    assert float(accepted["end"])==left and int(accepted["accepted"])
    assert int(cost["factors"])-int(accepted["factors"])==int(cold["factors"])
    first = read(resumed/"stages.csv.gz")
    assert float(first[1]["time"])==remaining[0]
    with np.load(prefix/"ledger.npz") as ledger:
        for total,k in zip(ledger["totals"],("wall","friction","radiation"),strict=True):
            for stage in first[:2]:
                increment = stage["external" if k=="wall" else k]
                assert total+wide(increment)==wide(stage[k+"_total"])
    print("Nested restart on the full pair",left,"repeated limit at",remaining[0],cold["factors"],"factors")


def audited_intervals(entries, checks):
    """Count repeat physical checks made on disk, separately from the live solver."""
    for record in entries:
        if record["group"]=="native" or not record["steps"]:
            continue
        path = checks/record["path"]
        if not (path/"physical.csv.gz").exists():
            yield dict(path=record["path"],stages=0,missing=2*record["steps"])
            continue
        rows = read(path/"physical.csv.gz")
        events = optional(path,"events.csv")
        assert len(rows)==2*record["steps"] and len(events)==6*record["formations"]
        assert all(int(r["stage"])==j%2 and int(r["step"])==1+j//2 for j,r in enumerate(rows))
        assert sum(wide(r["power"])!=0 for r in rows)==0
        result = dict(path=record["path"],stages=len(rows),missing=0,witness_stages=len(events),
                      grants=record["formations"],held_opposed=sum(int(r["held_opposed"]) for r in rows),
                      tie_mismatch=sum(int(r["tie_mismatch"])!=0 for r in rows),
                      witness_tie_mismatch=sum(r["rows"]!=r["independently_tied"] for r in events),
                      min_virgin=min(min(wide(r["virgin"]),wide(r["rebuilt"])) for r in rows))
        for k in ("momentum","balance","kkt","solved_kkt","age","inventory","law","identity"):
            result[k] = max(abs(wide(r[k])) for r in rows)
        assert result["min_virgin"]>=0 and result["kkt"]==record["ratio"]
        assert result["solved_kkt"]==record["raw_ratio"] and result["identity"]==record["identity"]
        yield result


def summarize(location, folders, output, checks=None):
    entries = [one(location,path.parent) for family in folders
               for path in sorted((location/family).glob("*/cost.csv"))]
    assert entries
    if (location/"time48/32b/complete").exists():
        verify_nested_restart(location/"time48/32",location/"time48/32b")
    # Never count the four trailing refused pairs as accepted. Charge their
    # effort to the prefix, and count the separate failed cold replay once.
    for path in sorted((location/"native").glob("*/failed_cost.csv")):
        count, = read(path)
        assert (path.parent/"failure.txt").exists() and not (path.parent/"complete").exists()
        if count["run"]=="coarse18":
            prefix, = [r for r in entries if r["path"]=="native/prefix18"]
            assert all(float(prefix[k])==float(count[k]) for k in ("elapsed","pairs","factors"))
            assert int(prefix["reported_steps"])==int(count["steps"])==prefix["steps"]+4
            prefix["unverified_pairs"] = 4
            continue
        assert count["run"]=="refused15" and int(count["steps"])==1
        entry = dict(group="native",path="native/refused15",steps=0,closed=0,unverified_pairs=1,
                     elapsed=count["elapsed"],KiB=int(count["KiB"]),pairs=int(count["pairs"]),
                     factors=int(count["factors"]),corrections=count["corrections"],cpu=count["cpu"],
                     true_residual=count["true_residual"],reported_time=count["time"],reported_steps=1)
        entries.append(entry)
    groups = defaultdict(list)
    for r in entries:
        groups[r["group"]].append(r)
    totals = []
    for family,rows in groups.items():
        row = dict(group=family,blocks=len(rows),
                   failures=sum(not r["closed"] or "unverified_pairs" in r for r in rows),
                   unverified_pairs=sum(r.get("unverified_pairs",0) for r in rows))
        for k in ("steps","pairs","factors","failed_newton","formations","seeds","scalar",
                  "seed_factors","search_probes","descent","discarded"):
            row[k] = sum(int(r.get(k,0)) for r in rows)
        for k in ("elapsed","audit","assembly","factor","backsolve","evaluations"):
            row[k] = sum(float(r[k]) for r in rows if r.get(k,"")!="")
        row["peak_KiB"] = max(r["KiB"] for r in rows)
        row["denials"] = sum(r.get("denials",0) for r in rows)
        assert row["denials"]==row["formations"]
        if family!="native":
            row["inserted_probes"] = sum(r.get("inserted_probes",0) for r in rows)
            counted = row["steps"]+row["failed_newton"]+row["discarded"]+row["inserted_probes"]
            assert row["pairs"]==counted,(family,counted,row)
        for name,op in (("min_dt",min),("max_dt",max),("virgin",min),("minimum",min),("min_C",min)):
            row[name] = op((r[name] for r in rows if name in r),default="")
        for k in ("ratio","raw_ratio","law","momentum","age","equation","identity","raw"):
            row[k] = max([r[k] for r in rows if k in r],default="")
        totals.append(row)
    output.mkdir(parents=True,exist_ok=True)
    if checks:
        audits = list(audited_intervals(entries,checks))
        write(output/"reassembly.csv",audits)
        print("Independent FE reassembly",sum(r["stages"] for r in audits),"accepted stages,",
              sum(r["missing"] for r in audits),"not repeated,",sum(r.get("witness_stages",0)
              for r in audits),"witness stages")
    write(output/"costs.csv",entries)
    write(output/"cost_groups.csv",totals)
    print(len(entries),"intervals",sum(r["steps"] for r in totals),"accepted steps",
          sum(r["factors"] for r in totals),"factorizations",max(r["peak_KiB"] for r in totals),"KiB",
          round(sum(r["elapsed"] for r in totals),1),"solve seconds")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,default=root)
    parser.add_argument("--output",type=Path,default=root/"summary")
    parser.add_argument("--checks",type=Path,help="Tables from recheck.py for the repeated disk audit")
    args = parser.parse_args()
    groups = ("origin","pilot","guard","guarded","retry","incoming","opposite","unpivoted","other","cold","veto","repeat",
              "suffix","mesh48","time48","native")
    summarize(args.data,groups,args.output,args.checks)
