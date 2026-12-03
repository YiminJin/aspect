"""Join the simulator's attempt lifecycle with owner-local coefficient traces."""
from collections import Counter
import csv
import json
import re


def attempts(dest):
    assert json.loads((dest/"timing.json").read_text())["exit_code"] == 0
    log = (dest/"solver.log").read_text()
    parts = re.split(r"(?=^\*\*\* Timestep \d+:)", log, flags=re.M)[1:]
    with (dest/"events.csv").open() as stream:
        events = [(float(e["wall_s"]),e["event"]) for e in csv.DictReader(stream)]
    starts = [(t,int(re.match(r"\*\*\* Timestep (\d+):",e)[1])) for t,e in events if e.startswith("*** Timestep")]
    assert len(parts) == len(starts) and events[-1][1]=="process exit"
    visits = Counter()
    rows = []
    for i,((start,step),chunk) in enumerate(zip(starts,parts)):
        assert chunk.startswith(f"*** Timestep {step}:")
        visits[step] += 1
        accept = chunk.count("Granite history accepted strip rates")
        reject = chunk.count("Repeating the current time step")
        assert accept+reject==1
        physical = [float(v) for v in re.findall(r"^Replay physical \d+ (\S+)",chunk,re.M)]
        continuity = [float(v) for v in re.findall(r"^Replay continuity (\S+)",chunk,re.M)]
        assert len(continuity)==1 and physical and "Replay cold fallback" not in chunk
        ledger = re.findall(r"Midpoint iteration \d+, mechanics ([^,]+), projected phase (\S+)",chunk)
        mech,kkt = map(float,ledger[-1])
        m = re.search(r"^Fault timestep at (\S+) s: dt=(\S+) .*?slip_fraction=(\S+) abs_log_age=(\S+)",chunk,re.M)
        endpoint,dt,slip,age = map(float,m.groups())
        stop = starts[i+1][0] if i+1<len(starts) else events[-1][0]
        rows.append(dict(step=step,attempt=visits[step],outcome="accepted" if accept else "rejected",
                         endpoint_s=endpoint,dt_s=dt,whole_step_s=stop-start,continuity_s=continuity[0],
                         first_physical_s=physical[0],later_physical_s=sum(physical[1:]),
                         physical_corrections=len(physical),returned_mechanics=mech,projected_phase=kkt,
                         slip_fraction=slip,abs_log_age=age))
    return rows


def traces(dest, history):
    visits = Counter(r["step"] for r in history)
    result = {(r["step"],r["attempt"]):dict(free=set(),solves={},release={},block={},hits=[])
              for r in history}
    fields = "predict passes solves iterations setup_s working_set_s krylov_s metric_ilu_s bound_violation wrong_sign free_relative max_true_relative".split()
    for rank in range(2):
        current = None
        for line in (dest/f"active-set-{rank}.txt").read_text().splitlines():
            kind,step,*v = line.split()
            step = int(step)
            if kind=="attempt":
                current = step,int(v[0])
            if current is None:
                assert visits[step]==1, "Repeated step requires an attempt boundary in each rank trace"
            key = current or (step,1)
            assert key[0]==step
            r = result[key]
            if kind in ("attempt","commit","initial","reject"):
                attempt,src_step,src_attempt = map(int,v[:3])
                assert attempt==key[1]
                source = src_step,src_attempt
                assert r.setdefault(kind+"_source",source)==source
                prior = r.setdefault(kind,set())
                ids = set(map(int,v[3:]))
                assert prior.isdisjoint(ids)
                prior.update(ids)
            elif kind=="free":
                ids = set(map(int,v))
                assert r["free"].isdisjoint(ids)
                r["free"].update(ids)
            elif kind=="witness":
                attempt,row = map(int,v[:2])
                assert attempt==key[1] and "witness" not in r
                x,lo,hi,final,fixed,mult = map(float,v[2:])
                r["witness"] = dict(row=row,rank=rank,x=x,lower=lo,upper=hi,final=final,fixed=int(fixed),multiplier=mult)
            elif kind=="hit":
                attempt,correction,n,row = map(int,v[:4])
                assert attempt==key[1]
                trial,bound,alpha = map(float,v[5:])
                r["hits"].append(dict(correction=correction,active_pass=n,row=row,side=v[4],trial=trial,bound=bound,alpha=alpha,rank=rank))
            elif kind=="solve":
                corr = int(v[0])
                assert rank==0 and corr not in r["solves"] and len(v)==1+len(fields)
                r["solves"][corr] = {c:(int(z) if i<4 else float(z)) for i,(c,z) in enumerate(zip(fields,v[1:]))}
            elif kind in ("block","release"):
                assert rank==0
                r[kind][int(v[0])] = list(map(int,v[1:]))
            else:
                raise ValueError(f"Unknown trace record {kind}")
    for row in history:
        r = result[row["step"],row["attempt"]]
        assert sorted(r["solves"])==list(range(row["physical_corrections"]))
        for c,s in r["solves"].items():
            assert s["passes"]==1+len(r["block"][c])+len(r["release"][c])
            assert s["bound_violation"]<=128*2.220446049250313e-16 and s["wrong_sign"]<=1e-12
            assert max(s["max_true_relative"],s["free_relative"])<=8e-13
        if row["outcome"]=="accepted":
            assert row["returned_mechanics"]<=1e-12 and row["projected_phase"]<=1e-7
            assert row["slip_fraction"]<=.2 and row["abs_log_age"]<=.1
    return result
