"""Compact review tables. Retain full binary64 clocks for native replays."""
from collections import defaultdict
import csv
from hashlib import sha256
from pathlib import Path
import sys

from resolve import Continuation, Dc, G, Snapshot, branches, incoming
from measure import fastest, force
from verify import frames
from damage_reference import write

cases = [(n,law) for n in (8,16) for law in ("weak","strength")]


def read(file,headers=None):
    with file.open() as stream:
        return list(csv.DictReader(stream,fieldnames=headers.split() if headers else None))


def select(row,names):
    return {key:row[key] for key in names.split()}


def high(rows,key):
    return max(abs(float(row[key])) for row in rows if row[key]!="")


def extrema(rows,names):
    return {k:high(rows,k) for k in names.split()}


def archive(folder,tables):
    folder.mkdir(exist_ok=True,parents=True)
    clocks = "q q1 q2 lo hi left right accepted end elapsed_s travel_lo travel_hi".split()
    for name,rows in tables.items():
        def rounded(key,x):
            try:
                if key in clocks or x=="":
                    return x
                return format(float(x),".11g")
            except ValueError:
                return x
        write(folder/(name+".csv"),[{k:rounded(k,v) for k,v in r.items()} for r in rows])


def si_checks(job,case,tables):
    steps = read(job/"steps.csv")
    stages = read(job/"rows.csv")
    repeated = len(stages)==2*len(steps)
    if not repeated:
        assert job.name=="16-strength" or case["refine"]>1
        assert len(stages)>=24
    for mode in sorted(set(row["mode"] for row in stages)):
        rows = [row for row in stages if row["mode"]==mode]
        intervals = [r for r in steps if r["mode"]==mode]
        if mode!="frozen":
            assert high(rows,"direct")<1.e-10/(3*case["n"])
        tables["equilibrium"].append(dict(**case,mode=mode,stages=2*len(intervals),reaudited=len(rows),
              min_free=min(int(r["free"]) for r in rows),min_lower=min(float(r["min_lower"]) for r in rows),
              min_intact=min(float(r["min_intact"]) for r in rows),
              **extrema(rows,"momentum continuity compatibility free virgin max_phase projection raw direct cancellation"),
              **extrema(intervals,"mid_Dc end_Dc identity defect max_z bound")))
    counters = [steps]
    if "parts" in case:
        # Each hold branch has its own factor cache and counters.
        counters = [[r for r in steps if r["mode"]==mode] for mode in ("coupled","frozen")]
    tables["cost"].append(dict(**case,method="SI",stages=2*len(steps),
          solves=sum(high(c,"solves") for c in counters),factors=sum(high(c,"factors") for c in counters),
          seconds=high(steps,"seconds")))


def native_checks(root,n,law,group,tables):
    case = dict(n=n,law=law,group=group)
    job = root/group/f"{n}-{law}"
    stats = read(job/"iterations.csv","name corrections solves balance inequality projected compat guard seconds")
    time,rss = (job/"cost").read_text().split()
    solves = sum(int(r["solves"]) for r in stats)
    tables["native_cost"].append(dict(**case,stages=len(stats),seconds=time,KiB=rss,solves=solves,
               corrections=sum(int(r["corrections"]) for r in stats),rejected=int(group.startswith("restart")),
               max_corrections=high(stats,"corrections"),**extrema(stats,"balance inequality projected compat guard")))
    if group.startswith("restart"):
        assert (job/"rejected").exists()
        if group=="restart-ramp":
            for file,fields in [("derivatives","name field epsilon mechanical phase station"),
                                ("subtraction","name epsilon raw compensated")]:
                for row in read(job/(file+".csv"),fields):
                    tables[file].append(dict(**case,**row))
        return

    physical,offsets,sources,work = [read(job/(key+".csv")) for key in ("physical","offsets","sources","work")]
    assert len(physical)==len(offsets)==len(stats)==2*len(work)
    for mode in sorted(set(r["mode"] for r in physical)):
        rows = [r for r in physical if r["mode"]==mode]
        intervals = [r for r in work if r["mode"]==mode]
        tables["native"].append(dict(**case,mode=mode,stages=len(rows),min_lower=min(float(r["min_lower"]) for r in rows),
             **extrema(rows,"beta_error momentum continuity compatibility free_error projection virgin variation cancellation"),
             **extrema(intervals,"identity defect mid_limit end_limit")))
    tables["offsets"].append(dict(**case,**extrema(offsets,"u_m p_Pa f_Pa b row_J_m t_Pa A age_s variation "
                   "rate_m_s slip_m travel_m rate_relative slip_relative travel_relative gap_Pa reaction_remainder "
                   "p_relative max_p_shear row_from_stress storage energy_diff age_remainder")))
    comparisons = dict(row_J_m=1.e-10/(3*n),p_Pa=1.e-4,f_Pa=1.e-4,age_s=1.e-14,energy_diff=1.e-9)
    for key,limit in comparisons.items():
        ix = max(range(len(offsets)),key=lambda i:float(offsets[i][key]))
        count = sum(abs(float(row[key]))>limit for row in offsets)
        tables["sources"].append(dict(**case,largest=key,level=limit,exceeded=count,**sources[ix]))
    if group=="ramp":
        for row in read(job/"bracket.csv"):
            tables["native_bracket"].append(dict(**case,**row))


def event_cuts(root,s,job,case,tag,tables):
    """Observe every branch at the coupled travel maximum, including its mirror."""
    def point(mode):
        if tag=="start":
            return incoming(root,case["n"],case["law"],case["refine"],mode)
        return Snapshot.read(job/f"{tag}-{mode}-e.npz")
    paths = {mode:point(mode) for mode in branches}
    p = paths["coupled"]
    k = fastest(p.state.travel)
    for mode,q in paths.items():
        assert q.q==p.q and q.state.load==p.state.load
        y = q.state
        tables["event_cuts"].append(dict(**case,tag=tag,q=q.q,mode=mode,k=k,x=s.op.x.x[k],
            U=y.travel[k],mirror=y.travel[s.ns-1-k],Upeak=max(y.travel),slip=y.slip[k],
            V=q.rate[k],theta=y.age[k],f=force(s,q)[k]))


def native_endpoint(root,s,n,law,tables):
    folder = root/"ramp"/f"{n}-{law}"
    name = "event4-coupled"
    checkpoint = (folder/(name+".state")).read_bytes()
    assert checkpoint==(root/"restart-ramp"/folder.name/(name+".state")).read_bytes()
    q = float(checkpoint.split(b"\n",1)[0].split()[2])
    _,end = frames(s,folder/(name+".bin"))
    y,_,v,_,_ = end
    k = fastest(y.travel)
    assert abs(max(y.travel)/Dc-1)<5.e-6 and k==fastest(abs(v))
    tables["endpoints"].append(dict(n=n,law=law,q=q,k=k,x=s.op.x.x[k],U_Dc=y.travel[k]/Dc,
            V=v[k],theta=y.age[k],f=G*y.x[-s.ns:][k],
            sha256=sha256(checkpoint).hexdigest()))


def ramp(root,s,n,law,refine,tables):
    case = dict(n=n,law=law,refine=refine)
    job = root/f"r{refine}"/f"{n}-{law}"
    events = read(job/"events.csv")
    si_checks(job,case,tables)
    curve = read(job/"stations.csv")
    comparison = read(job/"mechanism.csv")
    logs = read(job/"log.csv")
    event_cuts(root,s,job,case,"start",tables)
    for j,e in enumerate(events,1):
        tag = f"event{j}"
        assert float(e["travel_lo"])<float(e["target"])<=float(e["travel_hi"])
        event_cuts(root,s,job,case,tag,tables)
        c = next(row for row in curve if row["mode"]=="coupled" and row["tag"]==tag)
        assert abs(float(c["q"])-float(e["accepted"]))<1.e-14
        tables["events"].append(dict(**case,**e,**select(c,"beta first_k Upeak peak_k peak_x Vpeak k U V theta")))
    for row in curve:
        if row["tag"]!="ramp":
            tables["stations"].append(dict(**case,**row))
        if row["tag"].startswith("event") and row["tag"]!="event4":
            continue
        if row["mode"]=="coupled" and (refine==4 or float(row["q"]) in (3.75,3.84375,3.875,3.90625,3.9375,4.,4.125,4.25,4.328125)):
            tables["trajectory"].append(dict(**case,**select(row,"q V Vpeak k peak_k U Upeak theta f d fixed_V linear_V fixed_U fixed_d fixed_f fixed_theta")))
    # Reconstruct the accepted clock from the step ledger. Exclude the
    # full trial past one distance and all private probes.
    for step in read(job/"steps.csv"):
        if (step["name"].startswith("coupled") and float(step["U_Dc"])<1) or step["name"]=="event4-coupled":
            tables["schedule"].append(dict(**case,q=step["q"]))
    for row in logs:
        if row["tag"].startswith("event"):
            tables["log"].append(dict(**case,**row))
    for row in comparison:
        if row["tag"]!="ramp":
            tables["mechanism"].append(dict(**case,**row))
    if refine==1 and (job/"local.csv").exists():
        for row in read(job/"local.csv"):
            tables["local"].append(dict(**case,**row))


def collect(root,folder):
    tables = defaultdict(list)
    for n,law in cases:
        s = Continuation(root/"input",n,law)
        native_endpoint(root,s,n,law,tables)
        for refine in (1,2,4):
            ramp(root,s,n,law,refine,tables)
        for group in ("ramp","restart-ramp","controls-ramp") if n==8 else ("ramp","restart-ramp"):
            native_checks(root,n,law,group,tables)
    for key in ("parents","roundoff","coarse-roundoff","failure"):
        tables[key] = read(root/(key+".csv"))
    for key in ("force","inverse","aged","aged_trial"):
        tables[key] = read(root/"data"/(key+".csv"))
    archive(folder,tables)


if __name__=="__main__":
    collect(Path(sys.argv[1]),Path(sys.argv[2]))
