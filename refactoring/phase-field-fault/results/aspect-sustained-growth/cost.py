"""Account for the solves of every logged attempt, including failed coordinates."""
from pathlib import Path
from collections import Counter, defaultdict
import re
import sys
import numpy as np
from check20b import save, T

pattern = re.compile(r"Stationary attempt (\d+) pairs (\d+) corrections (\d+) solves (\d+) "
                     r"stations (\d+) grants (\d+) retry (\S+) phase ratio (\S+)")
solver = re.compile(r"Growing (UMFPACK factorizations|FGMRES iterations) (\d+), prescribed solves (\d+), "
                    r"maximum true relative residual (\S+) .*?residual polishes (\d+), setup (\S+) s, solve (\S+) s")
limit = 8.e-13


def readlog(folder,name):
    return (folder/"logs"/name).read_text(errors="replace")


def discarded(raw,name,parent):
    """Work beyond a retained prefix, including incomplete pilot attempts."""
    folder = raw/name
    log = (folder/"log.txt").read_text(errors="replace")
    blocks = re.split(r"^\*\*\* Timestep (?=[1-9])",log,flags=re.MULTILINE)[1:]
    clocks = np.loadtxt(folder/"attempts.txt",ndmin=2)
    clocks = clocks[clocks[:,0]>0]
    for i,block in enumerate(blocks):
        j = int(block.split(":",1)[0])
        if j<=parent:
            continue
        status = pattern.search(block)
        recorded = i<len(clocks)
        entries = solver.findall(block)
        failed = re.search(r"Failed stationary equilibrium at (\S+) s, free phase row (\d+), absolute reaction (\S+) J/m",block)
        times = clocks[i,3:]-(clocks[i-1,3:] if i else 0) if recorded else ("","")
        assert not recorded or j==clocks[i,0]
        yield dict(segment=name,step=j,end=clocks[i,1] if recorded else "",
                   dt=clocks[i,2] if recorded else "",wall=times[0],cpu=times[1],
                   pairs=block.count("Stationary pair "),solves=sum(int(q[2]) for q in entries),
                   corrections=int(status[3]) if status else "",
                   polishes=sum(int(q[4]) for q in entries),
                   worst=max(map(float,re.findall(r"final condensed free residual (\S+),",block)),default=0),
                   failed_time=failed[1] if failed else "",row=failed[2] if failed else "",
                   reaction=failed[3] if failed else "",
                   result="failed" if failed else "interrupted" if not status else
                          "localized" if float(status[7]) else "solved")


def attempts(root,raw,name,last=None):
    # The launcher output stops before the last checkpoint in interrupted
    # segments. ASPECT's own log retains the complete physical attempt.
    log = (raw/name/"log.txt").read_text() if name.endswith("-sleep") or name=="C2" else readlog(root,name)
    clocks = np.loadtxt(raw/name/"attempts.txt",ndmin=2)
    clocks = clocks[clocks[:,0]>0]
    history = re.split(r"^\*\*\* Timestep [1-9]\d*:",log,flags=re.MULTILINE)[1:]
    assert len(history)>=len(clocks),(name,len(history),len(clocks))
    previous = np.zeros(2)
    for block,(step,end,dt,wall,cpu) in zip(history,clocks):
        if last and step>last:
            break
        elapsed = np.array([wall,cpu])-previous
        previous = np.array([wall,cpu])
        summary = pattern.search(block)
        assert summary,(name,step,block[-350:])
        j,pairs,corrections,solves,stations,grants = map(int,summary.groups()[:6])
        retry,phase = map(float,summary.groups()[6:])
        entries = solver.findall(block)
        assert j==step and pairs==block.count("Stationary pair ")
        assert solves==sum(int(q[2]) for q in entries),(j,solves,len(entries))
        # Unlike the bordered residual, the condensed free residual decides
        # direct acceptance. Each failed direction needs a fresh, passing solve.
        residuals = list(map(float,re.findall(r"final condensed free residual (\S+),",block)))
        if not residuals:
            residuals = [float(q[3]) for q in entries]
        assert len(residuals)==len(entries)
        failed = [i for i,r in enumerate(residuals) if r>limit]
        assert len(failed)==block.count("Retrying stationary correction"),(name,j,failed)
        # Column differencing may still need high-precision accumulation.
        # Both retries are bounded. No failed direction can exit the chain.
        assert all(any(r<=limit for r in residuals[i+1:i+3]) for i in failed)
        assert not residuals or residuals[-1]<=limit
        assert phase<1
        passed = [q for q in residuals if q<=limit]
        yield dict(segment=name,step=j,end=end,dt=dt,stations=stations,grants=grants,retry=retry,
                   pairs=pairs,probes=pairs-1,corrections=corrections,solves=solves,
                   iterations=sum(int(q[1]) for q in entries if q[0].startswith("FGMRES")),
                   polishes=sum(int(q[4]) for q in entries),failed_directions=len(failed),
                   largest_failed=max([residuals[i] for i in failed],default=0),
                   residual=max(passed,default=0),bordered=max((float(q[3]) for q in entries),default=0),
                   phase_ratio=phase,setup=sum(float(q[5]) for q in entries),
                   solve=sum(float(q[6]) for q in entries),wall=elapsed[0],cpu=elapsed[1])


def collect(root,raw,name,segments,ranks,from_step=0):
    records = []
    for segment,last in segments:
        records.extend(attempts(root,raw,segment,last))
    log = readlog(root,segments[-1][0])
    assert "Termination requested by criterion: end time" in log
    wall,cpu,rss = re.findall(r"Process 0 seconds (.*) cpu (.*) KiB (\d+)",log)[0]
    counts = Counter(row["step"] for row in records)
    assert set(counts)==set(range(from_step+1,records[-1]["step"]+1))
    grants = {r["step"] for r in records if r["grants"]}
    for r in records:
        j = r["step"]
        r["run"] = name
        counts[j] -= 1
        r["accepted"] = int(counts[j]==0)
        r["stage"] = "ramp" if r["end"]<=T else "hold"
        r["type"] = "grant" if j in grants else "outgoing" if j-1 in grants else "ordinary"
        assert not r["accepted"] or not r["retry"]
    groups = defaultdict(list)
    for row in records:
        for key in ("all",row["stage"],row["stage"]+"-"+row["type"]):
            groups[key].append(row)
    costs = []
    for label,rows in groups.items():
        accepted = [r for r in rows if r["accepted"]]
        duration = sum(r["dt"] for r in accepted)*1.e6
        totals = {key:sum(r[key] for r in rows) for key in
                  ("pairs","probes","corrections","solves","iterations","polishes","failed_directions",
                   "setup","solve","wall","cpu")}
        costs.append(dict(run=name,category=label,ranks=ranks,us=duration,accepted=len(accepted),
                          attempts=len(rows),rejected=len(rows)-len(accepted),**totals,
                          worst=max(r["residual"] for r in rows),phase=max(r["phase_ratio"] for r in rows),
                          wall_per_us=totals["wall"]/duration,cpu_per_us=totals["cpu"]/duration,
                          rejected_s=sum(r["wall"] for r in rows if not r["accepted"]),
                          final_process_s=wall,final_cpu_s=cpu,peak_KiB=rss,
                          bytes=sum(f.stat().st_size for f in (raw/name).rglob("*") if f.is_file())))
    return records,costs


if __name__=="__main__":
    root,raw,out = map(Path,sys.argv[1:4])
    out.mkdir(exist_ok=True,parents=True)
    details,totals = [],[]
    for name in sys.argv[4:]:
        prefix = []
        if (raw/(name+"0")).is_dir():
            prefix = [(name+"0",{"A":134,"C":58}[name])]
        if (raw/(name+"1")).is_dir():
            prefix.append((name+"1",398))
        if (raw/(name+"-sleep")).is_dir() and name in ("B","C"):
            prefix.append((name+"-sleep",{"B":516,"C":224}[name]))
        if (raw/(name+"2")).is_dir():
            prefix.append((name+"2",{"A":399,"B":784,"C":364}[name]))
        if name=="C" and (raw/"C3").is_dir():
            prefix.append(("C3",389))
        ranks = 2 if name in ("corner","pending","krylov","tail") else 1
        parent = {"corner":108,"pending":128,"krylov":206,"veto":127,"bridge":203,"tail":399}.get(name,0)
        records,costs = collect(root,raw,name,prefix+[(name,None)],ranks,parent)
        print(costs[0])
        details.extend(records)
        totals.extend(costs)
    save(out/"attempts.csv",details)
    save(out/"cost.csv",totals)
    extra = []
    for folder,parent in (("A0",134),("A1",398),("A2",399),("B2",784),("C0",58),("C2",364),("C3",389),("A-sleep",398),
                          ("B-sleep",516),("C-sleep",224),("cut",108)):
        if (raw/folder).is_dir():
            extra.extend(discarded(raw,folder,parent))
    if extra:
        save(out/"other-attempts.csv",extra)
