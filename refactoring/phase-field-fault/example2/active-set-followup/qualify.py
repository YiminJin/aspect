"""Check the long replay, the deliberately wrong hint, and the genuine manager retry."""
import csv
import json
from pathlib import Path
import re
import sys

from run import BASE, CASES, HERE, ROOT
sys.path.insert(0,str(HERE.parent/"active-set-replay"))
import analyze as prior
from attempt_history import attempts, traces
import matplotlib.pyplot as plt
import numpy as np

STOCK = prior.PRODUCTION
PARENT = 2567


def csv_table(name, rows):
    with (HERE/name).open("w") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def validate_controls(dest, last):
    def parameters(folder):
        return dict(prior.parameters(json.loads((folder/"parameters.json").read_text())))
    baseline,current = parameters(STOCK),parameters(dest/"output")
    baseline.pop(("Material model","Phase field fault","Allow filtered prescribed contact closure"))
    baseline[("Termination criteria","End step")] = str(last)
    baseline[("Termination criteria","Termination criteria")] = "end step"
    assert baseline==current
    log = (dest/"solver.log").read_text()
    assert "Number of active cells: 738" in log and "MPI ranks 2" in log


def accepted_frames(dest, history):
    accepted = [r for r in history if r["outcome"]=="accepted"]
    frames = {}
    for r in accepted:
        step = r["step"]
        assert step not in frames
        frames[step] = r
        with (dest/f"output/granite-strips-{step}.csv").open() as f:
            actual = float(next(csv.DictReader(f))["time_s"])
        assert actual==r["endpoint_s"]
    assert sorted(int(p.stem.rsplit("-",1)[1]) for p in (dest/"output").glob("granite-strips-*.csv"))==[PARENT,*frames]
    return frames


def compare(run, reference_name, folder, last):
    rows = prior.check(folder,BASE/run/"output",STOCK,PARENT,last)
    assert all(not r["checks_failed"] for r in rows)
    return [dict(run=run,reference=reference_name,**r) for r in rows]


def inspect_history(run, history, trace):
    previous = None
    rows = []
    exported = {}
    for row in history:
        step,n = key = row["step"],row["attempt"]
        state = trace[key]
        s = state["solves"][0]
        warm = run.startswith("warm") and previous is not None
        assert bool(s["predict"])==warm
        parent_free = trace[previous]["free"] if previous else set()
        expected = parent_free if warm else set()
        if run!="warm-long":
            assert state["attempt_source"]==(previous or (0,0))
            assert state["attempt"]==expected
            extra = {12357} if run=="warm-block" and step==2569 else set()
            assert state["initial"]==expected|extra
            if row["outcome"]=="accepted":
                assert state["commit_source"]==key and state["commit"]==state["free"]
            else:
                assert "commit" not in state and state["reject"]==state["free"]
                assert state["reject_source"]==previous
        changes = {c:[*state["block"][c]] for c in state["solves"]}
        if run!="warm-long":
            for c,ids in changes.items():
                assert ids==[h["row"] for h in sorted(state["hits"],key=lambda h:h["active_pass"]) if h["correction"]==c]
        exported[f"{step}.{n}"] = dict(parent=previous,predicted=sorted(expected),
                                         initial=sorted(state["initial"]) if "initial" in state else None,
                                         final_free=sorted(state["free"]),published=row["outcome"]=="accepted",
                                         releases=state["release"],blocks=changes,hits=state["hits"],
                                         witness=state.get("witness"))
        rows.append(dict(run=run,**row,hint_step=previous[0] if warm else "",hint_attempt=previous[1] if warm else "",
                         predicted=len(expected),final_free=len(state["free"]),passes=s["passes"],calls=s["solves"],
                         iterations=s["iterations"],first_releases=len(state["release"][0]),
                         first_blocks=len(changes[0]),all_blocks=sum(map(len,changes.values())),
                         max_free_relative=max(x["free_relative"] for x in state["solves"].values()),
                         max_true_relative=max(x["max_true_relative"] for x in state["solves"].values()),
                         max_sign=max(x["wrong_sign"] for x in state["solves"].values()),
                         max_bound=max(x["bound_violation"] for x in state["solves"].values())))
        if row["outcome"]=="accepted":
            previous = key
    return rows,exported


def plot(attempt_rows):
    long = [r for r in attempt_rows if r["run"]=="warm-long"]
    steps = [PARENT]+[r["step"] for r in long]
    stamps = np.array([(STOCK/f"granite-strips-{s}.csv").stat().st_mtime_ns for s in steps])
    stock_elapsed = (stamps-stamps[0])/1e9
    warm_elapsed = np.r_[0,np.cumsum([r["whole_step_s"] for r in long])]
    fig,(left,right) = plt.subplots(1,2,figsize=(10.5,4),layout="constrained")
    left.plot(steps,stock_elapsed/60,label="Stock archive¹",color="#826a55")
    left.plot(steps,warm_elapsed/60,label="Warm replay",color="#21608b",marker=".",markersize=4)
    left.set(xlabel="Accepted step",ylabel="Cumulative wall time (min)",xticks=[2567,2571,2575,2579,2583])
    left.ticklabel_format(style="plain",useOffset=False,axis="x")
    left.legend(frameon=False)
    for step,color in ((2569,"#21608b"),(2570,"#b55a28")):
        _,w,_,_ = prior.frame(BASE/"warm-retry/output",step)
        _,c,_,_ = prior.frame(BASE/"cold-control/output",step)
        right.plot(c["xi"],(w["V"]-c["V"])*1e15,label=f"Step {step}",color=color,marker=".",lw=1)
    right.axhline(0,color=".6",lw=.6)
    right.set(xlabel="Strip center (m)",ylabel="Warm − cold midpoint rate (10⁻¹⁵ m/s)")
    right.legend(frameon=False)
    fig.savefig(HERE/"qualification.png",dpi=180)
    plt.close(fig)
    return stock_elapsed[-1]


def main():
    all_rows, checks, traces_by_run, histories, tables = [],[],{},{},{}
    for run,(last,_) in CASES.items():
        dest = BASE/run
        validate_controls(dest,last)
        history = attempts(dest)
        t = traces(dest,history)
        rows,export = inspect_history(run, history, t)
        all_rows.extend(rows)
        histories[run] = accepted_frames(dest,history)
        traces_by_run[run] = t
        tables[run] = export
        assert list(histories[run])==list(range(PARENT+1,last+1))
        checks.extend(compare(run,"archive",STOCK,last if run in ("warm-long","warm-block") else 2568))
    checks.extend(compare("warm-retry","cold-control",BASE/"cold-control/output",2570))
    long,block,retry,cold = (traces_by_run[name] for name in ("warm-long","warm-block","warm-retry","cold-control"))
    natural = []
    for step in range(2569,2584):
        prev = long[step-1,1]["free"]
        state = long[step,1]
        assert prev<=state["free"] and prev.isdisjoint(state["block"][0])
        assert block[step,1]["free"]==state["free"]
        for c,bounds in state["block"].items():
            for index in bounds:
                if index in prev:
                    events = [h for h in block[step,1]["hits"] if h["correction"]==c and h["row"]==index]
                    assert len(events)==1
                    natural.append(dict(step=step,**events[0]))
    assert natural and natural[0]["step"]==2582
    first = natural[0]
    assert first["side"]=="lower"
    # At a lower-bound hit the stage equals its accepted parent coefficient.
    # Identify the unique printed parent coefficient on the owning rank, then
    # check the same cell and basis index independently in three stock frames.
    previous_patch_file = BASE/f"warm-block/output/granite-phase-{first['step']-1}-r{first['rank']}.csv"
    with previous_patch_file.open() as f:
        matches = [(r["x0"],r["y0"],i) for r in csv.DictReader(f) for i in range(9)
                   if float(r[f"c{i}"])==first["bound"]]
    (x0,y0,j), = matches
    coeffs = []
    for step in range(first["step"]-1,first["step"]+2):
        with (STOCK/f"granite-phase-{step}-r{first['rank']}.csv").open() as f:
            (value,) = [float(r[f"c{j}"]) for r in csv.DictReader(f) if (r["x0"],r["y0"])==(x0,y0)]
        coeffs.append(value)
    assert abs(coeffs[0]-first["bound"])<1e-12 and coeffs[0]==coeffs[1]<coeffs[2]
    first.update(x0_m=float(x0),y0_m=float(y0),local_bernstein=j,stock_endpoints=coeffs)
    forced = block[2569,1]
    witness = forced["witness"]
    # The baseline physical tip row supplies an independent geometric identity and bound.
    with (STOCK/"tip-rows-2569-r1.csv").open() as f:
        stock_row = next(r for r in csv.DictReader(f) if r["row"]=="5247")
    assert stock_row["cell"]=="57_2:22" and float(stock_row["parent_b"])==float(stock_row["stage_b"])==0.
    assert float(stock_row["residual_J_m"])>0
    assert witness["row"]==7110+int(stock_row["row"]) and witness["fixed"]==1
    assert witness["lower"]==witness["x"]==witness["final"]<witness["upper"] and witness["multiplier"]>0
    assert witness["row"] not in long[2569,1]["free"] and witness["row"] not in long[2569,1]["release"][0]
    forced_hit, = [h for h in forced["hits"] if h["row"]==witness["row"]]
    assert forced_hit["correction"]==0 and forced_hit["side"]=="lower" and forced_hit["trial"]<witness["lower"]
    assert forced["free"]==long[2569,1]["free"]
    rejections = [r for r in all_rows if r["outcome"]=="rejected"]
    assert [(r["run"],r["step"],r["attempt"]) for r in rejections]==[("warm-retry",2569,1)]
    rejected = retry[2569,1]
    retried = retry[2569,2]
    assert rejected["free"]!=retry[2568,1]["free"]
    assert retried["attempt"]==retry[2568,1]["free"] and retried["attempt"]!=rejected["free"]
    assert retry[2570,1]["attempt"]==retried["free"]
    for step in (2568,2569,2570):
        r = histories["warm-retry"][step]
        ctrl = histories["cold-control"][step]
        assert r["dt_s"]==ctrl["dt_s"] and abs(r["endpoint_s"]-ctrl["endpoint_s"])<=1e-15
        assert retry[step,r["attempt"]]["free"]==cold[step,1]["free"]
    assert histories["warm-retry"][2569]["dt_s"]==.5*rejections[0]["dt_s"]
    csv_table("attempts.csv",all_rows)
    csv_table("fields.csv",checks)
    (HERE/"hints.json").write_text(json.dumps(tables,separators=(",",":"))+"\n")
    elapsed = plot(all_rows)
    long_rows = [r for r in all_rows if r["run"]=="warm-long"]
    summary = dict(whole_s=sum(r["whole_step_s"] for r in long_rows),startup_s=long_rows[0]["whole_step_s"],
                   launch_s=json.loads((BASE/"warm-long/timing.json").read_text())["elapsed_s"],
                   archived_publication_s=elapsed,natural=natural,witness=witness,forced=forced_hit,
                   rejected_extra=sorted(rejected["free"]-retried["attempt"]),
                   rejected_missing=sorted(retried["attempt"]-rejected["free"]))
    (HERE/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
