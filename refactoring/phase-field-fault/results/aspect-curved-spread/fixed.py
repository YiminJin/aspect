"""Prescribed pre-extension replay. A clock is never a birth permission."""
from time import perf_counter
import sys
import resource

import numpy as np

from common import (ActivationPlane, Coupled, root, start, prior, loading, wide, empty, same,
                    read, write, validate, permissions, recover, gate, save, restore,
                    first_time, append_work, peak)
from timing_audit import Observer
from states import block
from reduce import signals


def control_rows(label):
    name = f"i{'Shift' if label=='history64' else 'All'}_{label[-2:]}a_c4"
    return [r for r in read(loading/"data/stage.csv.gz") if r["run"]==name]


def clock_report(label, reference):
    path = root/("regen"+label[-2:])/"fe"/("active"+label[-2:])
    rows = [r for file in sorted(path.glob("rows*.csv.gz")) for r in read(file)]
    assert len(rows)==len(reference)
    report = [dict(index=i,stage=r["stage"],recorded=float(r["time"]),
                   proposal=float(p["time"]),delta=float(p["time"])-float(r["time"]))
              for i,(r,p) in enumerate(zip(reference,rows))]
    write(root/(label+"_proposals.csv"), report)
    return sum(r["delta"]!=0 for r in report)


def archived_states(o,label):
    """Recover every paired field using only the archive, independently of scratch."""
    source = "active"+label[-2:]
    history = signals(prior/"data",source)
    for file in sorted((prior/"data/fields").glob(source+"_*.npz")):
        part = block(file)
        for i,(step,stage,valid) in enumerate(part["frames"]):
            if step:
                assert valid
                j = 2*step+stage
                yield history, j, part, i


def compare_fields(o, s, rows, record, side, local_A=None):
    history,j,part,i = record
    assert history["time"][j,side]==s.time
    assert np.array_equal(s.u,part["mixed"][i,side])
    assert np.array_equal(rows,part["reaction"][i,side])
    for name,field in (("phase",s.d),("variation",s.local),("local_A",local_A)):
        if field is not None:
            expected = np.zeros_like(field)
            expected[part[name+"_ids"]] = part[name][i,side]
            assert np.array_equal(field,expected),name
    assert np.array_equal(np.flatnonzero(s.theta), history["keys"][history["theta"][j,side]>0])
    for name in ("birth","theta","V","f","travel","slip"):
        assert np.array_equal(getattr(s,name)[history["keys"]],history[name][j,side]),name


def run(label, cross=False):
    start_cost = perf_counter()
    reference = control_rows(label)
    shifted = label=="history64"
    folder = root/(label+("_cross" if cross else ""))
    folder.mkdir()
    o = ActivationPlane()
    solver = Coupled(o)
    observer = Observer(o)  # Only inside its verified, single-formation interval.
    frames = None if shifted else archived_states(o,label)
    initial = start/"shifted.npz" if shifted else prior/"data/inputs/handoff.npz"
    pair,pending = restore(initial,o)
    fields = observer.fields(pair[1],True)
    ledger = np.zeros(3,wide)
    logs, events = [], []
    clocks = [float(r["time"]) for r in reference[1::2]]
    assert clocks[-1]==first_time
    for i,end in enumerate(clocks):
        old = pair[1]
        solver.incoming_stage = pair[0]
        trial = solver.trial(old,end,pending)
        validate(o,old,trial)
        assert np.array_equal(np.flatnonzero((trial[1].theta>0)&(old.theta==0)),pending)
        pending = empty
        lo = gate(o,trial[1].theta>0,trial[3])[0]
        if lo<2.e-9 and i+1<len(clocks):
            target = clocks[i+1]
            high = solver.trial(old,min(target,end+1.e-6*(target-old.time)),empty)
            if gate(o,old.theta>0,high[3])[0]<0:
                pending, event = permissions(o,old,trial,high,target)
                events.append(event)
                save(folder/"permission",trial,pending)
        for k,(row,_,_,f) in enumerate(observer.check(old,trial,fields,i+1==len(clocks))):
            recorded = reference[2*i+k]
            assert row["time"]==float(recorded["time"])
            assert row["count"]==int(float(recorded["count"]))
            if frames:
                compare_fields(o,trial[k],trial[2+k],next(frames),1)
            if k:
                ledger = append_work(ledger,row)
            row.update(step=i+1,grants=len(pending),factors=solver.corrections)
            logs.append(row)
            fields = f
        pair = trial
        if (i+1)%16==0:
            print(label,i+1,end,"pairs",solver.pairs,"s",round(perf_counter()-start_cost,2),flush=True)
    saved, grant = restore(start/(label+".npz"),o)
    same(saved,pair)
    assert len(events)==1 and not len(grant) and not len(pending)
    save(folder/"final",pair,pending)
    (folder/"work.txt").write_text(" ".join(map(str,ledger))+"\n")
    write(folder/"stages.csv.gz",logs)
    write(folder/"formation.csv",events)
    write(folder/"cost.csv",[dict(run=label,steps=len(clocks),pairs=solver.pairs,
                                  factors=solver.corrections,seconds=perf_counter()-start_cost,
                                  KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                                  wall=ledger[0],friction=ledger[1],radiation=ledger[2])])
    print(label,len(logs),ledger,"exact committed pair",flush=True)
    if cross:
        across(o,label,solver,pair,ledger,folder)


def across(o,label,solver,pair,ledger,folder):
    """Carry the same solver and in-memory parent across the serialized boundary."""
    from advance import presets, Observations
    name, = [key for key,value in presets.items() if value[0]==label]
    split = root/name/"01"
    stages = read(split/"stages.csv.gz")
    assert np.array_equal(ledger,np.loadtxt(root/label/"work.txt",dtype=wide))
    stream = Observations(o,pair[1],(pair,empty,ledger,np.zeros((2,o.ns),wide)))
    records = []
    for k in (1,2):
        last = stages[2*k-1]
        old = stream.pair[1]
        solver.incoming_stage = stream.pair[0]
        trial = solver.trial(old,float(last["time"]),empty)
        stream.accept(trial,empty,k)
        expected,pending = restore(split/f"pair{k}.npz",o)
        same(trial,expected)
        assert not len(pending)
        totals = [wide(last[f+"_total"]) for f in ("wall","friction","radiation")]
        assert np.array_equal(stream.totals,totals)
        records.append(dict(step=k,time=trial[1].time,equal=1,work=peak(stream.totals-totals)))
    write(folder/"split.csv",records)
    print(label,"uninterrupted pairs and total work identical")


if __name__=="__main__":
    if sys.argv[1]=="proposals":
        for name in ("python32","python64"):
            print(name,"unequal regenerated clocks",clock_report(name,control_rows(name)))
    else:
        run(sys.argv[1],"--cross" in sys.argv)
