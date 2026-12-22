"""Separate failure to converge from a different admissible choice at the same time."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from hold_fe import root, read, write, wide, trace
from trials import archive, failed


def equal_files(left, right):
    """Every field, including signed zeros. Ignore unused ABI padding."""
    with np.load(left) as a, np.load(right) as b:
        assert sorted(a.files)==sorted(b.files)
        for k in a:
            x,y = a[k],b[k]
            assert np.array_equal(x,y) and np.array_equal(np.signbit(x),np.signbit(y)),(left,right,k)


def inputs(data, family, case):
    if family=="other":
        source = data/("origin/21" if case=="even0" else "retry/"+case)
        return source,data/"cold"/case,1
    if case=="next":
        return data/"repeat/even2",data/"guarded/even2",2
    source = archive/failed[case]
    if case in ("even2","shift1"):
        return source,data/"guarded"/case,6 if case=="shift1" else 1
    return source,data/"retry"/case,1


def pivot_control(data):
    """Check identical pre-intervention iterates, bracket and scalar function values."""
    base,other = (data/name/"early" for name in ("incoming","unpivoted"))
    equal_files(base/"bracket1.npz",other/"bracket1.npz")
    for table in ("iterations.csv.gz","rows.csv.gz","scalar.csv.gz"):
        def first_attempt(path):
            return [r for r in read(path/table) if int(r["pair"])==1
                    and not r.get("action","").startswith("seed")]
        assert first_attempt(base) and first_attempt(base)==first_attempt(other),table
    x,y = (read(p/"backtrack.csv.gz") for p in (base,other))
    assert x[0]["before"]==y[0]["before"]
    assert len(y)==7 and all(int(r["accepted"]) and float(r["scale"])==1 for r in y)
    assert not any(int(r["accepted"]) for r in x[-17:])
    assert all(int(r["row"])==4746 for r in x[-17:])
    assert (base/"failure.txt").exists() and (other/"complete").exists()
    print("Pivot control shares the first 60 iterations and scalar probes.",
          "Merits",x[0]["before"],x[-1]["before"],y[-1]["after"])


def challenge(data, family, case):
    folder = data/family/case
    source,reference,step = inputs(data,family,case)
    equal_files(source/"end.npz",folder/"start.npz")
    trials = read(folder/"trials.csv")
    cost, = read(folder/"cost.csv")
    seeds = read(folder/"seeds.csv") if (folder/"seeds.csv").exists() else []
    target, = np.loadtxt(folder/"targets.txt",ndmin=1)
    proposed = read(reference/"stages.csv.gz")[2*step-2:2*step]
    assert target==float(proposed[1]["time"])
    for r in trials:
        assert int(r["unchanged"]) and float(r["end"])==target
    for seed in seeds:
        i = int(seed["pair"])
        assert int(trials[i-1]["limit"]) and seed["time"]==trials[i-1]["time"]
        assert 0<float(seed["weight"])<1 and wide(seed["first"])*wide(seed["second"])<0
        with np.load(folder/f"bracket{i}.npz") as z:
            j = int(seed["row"])
            assert z["free0"][j] and z["free1"][j]
            assert z["r0"][j]*z["r1"][j]<0
            for end in ("d0","d1"):
                assert np.all(z[end]>=z["lower"]) and np.max(z[end])<1
    record = dict(predictor=family,case=case,reference=str(reference.relative_to(data)),
                  start=trials[0]["parent"],target=target,factors=cost["factors"],
                  elapsed=cost["elapsed"],limits=sum(int(r["limit"]) for r in trials),
                  seeds=len(seeds),steps=cost["steps"],same_parent=1)
    if (folder/"failure.txt").exists():
        assert int(cost["steps"])==0 and int(trials[-1]["limit"])
        assert not any((folder/k).exists() for k in ("stages.csv.gz","complete","history.npz","uniqueness.csv"))
        equal_files(folder/"start.npz",folder/"end.npz")
        equal_files(source/"ledger.npz",folder/"ledger.npz")
        last = read(folder/"iterations.csv.gz")[-1]
        record.update(refused_time=last["time"],worst_row=last["worst"],
                      pre_pivot_ratio=last["ratio"],unchanged_ledger=1)
        return record
    assert (folder/"complete").exists() and int(cost["steps"])==1
    assert not int(trials[-1]["limit"])
    observed = read(folder/"uniqueness.csv")
    a,b = trace(reference),trace(folder)
    sl = slice(2*step-2,2*step)
    assert np.array_equal(a["keys"],b["keys"])
    for k in ("time","birth"):
        assert np.array_equal(a[k][sl],b[k])
    assert len(b["time"])==len(observed)==2
    # Distinguish motion from a change of sign on an almost zero moving residual.
    x,y = [np.unpackbits(v,axis=2).astype(bool) for v in (a["masks"][sl],b["masks"])]
    held = ~(x[:,0]|y[:,0])
    record["moving"] = np.count_nonzero(x[:,0]!=y[:,0])
    record["support"] = np.count_nonzero(x[:,1]!=y[:,1])
    record["held_sign"] = np.count_nonzero((x[:,2]!=y[:,2]) & held)
    record["rebuilt_sign"] = np.count_nonzero((x[:,3]!=y[:,3]) & held)
    record["tests"] = " ".join(sorted(set.union(*(set(r["over"].split()) for r in observed))))
    for k in ("V","f","slip","travel","C","theta","friction","radiation"):
        record[k] = np.max(abs(a[k][sl]-b[k]))
    for k in ("speed","force","C_gap","margin","damage","energy","friction_delta","radiation_delta"):
        record[k] = max(abs(wide(r[k])) for r in observed)
    assert record["speed"]==record["V"] and record["force"]==record["f"]
    return record


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("--data",type=Path,default=root)
    p.add_argument("--output",type=Path,default=root/"checks")
    a = p.parse_args()
    results = []
    for family in ("incoming","opposite","other","unpivoted"):
        cases = ("early","mesh","nested")
        cases += ("even0",) if family=="other" else ("even2","shift1","next")
        if family=="unpivoted":
            cases = ("early",)
        for name in cases:
            result = challenge(a.data,family,name)
            results.append(result)
            print(family,name,result["steps"],result.get("tests","refused"),
                  result.get("speed",""),result.get("force",""),flush=True)
    pivot_control(a.data)
    assert len(results)==17
    a.output.mkdir(exist_ok=True,parents=True)
    write(a.output/"challenges.csv",results)
