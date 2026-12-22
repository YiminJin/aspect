"""Compare both recovered stages and the original scalar experiment, including the split control."""
import argparse
from pathlib import Path

import numpy as np

from hold_fe import root, read, write, wide
from rates import values, comparisons, gaps
from trials import archive, failed
from measures import Origins


def replay(case, location):
    """The archived 48-grid retries are complete pairs. Compare all arrays with signed zeros."""
    solved = location/"retry"/case
    if case=="early":
        source = location/"pilot/early"
        reference = source/"end.npz"
        rows = read(source/"seeds.csv")
    else:
        label,idx = ("mesh48",15) if case=="mesh" else ("time48",28)
        source = archive/label/"14"
        reference = source/f"retry{idx}.npz"
        rows = read(source/"initial_guess.csv")
    with np.load(reference) as x,np.load(solved/"end.npz") as y:
        assert set(x.files)==set(y.files)
        for k in x.files:
            assert np.array_equal(x[k],y[k]) and np.array_equal(np.signbit(x[k]),np.signbit(y[k])),k
    trials = read(solved/"trials.csv")
    seeds = read(solved/"seeds.csv")
    assert len(seeds)==len(rows)==len(trials)-1
    for j,(r,s) in enumerate(zip(rows,seeds,strict=True)):
        for k in ("time","first","second","d0","d1","row","probes","fraction"):
            assert wide(r[k])==wide(s[k if k!="fraction" else "weight"]),(case,k)
        assert r["failed_factors"]==trials[j]["factors"]
        assert r["retry_factors"]==trials[j+1]["factors"]
        assert r["end"]==trials[j+1]["end"]
        assert r["parent"]==trials[j+1]["parent"]
    print(case,len(rows),"matching scalar interventions and identical both-stage solution",flush=True)
    return dict(case=case,reference=reference.name,seeds=len(rows),time=rows[-1]["end"],
                exact=1,factors=sum(int(r["factors"]) for r in trials))


def split_test(location):
    """The 20C.10 refined reference inserted a new endpoint at the failed g time."""
    old = archive/failed["early"]
    full = location/"retry/early"
    split = archive/"fine/06"
    with np.load(old/"end.npz") as a:
        start = float(a["etime"])
        left = next(s for s in values(split) if s["time"]==start)
        for f in ("V","slip","travel","theta","birth","f"):
            assert np.array_equal(left[f],a["e"+f])
    origins = [Origins(archive,"fine")]*2
    rows = [gaps(x,y,origins) for x,y in comparisons([full],[split],start)]
    assert len(rows)==2
    for row in rows:
        print("Original request against split clock",*[row[k] for k in
              ("time","speed","force","slip","C_relative","support","moves")],flush=True)
    return rows


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=root)
    p.add_argument("--output",type=Path,default=root/"checks")
    a = p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    write(a.output/"seed_checks.csv",[replay(k,a.data) for k in ("early","mesh","nested")])
    write(a.output/"split.csv",split_test(a.data))
