"""Audit the recorded pre-pivot iterates and first divergent guesses against 20C.10."""
from collections import defaultdict
import argparse

import numpy as np

from hold_fe import read, root, trace, wide, write
from trials import archive, failed, requests


def replay(location, name, tag, number):
    folder = location/tag
    old = archive/failed[name]
    rows = read(folder/"trials.csv")
    fail = rows[number-1]
    assert int(fail["pair"])==number and int(fail["limit"]) and not int(fail["seeds"])
    with np.load(old/"end.npz") as end:
        assert float(fail["parent"])==end["etime"]
        target = next(x for x in requests(old) if x>float(end["etime"]))
        assert target==float(fail["end"])
        previous = end["ed"]>end["md"]
        incoming = previous.copy()
    if number==1:
        with np.load(folder/"start.npz") as start,np.load(old/"end.npz") as end:
            for k in end.files:
                assert np.array_equal(start[k],end[k])
    if number>1:
        # Every stage of the reproduced prefix, including solved and reassembled signs.
        a,b = trace(old),trace(folder)
        assert read(folder/"stages.csv.gz")[:len(a["time"])]==read(old/"stages.csv.gz")
        assert all(np.array_equal(a[k],b[k] if k=="keys" else b[k][:len(a[k])]) for k in a)
        assert int(read(folder/"prefix.csv")[0]["exact"])
    start = sum(int(r["factors"]) for r in rows[:number-1])
    steps = [r for r in read(folder/"iterations.csv.gz") if int(r["pair"])==number]
    changes = defaultdict(list)
    for r in read(folder/"rows.csv.gz"):
        if int(r["pair"])==number and not r["action"].startswith("seed"):
            changes[int(r["iteration"])].append(r)
    prior = read(old/"iterations.csv") if (old/"iterations.csv").exists() else []
    reference = iter(prior)
    checked = 0
    free = incoming
    moved_to_e = False
    for entry in steps:
        movements = changes[int(entry["iteration"])]
        if entry["stage"]=="e" and moved_to_e:
            # The e predictor starts with the converged g motion, not the prior Newton mask.
            # The failed window quite correctly published no g. Its exact
            # same-time replay recorded the e obstacle, which is d_g.
            with np.load(location/"guarded/even2/bracket1.npz") as bracket,np.load(old/"end.npz") as end:
                assert name=="even2" and float(entry["time"])==bracket["time"]
                free = bracket["lower"]>end["ed"]
            moved_to_e = False
        elif entry["stage"]=="g":
            moved_to_e = True
        before_pivot = None
        removed = []
        for r in movements:
            i = int(r["row"])
            assert free[i]==int(r["free_in"])
            if r["action"]!="classify" and before_pivot is None:
                before_pivot = free.copy()
            if r["action"]=="pivot" and free[i] and not int(r["free_out"]):
                removed.append(i)
            free[i] = int(r["free_out"])
        if before_pivot is None:
            before_pivot = free.copy()
        assert int(entry["count"])==before_pivot.sum()
        if int(entry["converged"]) or not prior:
            continue
        other = next(reference)
        focus = next(r for r in movements if r["action"]=="classify" and r["row"]==entry["worst"])
        for k in ("mixed","worst","ratio","reaction","count"):
            assert wide(entry[k])==wide(other[k]),(k,entry[k],other[k])
        for k,old_k in (("tolerance","limit"),("d","d"),("lower","lower")):
            assert wide(focus[k])==wide(other[old_k])
        assert int(entry["factor"])-start==int(other["correction"])
        assert int(entry["iteration"])-int(steps[0]["iteration"])+1==int(other["iteration"])
        assert " ".join(map(str,removed))==other["removed"]
        assert " ".join(map(str,np.flatnonzero(previous!=before_pivot)))==other["changed"]
        previous = before_pivot
        checked += 1
    assert checked==len(prior)
    final = steps[-1]
    assert final["time"]==fail["time"]
    record = dict(name=name,path=tag,matched=checked,parent=fail["parent"],end=fail["end"],
                  stage=fail["stage"],time=final["time"],worst=final["worst"],reaction=final["reaction"],
                  ratio=final["ratio"],mixed=final["mixed"],factors=fail["factors"])
    print(record)
    return record


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--late",action="store_true")
    a = parser.parse_args()
    jobs = [("even2","guard/even2",8),("even2","guarded/even2",1),("shift1","guarded/shift1",6)]
    if not a.late:
        jobs.extend((name,"retry/"+name,1) for name in ("early","mesh","nested"))
    results = [replay(root,*job) for job in jobs]
    write(root/"prefix.csv",results)
