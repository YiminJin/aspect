"""Reconstruct every differing phase motion on both clocks from the saved Bernstein coefficients."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from readback import load, save


def history(archive, location, measure, name, watch):
    """Rebuild motion without using either solver's stored masks."""
    times,changes,coefficients = [],[],[]
    old = None
    for row in load(measure/name/"blocks.csv"):
        tag = row["block"]
        folder = archive/tag.removeprefix("20C10/") if tag.startswith("20C10/") else location/tag
        with np.load(folder/"start.npz") as f:
            if old is None:
                old = f["ed"]
                times.append(float(f["etime"]))
                coefficients.append(old[watch])
                changes.append(np.zeros(len(old),bool))
            assert times[-1]==float(f["etime"]) and np.array_equal(old,f["ed"])
        with np.load(folder/"phase.npz") as f:
            ids,phase = f["rows"],f["phase"]
        with np.load(folder/"history.npz") as f:
            for t,d in zip(f["time"],phase,strict=True):
                current = np.zeros_like(old)
                current[ids] = d
                assert t>times[-1] and np.all(current>=old)
                times.append(t)
                changes.append(current>old)
                coefficients.append(current[watch])
                old = current
    return np.array(times),np.array(changes),np.array(coefficients)


def compare(args, left, right):
    """An increment over a shared span can differ from motion at its last stage."""
    sources = sorted((args.archive/"comparisons").glob(f"{left}-*_{right}-*.csv.gz"))
    if left=="mesh48":
        sources.extend(sorted(args.comparisons.glob("mesh48-*.csv.gz")))
    records = [r for path in sources for r in load(path)]
    watch = sorted({int(i) for r in records for k in ("move_ids","net_ids") for i in r[k].split()})
    histories = [history(args.archive,args.data,args.measure,name,watch) for name in (left,right)]
    times,ix,iy = np.intersect1d(histories[0][0],histories[1][0],return_indices=True)
    assert times[0]==8.e-6 and ix[0]==iy[0]==0
    rows = []
    for j,r in enumerate(records,1):
        assert float(r["time"])==times[j],(j,r["time"],times[j])
        moving,net = [],[]
        for (_,change,_),index in zip(histories,(ix,iy)):
            moving.append(change[index[j]])
            net.append(change[index[j-1]+1:index[j]+1].any(axis=0))
        for key,(x,y) in (("move",moving),("net",net)):
            different = np.flatnonzero(x!=y)
            assert " ".join(map(str,different))==r[key+"_ids"]
            for i in different:
                info = dict(left=left,right=right,test=key,row=i,previous=times[j-1],time=times[j])
                k = watch.index(i)
                for tag,(clock,change,phase),index in zip(("left","right"),histories,(ix,iy)):
                    a,b = index[j-1],index[j]
                    after = np.flatnonzero(change[b+1:,i])
                    info.update({tag+"_motion":int(change[b,i]),tag+"_increment":phase[b,k]-phase[a,k],
                                 tag+"_before":phase[a,k],tag+"_current":phase[b,k],tag+"_final":phase[-1,k],
                                 tag+"_next":clock[b+1+after[0]] if after.size else ""})
                info["positive_changed"] = int((info["left_final"]>0)!=(info["right_final"]>0))
                info["future_motion_changed"] = int(bool(info["left_next"])!=bool(info["right_next"]))
                info["increment_gap"] = abs(info["left_increment"]-info["right_increment"])
                rows.append(info)
    assert len(times)==len(records)+1
    for test in ("move","net"):
        sub = [r for r in rows if r["test"]==test]
        print(left,test,len(records),"shared times,",len({r["time"] for r in sub}),"with differences,",
              len(sub),"rows, max increment gap",max(r["increment_gap"] for r in sub),
              "different future motion and positive support",
              sum(r["future_motion_changed"] for r in sub),sum(r["positive_changed"] for r in sub))
    return rows


if __name__=="__main__":
    p = ArgumentParser()
    for label in ("archive","data","measure","comparisons","output"):
        p.add_argument(label,type=Path)
    args = p.parse_args()
    rows = compare(args,"coarse","fine")+compare(args,"mesh48","time48")
    save(args.output,rows)
