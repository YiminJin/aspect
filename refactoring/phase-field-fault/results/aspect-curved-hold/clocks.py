"""Contrast complete states on intersecting physical times without temporal interpolation."""
import argparse
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from hold_fe import ActivationPlane, read, restore, root, trace, write, wide
from comparison import frames, differences
from score20 import scores, bounds, outside
from front import entrance, outside as exit_x


def switches(folder, h, common):
    """Count changes of row motion, including multiple changes inside one common span."""
    with np.load(folder/"start.npz") as f:
        previous = f["ed"]>f["md"]
    changes = np.zeros(len(previous),int)
    for t,mask in zip(h["time"],h["masks"][:,0],strict=True):
        active = np.unpackbits(mask,count=len(previous)).astype(bool)
        changes += active!=previous
        if t in common:
            yield changes.copy()
            changes.fill(0)
        previous = active


def independent_scores(rows,a,b,guide):
    """Recompute the archived scores from the two sparse station and row histories."""
    histories = [trace(path) for path in (a,b)]
    scores(*histories,rows,guide)
    shared = {float(row["time"]) for row in rows}
    transitions = [switches(path,h,shared) for path,h in zip((a,b),histories)]
    for row,l,r in zip(rows,*transitions,strict=True):
        assert l.sum()==int(row["left_switch"]) and r.sum()==int(row["right_switch"])
        delta = r-l
        row.update(left_only=int(np.maximum(-delta,0).sum()),right_only=int(np.maximum(delta,0).sum()),
                   difference_ids=" ".join(f"{j}:{delta[j]}" for j in np.flatnonzero(delta)))
    return rows


def compare(o,left,right,dest):
    start = perf_counter()
    before = [restore(path/"start.npz",o)[0][1] for path in (left,right)]
    seed = before[0].birth==0
    assert before[0].time==before[1].time and np.array_equal(seed,before[1].birth==0)
    time = []
    for path in (left,right):
        with np.load(path/"history.npz") as f:
            time.append(f["time"])
    common = set(np.intersect1d(*time))
    assert common and time[0][-1]==time[1][-1]
    rows = []
    for (x,nx),(y,ny) in zip(frames(o,left,common),frames(o,right,common),strict=True):
        row = differences(o,x,y,before,seed)
        row.update(left_switch=nx,right_switch=ny,smooth=int(nx+ny==0))
        rows.append(row)
        before = x.state,y.state
    assert len(rows)==len(common)
    x = abs(o.rays.foot)*.0625
    guide = SimpleNamespace(seed=seed,zone=np.where((x>entrance)&(x<exit_x),"bend","other"))
    # Independently align the compact histories, including unchanged zero entries.
    independent_scores(rows,left,right,guide)
    dest.parent.mkdir(exist_ok=True,parents=True)
    write(dest,rows)
    print(dest.name,len(rows),"seconds",round(perf_counter()-start,2),summary(rows),flush=True)


def summary(rows):
    values = {k:np.array([wide(r[k]) for r in rows]) for k in
              (*bounds,"speed","bend_speed","bend_force","bend_travel_m","damage","travel_m",
               "new_V","theta_s","support","actual_held_signs","move","net","left_opposed",
               "right_opposed","right_only","left_only","mask_difference","signed_reversals")}
    result = {k:float(np.max(v)) for k,v in values.items()}
    for k,v in values.items():
        failed = [outside(k,x) for x in v] if k in bounds else v>0
        result[k+"_n"] = int(np.count_nonzero(failed))
    for k in ("right_only","left_only"):
        result[k+"_sum"] = int(values[k].sum())
    return dict(count=len(rows),**result)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("pairs",nargs="+",help="left_path:right_path")
    p.add_argument("--n",type=int,default=3)
    p.add_argument("--order",type=int,default=6)
    a = p.parse_args()
    o = ActivationPlane(a.order,a.order,n=a.n)
    for pair in a.pairs:
        left,right = pair.split(":")
        key = pair.replace("/","-").replace(":","_")
        compare(o,root/left,root/right,root/"comparisons"/(key+".csv.gz"))
