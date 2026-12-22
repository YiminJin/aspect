"""Recount time failures, preserving the responsible station and the actual motion changes."""
from pathlib import Path
import argparse

import numpy as np

from hold_fe import root, read, write, trace, wide
from clocks import summary, independent_scores
from front import entrance, outside
from measures import Origins
from types import SimpleNamespace


def observations(h,step,key):
    keys = h["keys"]
    j = np.searchsorted(keys,key)
    if j>=len(keys) or keys[j]!=key:
        return {}
    return {k:h[k][step,j] for k in ("C","D","slip","travel","theta","f","V","birth")}


def decompose(row):
    """Split a traction gap into a missing-station or a rate and an age contribution."""
    if "left_V" not in row or "right_V" not in row or min(row["left_C"],row["right_C"])<=0:
        row["shared"] = 0
        return
    row["shared"] = 1

    def traction(v,age):
        # SI constants of the physical signed resistance, directly at an observed stage.
        q = v/2.e-6*np.exp((.75+.0156*np.log(age))/.0137)
        return 4203173.4*v+82200*np.arcsinh(q)
    for side in ("left","right"):
        p = side+"_"
        value = traction(row[p+"V"],row[p+"theta"])
        assert abs(value-row[p+"f"])<1.e-4
        row[p+"power"] = row[p+"f"]*row[p+"V"]
        row[p+"law_error"] = abs(value-row[p+"f"])
    cross = traction(row["right_V"],row["left_theta"])
    row["age_term"] = cross-traction(row["right_V"],row["right_theta"])
    row["rate_term"] = traction(row["left_V"],row["left_theta"])-cross
    assert abs(row["rate_term"]+row["age_term"]-row["left_f"]+row["right_f"])<2.e-4


def rescore(location,name,left,right,origin,source):
    paths = [location/label for label in (left,right)]
    h = [trace(path) for path in paths]
    rows = read(source)
    grid = origin.grid
    x = abs(grid.x)
    guide = SimpleNamespace(seed=origin.seed,zone=np.where((x>entrance)&(x<outside),"bend","other"))
    rebuilt = independent_scores([r.copy() for r in rows],*paths,guide)
    for original,check in zip(rows,rebuilt,strict=True):
        assert all(str(check[key])==str(original[key]) for key in original)
    totals,peaks = [],[]
    for label,group in (("all",rows),("internal",[r for r in rows if r["left_stage"]=="0"]),
                        ("endpoint",[r for r in rows if r["left_stage"]=="1"]),
                        ("smooth",[r for r in rows if int(r["smooth"])]),
                        ("switch",[r for r in rows if not int(r["smooth"])])):
        if not group:
            continue
        totals.append(dict(test=name,part=label,left=left,right=right,**summary(group)))
        for metric in ("force","speed","bend_force","bend_speed"):
            at = max(group,key=lambda r:wide(r[metric]))
            if not wide(at[metric])>0:
                continue
            key = int(at[metric+"_key"])
            peak = dict(test=name,part=label,metric=metric,gap=at[metric],time=at["time"],
                        key=key,x=grid.x[key],s=grid.s[key],seed=int(guide.seed[key]),
                        left_stage=at["left_stage"],right_stage=at["right_stage"],
                        left_switch=at["left_switch"],right_switch=at["right_switch"],
                        left_only=at["left_only"],right_only=at["right_only"])
            for tag,obs in zip(("left","right"),h):
                step, = np.flatnonzero(obs["time"]==float(at["time"]))
                data = observations(obs,step,key)
                peak.update({tag+"_"+k:v for k,v in data.items()})
                previous = np.flatnonzero(obs["time"]<=float(at["start"]))
                first = previous[-1]+1 if len(previous) else 0
                if first:
                    before = np.unpackbits(obs["masks"][first-1,0])
                else:
                    with np.load(paths[int(tag=="right")]/"start.npz") as f:
                        before = f["ed"]>f["md"]
                changed = []
                for i in range(first,step+1):
                    active = np.unpackbits(obs["masks"][i,0])
                    changed.extend(f"{j}@{obs['time'][i]}:{int(active[j])}"
                                   for j in np.flatnonzero(active!=before))
                    before = active
                peak[tag+"_changes"] = " ".join(changed)
            decompose(peak)
            peaks.append(peak)
    return totals,peaks


def report(location,comparison,output):
    totals,peaks = [],[]
    for name,left,right,label in comparison:
        a,b = rescore(location,name,left,right,Origins(location,label),
                      location/"comparisons"/(name+".csv.gz"))
        totals.extend(a)
        peaks.extend(b)
        print(name,*(a[0][k] for k in ("count","force_n","original_n","force","speed","net",
                                       "left_only_sum","right_only_sum")),flush=True)
    output.mkdir(parents=True,exist_ok=True)
    write(output/"accuracy.csv",totals)
    write(output/"peaks.csv",peaks)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("last",type=int)
    a = p.parse_args()
    comparisons = [(f"coarse-{n:02}_fine-{n:02}",f"coarse/{n:02}",f"fine/{n:02}","coarse")
                   for n in range(1,a.last+1)]
    report(root,comparisons,root/"measure")
