"""Reduce one path in chronological order, including the two independently observed sides."""
import argparse
from collections import defaultdict
import numpy as np

from hold_fe import root, read, write, trace, corner, wide
from measures import Origins, reduce_path, thresholds
from front import entrance
from work_balance import balance


def channel(folder,side,name):
    return [r for r in read(folder/(name+".csv.gz")) if int(r["side"])==side]


def passage(folder):
    """Only accepted endpoints define the 20B marker brackets. Keep internal samples separately."""
    rows = []
    series = defaultdict(list)
    for r in read(folder/"markers.csv.gz"):
        key = int(r["side"]),float(r["x_over_ell"]),int(r["linear"])
        series[key].append(r)
    for (side,marker,linear),observations in series.items():
        for endpoints_only in (1,0):
            samples = [r for r in observations if not endpoints_only or int(r["stage"])]
            for event in ("trace","signed","passed","joint","strict"):
                hits = [j for j,r in enumerate(samples) if int(r[event])]
                j = hits[0] if hits else len(samples)
                after = samples[min(j,len(samples)-1)]
                rows.append(dict(side=side,marker=marker,linear=linear,endpoints=endpoints_only,
                                 event=event,first=after["time"] if hits else "",
                                 previous=samples[j-1]["time"] if j else "",
                                 stage=after["stage"],persistent=int(bool(hits) and len(samples)==j+len(hits)),
                                 **{k:after[k] for k in ("x","s","outward_s","slip","travel","incident",
                                                          "since575","fresh_slip","fresh_travel","V","f")}))
    write(folder/"passage.csv",rows)
    return rows


def crossings(origin,paths,folder):
    """First station crossing for each travel origin. Keep pre-existing passes left censored."""
    grid = origin.grid
    records = []
    times = np.array([corner])
    previous = origin.end["travel"]
    for path in [None,*paths]:
        if path is None:
            keys = np.arange(len(previous))
            travel = previous[None,:]
            birth = origin.end["birth"][None,:]
            before = corner
        else:
            before = times[-1]
            h = trace(path)
            keys,times,travel,birth = (h[k] for k in ("keys","time","travel","birth"))
            assert before<min(times) and np.all(travel[0]>=previous[keys])
            assert np.all(np.diff(travel,axis=0)>=0)
        for name,baseline in (("since575",origin.early),("fresh_travel",origin.end["travel"]),
                              ("travel",np.zeros_like(previous))):
            amount = travel-baseline[keys]
            for limit in thresholds:
                new = amount[-1]>=limit
                if path is not None:
                    new &= previous[keys]-baseline[keys]<limit
                ids = np.flatnonzero(new)
                if not len(ids):
                    continue
                which = (amount[:,ids]>=limit).argmax(axis=0)
                for i,j in zip(ids,which,strict=True):
                    key = keys[i]
                    left = times[j-1] if j else before
                    value = amount[j-1,i] if j else previous[key]-baseline[key]
                    if path is not None:
                        assert value<limit<=amount[j,i]
                    records.append(dict(side=int(np.sign(grid.x[key])),key=key,x=abs(grid.x[key]),
                                        s=abs(grid.s[key]),ds=grid.ds[key],origin=name,level=limit,
                                        birth=birth[j,i],last=left if path is not None else "",
                                        first=times[j],lower=value if path is not None else "",
                                        upper=amount[j,i],stage=j%2 if path is not None else 1))
        previous = np.zeros_like(previous)
        previous[keys] = travel[-1]
    assert len(records)==len(set((r["key"],r["level"],r["origin"]) for r in records))
    write(folder/"crossings.csv.gz",records)
    return records


def check_reach(output,events):
    """Check weighted length against independently accumulated crossings in every stage."""
    cumulative = defaultdict(float)
    pending = defaultdict(float)
    for r in events:
        key = (r["origin"],r["side"],r["level"])
        pending[key,r["first"]] += r["ds"]
    for r in read(output/"reach.csv.gz"):
        if r["criterion"]=="joint":
            continue
        key = (r["criterion"],int(r["side"]),float(r["level"]))
        cumulative[key] += pending.pop((key,float(r["time"])),0.)
        assert abs(cumulative[key]-float(r["length"]))<1.e-13
    assert not pending


def analyze(location,base,name,blocks,output):
    origin = Origins(location,base)
    paths = [location/b for b in blocks]
    if base in ("coarse","fine"):
        initial = read(location/base/"corner.csv")[0]
    else:
        opening = "native/ramp45" if base=="native" else base+"/09"
        initial = read(location/opening/"stages.csv.gz")[-1]
    reduce_path(base,location,blocks,output)
    results = balance(origin,initial,paths)
    write(output/"work.csv",results)
    records = crossings(origin,paths,output)
    check_reach(output,records)
    passages = passage(output)
    curve = read(output/"curve.csv.gz")
    for side in (-1,1):
        start,finish = [r for r in (curve[0],curve[1],curve[-2],curve[-1]) if int(r["side"])==side]
        print(name,side,"s20 mm",float(start["s200"])*1000,float(finish["s200"])*1000,
              "width mm",float(finish["r200"])*1000,"fresh bend slip um",float(finish["bend_slip"])*1.e6)
    print(name,"energy J/m",*[float(results[-1][k]) for k in
                              ("bulk","spring","fracture","friction","radiation","raw")])
    for p in passages:
        if p["event"]=="joint" and p["endpoints"] and p["linear"] and p["first"]:
            print(name,p["side"],p["marker"],p["previous"],p["first"])


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("origin")
    p.add_argument("blocks",nargs="+")
    p.add_argument("--label")
    a = p.parse_args()
    name = a.label or a.origin
    analyze(root,a.origin,name,a.blocks,root/"measure"/name)
