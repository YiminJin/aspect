"""Reduce one path in chronological order, including the two independently observed sides."""
import argparse
from collections import defaultdict
import numpy as np

from hold_fe import root, read, write, trace, corner, wide
from measures import Origins, reduce_path, thresholds, observations, samples
from front import levels, front, ell
from work_balance import balance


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
    level_sensitivity(folder,series)
    return rows


def level_sensitivity(folder,series):
    """Vary only the phase observation at the physical markers, retaining the slip tests."""
    profiles = {(int(r["side"]),r["time"]):r for r in read(folder/"curve.csv.gz")}
    rows = []
    for (side,marker,linear),observations in series.items():
        if not linear:
            continue
        samples = [r for r in observations if int(r["stage"])]
        for level in levels:
            field = "x"+str(round(1.e4*level))
            # The reported reach is the supremum of the component.
            # The point itself can still fail on a discontinuous face.
            reach = [float(profiles[side,r["time"]][field])>=float(r["x"]) for r in samples]
            closed = [hit and float(r["incident"])>=level for hit,r in zip(reach,samples)]
            joint = [hit and int(r["signed"]) and int(r["passed"])
                     for hit,r in zip(closed,samples)]
            if level==.020:
                assert reach==[int(r["trace"]) for r in samples]
                assert joint==[int(r["strict"]) for r in samples]
            entry = dict(side=side,marker=marker,level=level)
            for name,test in (("reach",reach),("closed",closed),("joint",joint)):
                j = next((j for j,hit in enumerate(test) if hit),len(samples))
                entry[name+"_previous"] = samples[j-1]["time"] if j else ""
                entry[name+"_first"] = samples[j]["time"] if j<len(samples) else ""
            rows.append(entry)
    write(folder/"phase_levels.csv",rows)


def later_passage(folder):
    """When do the passing stations first include a section born after the stop?"""
    records = read(folder/"birth.csv.gz")
    results = []
    for side in (-1,1):
        later = [r for r in records if int(r["side"])==side and r["birth"]=="later"]
        for endpoints_only in (1,0):
            samples = [r for r in later if not endpoints_only or int(r["stage"])]
            passed = [j for j,r in enumerate(samples) if int(r["joint_count"])>0]
            if passed:
                j = passed[0]
                assert j>0
                results.append(dict(endpoints=endpoints_only,previous=samples[j-1]["time"],
                                    first=samples[j]["time"],persistent=int(len(passed)==len(samples)-j),
                                    **samples[j]))
            else:
                results.append(dict(endpoints=endpoints_only,previous=samples[-1]["time"],
                                    first="",persistent=0,**samples[-1]))
    write(folder/"later_passage.csv",results)


def shifted_passage(location,tests,output):
    """Compare actual endpoint passage times on short, independently displaced windows."""
    from campaign import passage_windows
    origin = Origins(location,"coarse")
    rows = []
    windows = sorted({label for _,a,b,_ in tests for label in (a,b)
                      if label.split("/")[0] in passage_windows})
    for name in windows:
        position = passage_windows[name.split("/")[0]]
        folder = location/name
        with np.load(folder/"start.npz") as f:
            left = float(f["etime"])
            for side in (-1,1):
                assert front(f["ed"],origin.grid.nx,side)[0][-1]<position*ell
        _,_,points,groups = observations(origin,samples(folder,origin.grid))
        for side in (-1,1):
            marker = [r for r in points if r["x_over_ell"]==position and r["side"]==side and r["linear"]]
            later = [r for r in groups if r["birth"]=="later" and r["side"]==side]
            # The first overlap on the nominal paths falls in the
            # second marker window. It precedes the outer window.
            events = [("joint",marker)]
            if position==2.:
                events.append(("joint_count",later))
            for event,records in events:
                for endpoints_only in (1,0):
                    track = [r for r in records if not endpoints_only or r["stage"]]
                    hit = next((j for j,r in enumerate(track) if r[event]),len(track))
                    first = track[hit]["time"] if hit<len(track) else ""
                    rows.append(dict(window=name,side=side,marker=position,start=left,end=track[-1]["time"],
                                     event=event,endpoints=endpoints_only,first=first,
                                     previous=track[hit-1]["time"] if hit else left))
    if rows:
        write(output/"window_passage.csv",rows)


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
    later_passage(output)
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
