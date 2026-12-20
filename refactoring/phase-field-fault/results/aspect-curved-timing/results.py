"""Reduce scratch histories to physical evidence and common-clock comparison tables."""
import sys
import numpy as np
from timing_paths import root
from trajectories import (controls as ramp_controls, track, timing, series, arrivals, ramps,
                          read, write, work, young, ids, fields)
from envelopes import envelopes, box
from retry_group import local_report, depth
from witnesses import witnesses
from comparisons import comparisons, controls, observe_pair, peak_comparison
from stages import ActivationPlane, Dc, alpha, wide, Coupled
from quadrature import reference


def pairs():
    yield "loading","precursor","r8_u64-4","r8_early"
    for x,y in ((0,1),(1,2),(2,3),(2,4),(3,4)):
        yield "loading","inherit",arrivals[x],arrivals[y]
    for source in ("pending","r8"):
        for test,left,right in comparisons(source):
            yield source,test,left,right
    for origin in [*arrivals,"pending_e64-4","u64-4","v64-4"]:
        yield "retry","control",origin,"deep_"+origin
    for x,y in controls():
        yield ("legacy" if x.startswith(("u","v")) else "pending"),"control",x,y


def verdict(a,b,label,source,rows,reactions):
    result = dict(source=source,case=label,run=a.name,other=b.name,
                  origin=abs(a.start-b.start),matched=len(rows),support=sum(r["support"]>0 for r in rows),
                  internal=sum(not r["stage"] for r in rows),endpoint=sum(r["stage"] for r in rows),
                  probes=sum(r["probe"] for r in rows),unmatched=len(a.t)-len(rows),
                  neighbor=max(r["neighbor_ratio"] for r in rows),others=sum(r["other_status"] for r in rows),
                  near_other=sum(r["neighbor_near"] for r in rows))
    if label!="control":
        result.update(established=abs(a.established/b.established-1),from_low=abs(a.from_low/b.from_low-1))
    for k in ("all_f","all_V","old_f","old_V","new_f","new_V"):
        chosen = max((r for r in rows if k in r),key=lambda r:r[k])
        result.update({k:chosen[k],k+"_key":chosen[k+"_key"],k+"_time":chosen["time"]})
    for k in ("all_age","all_U","all_travel","new_age","new_U","new_travel","phase",
              "reaction","increment",*work):
        result[k] = max(abs(r[k]) for r in rows if k in r) if k in rows[-1] else 0.
    for k in ("different","inside","near","coupled","original"):
        result[k] = sum(r[k] for r in reactions)
    result.update(both=sum(r["both"] for r in reactions),
                  fraction=max((max(r["fraction"],r["reverse_fraction"]) for r in reactions),default=0.),
                  ratio=max((r["ratio"] for r in reactions if not r["inside"]),default=0.),
                  bound=max((r["neighbor_bound"] for r in reactions),default=0.))
    return result


def comparisons_at_clocks(o):
    fixed = {s:box(series(s)[2:]) for s in ("pending","r8")}
    matched,swaps,summary,peaks = [],[],[],[]
    exceptions = []
    for source,kind,x,y in pairs():
        r,c = observe_pair(x,y,kind,o.mass,fixed.get(source),exceptions)
        assert r,(x,y)
        matched.extend(r)
        swaps.extend(c)
        a,b = track(x),track(y)
        if kind!="control":
            peaks.extend(peak_comparison(a,b,kind))
        row = verdict(a,b,kind,source,r,c)
        summary.append(row)
        print(x,y,len(r),row["coupled"],row["original"],row["all_f"],row["all_V"],flush=True)
    write("clocks",matched)
    write("reactions",swaps)
    write("neighbor_exceptions",exceptions)
    write("tip_exceptions",(r for r in swaps if r["near"] or r["different"] or r["coupled"] or r["original"]))
    write("summary",summary)
    write("peaks",peaks)


def costs():
    for path in sorted((root/"fe").glob("*/cost.csv")):
        records = read(path)
        name = path.parent.name
        split = path.parent/"changes.csv"
        flags = read(split) if split.exists() else []
        retries = len({(r["start"],r["end"]) for r in flags if r["depth"]<(depth if name.startswith("deep_") else 4)})
        last = records[-1]
        extra = last["pairs"]-len(records)
        event = (path.parent/"event.csv").exists()
        assert extra>=retries and (extra>retries)==event
        yield dict(run=name,case="ramp" if name in ramps else "window",
                   **{k:last[k] for k in ("corrections","pairs","factor","assembly","backsolve","evaluations","wall","KiB")},
                   accepted=len(records),discarded=extra,splits=retries,search=extra-retries,
                   minimum=min(r["dt"] for r in records),maximum=max(r["dt"] for r in records))
    for path in sorted((root/"probes").glob("*/cost.csv")):
        records = read(path)
        yield dict(run=path.parent.name,case="probe",accepted=0,
                   **{k:sum(r[k] for r in records) for k in
                      ("corrections","pairs","factor","assembly","backsolve","evaluations","wall")},
                   KiB=max(r["KiB"] for r in records),discarded=len(records),splits=0,search=0,
                   minimum=min(r["time"]-r["start"] for r in records),
                   maximum=max(r["time"]-r["start"] for r in records))


def summary(a):
    row = a.summary()
    assert np.array_equal(a.active,a.x[:,0,0]>0)
    assert np.all((a.x[:,0]>0).sum(axis=1)==64+a.active*196)
    assert np.array_equal(a.x[:,3]>0,a.x[:,0]>0)
    assert np.array_equal(a.moving[:,0],a.moving[:,2]) and np.array_equal(a.moving[:,1],a.moving[:,3])
    assert (a.margin[~a.moving]>0).all()
    assert abs(row["width"]-.0418769071041652)<1.e-14
    for group,mask in [("new",young),("old",~young)]:
        for i,key in enumerate(fields):
            x = abs(a.x[:,i,mask])
            t,n = np.unravel_index(x.argmax(),x.shape)
            row.update({group+"_"+key:x[t,n],group+"_"+key+"_key":ids[mask][n]})
    # The scheduled step is fixed except for permission and actual mask
    # changes. Report the ceiling that the excursion safeguard implies.
    row.update(ceiling=.43*Dc/(alpha*row["peak"]),max_excursion=max(r["excursion"] for r in a.rows),
               dominant_min=min(r["dominant"] for r in a.rows),dominant_max=max(r["dominant"] for r in a.rows))
    return row


def timeline(names):
    write("windows",(summary(track(s)) for s in names))
    write("timing",(r for s in names for r in timing(track(s))))
    write("boxes",(r for origin in ("pending","r8") for r in envelopes(origin)))
    write("events",(read(p)[0] for p in sorted((root/"fe").glob("*/event.csv"))))
    write("stages",(dict(run=s,time=r["time"],stage=i%2,step=i//2+1,**{
        k:r[k] for k in r if k.startswith(("inc","move","solver","d3","d4","r3","r4")) or
        k in ("count","max_rate","dominant","ratio","minimum","dt","bulk","spring","fracture",*work)})
        for s in names for i,r in enumerate(track(s).rows)))


def integral(o,names):
    solver = Coupled(o)
    solver.restrict(np.isin(np.arange(o.ns),ids))
    volume = o.w.sum(dtype=wide)
    for name in names:
        for row in reference(solver.o,volume,name):
            summary = track(name).summary()
            row.update(wall_gap=row["wall"]-summary["external"],
                       friction_gap=row["friction"]-summary["friction"],
                       radiation_gap=row["radiation"]-summary["radiation"])
            yield row


if __name__=="__main__":
    plane = ActivationPlane()
    names = sorted(p.parent.name for p in (root/"fe").glob("*/start.npz")
                   if not p.parent.name.startswith(("after_","deep_")))
    names += ["e64-4","s64-4","u64-4","v64-4","e64","s64","u64","v64","e32-7","u32-7","e32-4","s32-4","u32-4","v32-4"]
    if "ramp" in sys.argv:
        write("ramp",ramp_controls())
    elif "power" in sys.argv:
        write("integrals",integral(plane,sys.argv[2:]))
    else:
        write("cost",costs())
        timeline(names)
        write("witnesses",(x for s in ("pending","r8") for x in witnesses(s)))
        write("deeper",(r for p in sorted((root/"fe").glob("deep_*")) for r in local_report(p.name)))
        comparisons_at_clocks(plane)
