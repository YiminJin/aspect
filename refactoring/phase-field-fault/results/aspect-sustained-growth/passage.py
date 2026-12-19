"""Observe both sides of the horizontal line on accepted, unreflected states."""
from pathlib import Path
import argparse
import numpy as np
from check20b import (cases, here, inputs, read, FullSearch, save, ledger, peak,
                      wide, table, recover, storage, external)
from sections19 import axial, panels, station, ell

marks = (2.25,2.5,2.75)
sides = (-1,1)
measurements = ("grant","capacity","trace002","trace020","signed","travel","joint")


def scan(run,path):
    full = FullSearch(inputs(cases[run]))
    o = full.o
    work = ledger(path)
    pieces = {side:list(panels(o,side)) for side in sides}
    traces,points,state = [],[],[]
    signed,absolute = wide(0),wide(0)
    for j in range(1+max(work)):
        pair = read(path/f"step{j:04d}.bin",o)
        mid,end = pair.mid.state,pair.end.state
        us = float(end.time)*1.e6
        live = np.zeros(o.ns,bool)
        live[pair.end.labels] = True
        assert (pair.end.C>0).all() and (pair.mid.C>0).all()
        key = dict(run=run,step=j,us=us)
        if not j:
            fields = recover(full.solver,end)
            energy = np.r_[0,0,0,[fields[k] for k in storage]]
            increment = wide(0)
        else:
            previous,energy = energy,work[j]
            change = energy-previous
            increment = change[0]-change[1:].sum()
        signed += increment
        absolute += abs(increment)
        interp = lambda x,y: np.interp(x,o.x.x/ell,np.asarray(y,float))
        # Center vertex of four independent DG traces.
        core = end.d.reshape(o.shape)
        nx,ny = o.nx//2,o.ny//2
        center = [core[ny-jy,nx-jx,2*jy,2*jx] for jy in (0,1) for jx in (0,1)]
        state.append(dict(**key,**dict(zip(external+storage,energy)),signed=signed,absolute=absolute,
                          defect=increment,mid_V=peak(mid.V),end_V=peak(end.V),stations=int(live.sum()),
                          center_phase=min(center),center_jump=np.ptp(center),
                          center_um=interp(0,end.slip)*1.e6,center_age=interp(0,end.theta),
                          center_V=interp(0,end.V),center_Pa=interp(0,end.f)))
        for side in sides:
            front = axial(o,end.d,side,pieces[side])
            traces.append(dict(**key,side=side,**front,core_um=end.slip[station(o,side,0.)]*1.e6))
            for x in marks:
                out = station(o,side,x)
                assert side*o.x.x[out-side]/ell<x<=side*o.x.x[out]/ell
                for exact in (0,1):
                    ids = [out-side,out] if exact else [out]
                    def sample(values):
                        return interp(side*x,values) if exact else values[out]
                    slip,travel = (sample(v)*1.e6 for v in (end.slip,end.travel))
                    # The first contribution to a linear observation and the
                    # time when both supporting addresses exist can differ.
                    pending = np.isin(o.x.cell[ids],pair.pending)
                    signed_ok,travel_ok = slip>=.01,travel>=1.
                    points.append(dict(**key,side=side,x=x,interpolated=exact,station=out,
                                       xi=o.x.x[out]/ell,grant=any(pending),capacity=any(live[ids]),
                                       full=all(live[ids]),trace002=front["s002"]>=x,trace020=front["s020"]>=x,
                                       signed=signed_ok,travel=travel_ok,
                                       joint=front["s020"]>=x and signed_ok and travel_ok,
                                       slip_um=slip,travel_um=travel,rate=sample(end.V),
                                       age=sample(end.theta),resistance=sample(end.f)))
    return state,traces,points


def passages(points):
    for side in sides:
        for x in marks:
            for exact in (0,1):
                series = [p for p in points if (p["side"],p["x"],p["interpolated"])==(side,x,exact)]
                for event in (*measurements,"full"):
                    found = [i for i,p in enumerate(series) if p[event]]
                    i = found[0] if found else -1
                    last = series[-1]
                    row = series[i]
                    if event=="joint" and found:
                        assert all(p[event] for p in series[i:])
                    yield dict(run=row["run"],side=side,x=x,interpolated=exact,station=row["station"],
                               xi=row["xi"],event=event,lower=series[i-1 if found else -1]["us"],
                               upper=row["us"] if found else "",step=i,slip_um=row["slip_um"],
                               travel_um=row["travel_um"],final_slip=last["slip_um"],final_travel=last["travel_um"])


def selected(rows,us,side=None):
    result, = (r for r in rows if abs(float(r["us"])-us)<1.e-9 and
               (side is None or int(r["side"])==side))
    return result


def compare(run,traces,events):
    def neutral(name):
        return [r for r in table(here.parent/"forced-steering/data"/(name+".csv"))
                if r["name"]==cases[run]+"@+0"]
    checks = []
    for ref in neutral("trace"):
        row = selected(traces,float(ref["us"]),int(ref["side"]))
        for key in ("s020","r020","s002","r002"):
            assert abs(float(ref[key])-row[key])<1.e-7
    for side in sides:
        a,b = (selected(traces,t,side) for t in (28,40))
        for level in ("002","020"):
            along = b["s"+level]-a["s"+level]
            across = b["r"+level]-a["r"+level]
            ref, = (q for q in neutral("growth") if int(q["side"])==side
                    and q["level"]==level and q["mode"]=="trace")
            assert abs(along-across-float(ref["excess"]))<1.e-7
            checks.append(dict(run=run,side=side,level=level,along=along,across=across,excess=along-across))
    joint = [r for r in events if r["event"]=="joint"]
    assert len(neutral("joint"))==8
    for ref in neutral("joint"):
        row, = (p for p in joint if all(p[k]==float(ref[k]) for k in ("side","x","interpolated")))
        assert row["step"]>0 and ref["passed"]=="1"
        for key in ("lower","upper","final_slip","final_travel"):
            assert abs(row[key]-float(ref[key]))<(1.e-9 if key in ("lower","upper") else 1.e-5)
    assert all(r["step"]<0 for r in joint if r["x"]==2.75)
    return checks


def report(run,path,out):
    history,traces,points = scan(run,path)
    events = list(passages(points))
    out.mkdir(exist_ok=True,parents=True)
    for name,data in (("history",history),("traces",traces),("observations",points),("passage",events)):
        save(out/(name+".csv"),data)
    for r in events:
        if r["event"]=="joint":
            print(r["side"],r["x"],r["interpolated"],r["lower"],r["upper"],r["final_slip"])
    if abs(history[-1]["us"]-44)<1.e-9:
        save(out/"growth.csv",compare(run,traces,events))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",choices=cases)
    parser.add_argument("folder",type=Path)
    parser.add_argument("destination",type=Path)
    args = parser.parse_args()
    report(args.run,args.folder,args.destination)
