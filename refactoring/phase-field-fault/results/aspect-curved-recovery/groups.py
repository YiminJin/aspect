"""Test whether a permission coincides with peaks, contour steps or sustained slip."""
import argparse
from pathlib import Path

import numpy as np

from hold_fe import read, root, trace, wide, write
from paths import blocks, families, archive
from rates import values
from measures import Origins


def extrema(t,y):
    """Times of strict peaks in a sampled signal. Retain the sign around each grant."""
    return t[1:-1][(np.diff(y)[:-1]>0)&(np.diff(y)[1:]<0)]


def signatures(t,y,event,quantity):
    i = int(np.argmin(abs(t-event)))
    maxima = extrema(t,y)
    selected = np.flatnonzero(abs(t-event)<=.25e-6)
    j = selected[np.argmax(y[selected])] if selected.size else i
    data = dict(at=y[i],time=t[i],previous=y[i-1] if i else "",next=y[i+1] if i+1<len(t) else "",
                peak=int(0<i<len(t)-1 and y[i-1]<y[i]>y[i+1]),count=sum(abs(maxima-event)<=.25e-6),
                nearest=min(abs(maxima-event),default=""),local_max=y[j],local_time=t[j])
    return {quantity+"_"+k:v for k,v in data.items()}


def motion(first, ids, ds, stages):
    """Follow the very sections whose first eligibility was recorded at this grant."""
    result = {}
    for horizon,key in ((.25e-6,"quarter"),(1.e-6,"one"),(2.e-6,"two"),(np.inf,"final")):
        selected = [s for s in stages if first<s["time"]<=first+horizon and s["stage"]]
        if len(selected)==0:
            continue
        s = selected[-1]
        assert np.all(s["birth"][ids]==first)
        result[key+"_time"] = s["time"]
        result[key+"_complete"] = int(key=="final" or stages[-1]["time"]>=first+horizon)
        result[key+"_max_travel"] = max(s["travel"][ids],default=0.)
        result[key+"_max_speed"] = max((max(abs(q["V"][ids]),default=0.) for q in selected),default=0.)
        for label,level in (("nm10",1.e-8),("nm100",1.e-7),("um1",1.e-6)):
            result[key+"_"+label] = ds[ids]@(s["travel"][ids]>=level)
        for label in ("friction","radiation","travel","slip"):
            result[key+"_"+label] = ds[ids]@s[label][ids]
    return result


def series(folder,name,side,grid):
    """Power belongs to a full step. Put its time at the centre of the interval."""
    def filtered(file):
        return [r for r in read(folder/file) if int(r["side"])==side]
    events = filtered("formations.csv")
    samples = filtered("signals.csv.gz")
    endpoints = [r for r in samples if int(r["stage"])]
    def array(key,rows=samples):
        return np.array([float(r[key]) for r in rows])
    times = array("time")
    end = array("time",endpoints)
    power = array("mean_power",endpoints)
    middle = end-array("dt",endpoints)/2
    peak,bend = array("peak"),array("bend")
    contour = array("s20",endpoints)
    cell_width = .75/grid.nx
    local = filtered("markers.csv.gz")
    stations = {}
    for r in local:
        if int(r["linear"]) and int(r["stage"]):
            stations.setdefault(float(r["x_over_ell"]),[]).append(r)
    weights = sorted((float(e["length"]) for e in events),reverse=True)
    for index,event in enumerate(events,1):
        time = float(event["time"])
        j = np.flatnonzero(end==time)
        assert len(j)==1
        j = j[0]
        row = dict(name=name,side=side,index=index,time=time,length=event["length"],cells=event["cells"],
                   count=event["count"],rank=weights.index(float(event["length"]))+1,
                   first_s=event["first"],last_s=event["last"],s20=contour[j],
                   front_step=contour[j]-contour[j-1] if j else "",
                   step_cells=(contour[j]-contour[j-1])/cell_width if j else "",
                   following=contour[j+1]-contour[j] if j+1<len(end) else "")
        row.update(signatures(times,peak,time,"specimen"))
        row.update(signatures(times,bend,time,"bend"))
        row.update(signatures(middle,power,time,"power"))
        for position,records in stations.items():
            tag = "m"+str(round(position*100))
            v = abs(array("V",records))
            t = array("time",records)
            assert np.array_equal(t[1:],end)
            row.update(signatures(t,v,time,tag))
            travel = array("fresh_travel",records)
            for k,duration in (("before",-1.e-6),("after",1.e-6)):
                match = np.argmin(abs(t-time-duration))
                row[tag+"_"+k+"_time"] = t[match]
                row[tag+"_"+k] = abs(travel[match]-travel[j+1])
        yield row,np.fromstring(event["keys"],dtype=int,sep=" ")


def report(name,measure,location,upto):
    base,paths = blocks(name,upto,location)
    origin = Origins(archive,base)
    # Keep only endpoints needed for station motion. There are no padded times.
    stages = [{k:q[k] for k in ("time","stage","birth","travel","slip","V","friction","radiation")}
              for path in paths for q in values(path) if q["stage"]]
    rows = []
    for side in (-1,1):
        for row,ids in series(measure/name,name,side,origin.grid):
            row.update(motion(row["time"],ids,origin.grid.ds,stages))
            rows.append(row)
            if side==1 and row["rank"]<=6:
                print(name,round(row["time"]*1.e6,6),round(1000*float(row["length"]),6),
                      "mm",round(float(row["cells"]),4),"cells",
                      "local peak counts",*[row[k+"_count"] for k in ("specimen","bend","power")],
                      "length reaching 10 nm (m)",row.get("one_nm10"),
                      "within 1 us" if row.get("one_complete") else "right-censored",flush=True)
    write(measure/name/"groups.csv",rows)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names",choices=families,nargs="+")
    p.add_argument("--through",type=int)
    p.add_argument("--data",type=Path,default=root)
    p.add_argument("--measure",type=Path,default=root/"measure")
    a = p.parse_args()
    for name in a.names:
        report(name,a.measure,a.data.resolve(),a.through)
