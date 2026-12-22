"""Resolve eligibility, growth, section motion and integrated dissipation on their own clocks."""
import argparse
from pathlib import Path

import numpy as np

from hold_fe import root, read, wide, write
from trajectory import analyze
from front import entrance, outside, levels, first_below, marker_stencil, marker_phase
from measures import Origins, samples, marks
from paths import archive, blocks, describe, families


def incident(field, grid, side):
    """All incident DG values, including the four corner traces at a grid vertex."""
    nx = grid.nx
    d = field.reshape(-1,nx,3,3)
    if side<0:
        d = d[::-1,::-1,::-1,::-1]
    faces = {}
    for position in marks:
        tag = str(round(100*position))
        values = [np.sum(d[j,i]*w) for j,i,w in marker_stencil(nx,position)]
        for k,value in enumerate(values):
            faces["d"+tag+"_"+str(k)] = value
        assert abs(min(values)-marker_phase(field,nx,side,position))<1.e-14
    # x=0, transverse coordinate increasing outwards. Label by the physical x side.
    cy,cx = d.shape[0]//2,nx//2
    for label,columns in (("plus" if side==1 else "minus",d[cy:,cx,:,0]),
                          ("minus" if side==1 else "plus",d[cy:,cx-1,:,2])):
        for level in levels:
            for j,(a,b,c) in enumerate(np.asarray(columns,float)):
                if min(a,b,c)>=level:
                    continue
                t = first_below(np.array([a,2*(b-a),a-2*b+c]),level)
                if t is not None:
                    break
            else:
                raise AssertionError("Unbounded transverse component")
            faces[label+str(round(level*1.e4))] = (j+t)*.75/nx
    return faces


def grants(paths, origin):
    """Measure each grant on each side, checking actual section identities at birth."""
    events = {}
    for folder in paths:
        if (folder/"events.csv").exists():
            for event in read(folder/"events.csv"):
                time = float(event["low"])
                assert time not in events
                events[time] = event
    rows = []
    grid = origin.grid
    cell_width = .75/grid.nx
    with np.load(paths[-1]/"end.npz") as last:
        born = last["ebirth"]
        pending = last["pending"]
        assert np.array_equal(born[origin.end["theta"]>0],
                              origin.end["birth"][origin.end["theta"]>0])
        final = float(last["etime"])
    live = origin.end["theta"]>0
    for time,event in sorted(events.items()):
        keys = np.fromstring(event["keys"],dtype=int,sep=" ")
        assert not np.any(live[keys])
        assert np.array_equal(keys,np.flatnonzero(born==time) if time<final else pending)
        live[keys] = time<final
        for side in (-1,1):
            selected = keys[grid.x[keys]*side>0]
            length = np.sum(grid.ds[selected])
            rows.append(dict(time=time,side=side,high=event["high"],proposal=event["proposal"],
                             count=len(selected),length=length,cells=length/cell_width,
                             first=np.min(abs(grid.s[selected]),initial=np.inf),
                             last=np.max(abs(grid.s[selected]),initial=0.),
                             total=grid.ds@(live & (grid.x*side>0)),ties=event["ties"],
                             consumed=int(time<final),keys=" ".join(map(str,selected))))
    assert np.array_equal(live,np.isfinite(born))
    assert np.max(abs(grid.x[live]))<outside
    return rows


def histories(paths, grid, output):
    curves = {(float(r["time"]),int(r["side"])):r for r in read(output/"curve.csv.gz")}
    motion,faces = [],[]
    for folder in paths:
        records = read(folder/"stages.csv.gz")
        for rec,s in zip(records,samples(folder,grid),strict=True):
            t,k = s["time"],s["stage"]
            dt = float(rec["dt"])
            rate = abs(s["V"])
            full = rate.argmax()
            assert np.isclose(rate[full],wide(rec["max_rate"]),rtol=1.e-15,atol=0)
            loss = wide(rec["friction"])+wide(rec["radiation"])
            for side in (-1,1):
                ids = grid.sides[side]
                bend = ids[(abs(grid.x[ids])>entrance)&(abs(grid.x[ids])<outside)]
                key = bend[np.argmax(rate[bend])]
                row = curves[t,side]
                traces = incident(s["d"],grid,side)
                for level in levels:
                    tag = str(round(level*1.e4))
                    width = min(traces["minus"+tag],traces["plus"+tag])
                    assert abs(float(row["r"+tag])-width)<2.e-12
                faces.append(dict(time=t,stage=k,side=side,**traces))
                motion.append(dict(time=t,stage=k,side=side,dt=dt,peak=rate[full],
                                   peak_key=full,peak_s=grid.s[full],bend=rate[key],
                                   bend_key=key,bend_s=grid.s[key],x20=row["x200"],s20=row["s200"],
                                   radius=row["r200"],live=grid.ds[ids]@(s["theta"][ids]>0),
                                   step_loss=loss if k else "",mean_power=loss/dt if k else ""))
    write(output/"signals.csv.gz",motion)
    write(output/"faces.csv.gz",faces)
    return motion


def run(name, end, location, output):
    base,paths = blocks(name,end,location)
    output.mkdir(parents=True,exist_ok=True)
    write(output/"blocks.csv",[dict(block=describe(p,location)) for p in paths])
    origin = Origins(archive,base)
    grid = origin.grid
    write(output/"weights.csv.gz",[dict(key=j,x=x,s=s,ds=ds,seed=int(seed),at_stop=int(age>0))
                                   for j,(x,s,ds,seed,age) in enumerate(zip(grid.x,grid.s,grid.ds,
                                                                         origin.seed,origin.end["theta"]))])
    events = grants(paths,origin)
    write(output/"formations.csv",events)
    analyze(archive,base,name,paths,output)
    signals = histories(paths,grid,output)
    assert abs(sum(r["step_loss"] for r in signals if r["side"]==1 and r["stage"])-
               sum(wide(read(output/"work.csv")[-1][k]) for k in ("friction","radiation")))<1.e-10
    print("Largest grants by physical weight (us,mm,cell widths)",name,
          [(round(r["time"]*1.e6,6),round(float(r["length"])*1000,5),round(float(r["cells"]),4))
           for r in sorted(events,key=lambda x:x["length"],reverse=True) if r["side"]==1][:6],flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names",choices=families,nargs="+")
    p.add_argument("--through",type=int)
    p.add_argument("--data",type=Path,default=root)
    p.add_argument("--output",type=Path,default=root/"measure")
    a = p.parse_args()
    for name in a.names:
        run(name,a.through,a.data.resolve(),a.output/name)
