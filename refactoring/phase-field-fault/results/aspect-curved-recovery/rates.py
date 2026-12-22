"""Rate, traction and slip errors where the fault actually moves. Keep all prior absolute tests."""
from pathlib import Path
import argparse

import numpy as np

from hold_fe import root, trace, wide, write, peak
from front import entrance, outside
from measures import Origins
from paths import archive, blocks, schedules, describe


def values(path, start=0.):
    """Stream by section key. Include motion masks at every intervening stage."""
    with np.load(path/"start.npz") as initial:
        n = len(initial["ed"])
        ns = len(initial["eV"])
    history = trace(path)
    keys = history["keys"]
    for j,time in enumerate(history["time"]):
        if time<=start:
            continue
        s = dict(time=time,stage=j%2,path=path)
        for field in ("travel","slip","V","theta","C","f","friction","radiation","birth"):
            a = np.zeros(ns,wide)
            if field=="birth":
                a.fill(np.inf)
            a[keys] = history[field][j]
            s[field] = a
        for k,name in enumerate(("moves","damaged","negative","rebuilt_negative","near")):
            s[name] = np.unpackbits(history["masks"][j,k],count=n).astype(bool)
        yield s


def comparisons(first, second, start):
    """Match binary times exactly, including g on one grid and e on the other."""
    def stream(paths):
        for path in paths:
            yield from values(path,start)
    a,b = map(stream,(first,second))
    x,y = next(a,None),next(b,None)
    while x is not None and y is not None:
        if x["time"]==y["time"]:
            yield x,y
            x,y = next(a,None),next(b,None)
        elif x["time"]<y["time"]:
            x = next(a,None)
        else:
            y = next(b,None)


def gaps(x, y, origins):
    grid = origins[0].grid
    assert np.array_equal(grid.x,origins[1].grid.x)
    ds = grid.ds
    dv = abs(x["V"]-y["V"])
    scale = np.maximum(abs(x["V"]),abs(y["V"]))
    relative = np.divide(dv,scale,out=np.zeros_like(scale),where=scale>0)
    df = abs(x["f"]-y["f"])
    c = np.maximum(x["C"],y["C"])
    rel_c = np.divide(abs(x["C"]-y["C"]),c,out=np.zeros_like(c),where=c>0)
    both = (x["theta"]>0)&(y["theta"]>0)
    held = ~x["moves"]&~y["moves"]
    travel = [s["travel"]-o.end["travel"] for s,o in zip((x,y),origins)]
    assert all(min(t)>=0 for t in travel)
    common = np.minimum(*travel)
    losses = [(s["friction"]-o.end["friction"],s["radiation"]-o.end["radiation"])
              for s,o in zip((x,y),origins)]
    hi = int(np.argmax(df))
    record = dict(time=x["time"],left_stage=x["stage"],right_stage=y["stage"],
                  speed=peak(dv),force=peak(df),force_key=hi,force_key_V=scale[hi],
                  force_key_travel=common[hi],force_key_slip_gap=abs(x["slip"][hi]-y["slip"][hi]),
                  force_key_C=c[hi],rate_key=np.argmax(dv),support=np.sum((x["C"]>0)!=(y["C"]>0)),
                  origins=peak((x["birth"][both]-y["birth"][both])),
                  moves=np.sum(x["moves"]!=y["moves"]),positive=np.sum(x["damaged"]!=y["damaged"]),
                  all_held_sign=np.sum(held&(x["negative"]!=y["negative"])),
                  all_rebuilt_sign=np.sum(held&(x["rebuilt_negative"]!=y["rebuilt_negative"])),
                  C_gap=peak(x["C"]-y["C"]),C_relative=peak(rel_c),
                  slip=peak(x["slip"]-y["slip"]),travel=peak(x["travel"]-y["travel"]),
                  fresh_gap=peak(travel[0]-travel[1]),fresh_abs=ds@abs(travel[0]-travel[1]),
                  friction=ds@(losses[0][0]-losses[1][0]),radiation=ds@(losses[0][1]-losses[1][1]))
    bend = (abs(grid.x)>entrance)&(abs(grid.x)<outside)
    # The two straight terminal segments add length but carry no slip here.
    assert not np.any((abs(grid.x)>=outside)&((x["theta"]>0)|(y["theta"]>0)))
    for label,mask in (("all",np.ones(len(ds),bool)),("bend",bend),
                       ("nm10",common>=1.e-8),("um1",common>=1.e-6),
                       ("later",bend&(common>=1.e-8)&(x["birth"]>=8.e-6)&(y["birth"]>=8.e-6))):
        length = ds@mask
        denominator = ds@(scale*mask)
        record[label+"_length"] = length
        if length>0:
            top = int(np.argmax(np.where(mask,relative,-1.)))
            record.update({label+"_max":relative[top],label+"_key":top,label+"_rate":scale[top],
                           label+"_gap":dv[top],label+"_force":max(df[mask]),
                           label+"_relative":ds@(dv*mask)/denominator if denominator>0 else 0.,
                           label+"_mismatch_length":ds@(mask&(dv>=1.e-8)),
                           label+"_C":max(rel_c[mask])})
    for tag,threshold in (("10nm",1.e-8),("100nm",1.e-7),("1um",1.e-6)):
        miss = bend & ((travel[0]>=threshold)!=(travel[1]>=threshold))
        record["delta_"+tag] = ds@miss
        record["keys_"+tag] = " ".join(map(str,np.flatnonzero(miss)))
    return record


def temporal(a, b, location, output, through=None):
    (first,x),(second,y) = [blocks(name,through,location) for name in (a,b)]
    origins = [Origins(archive,base) for base in (first,second)]
    start = 40.e-6 if a in schedules else 8.e-6
    if a in schedules:
        x,y = x[21:],y[21:]
    rows = []
    for l,r in comparisons(x,y,start):
        result = gaps(l,r,origins)
        result.update(left=describe(l["path"],location),right=describe(r["path"],location))
        rows.append(result)
    assert rows
    output.mkdir(parents=True,exist_ok=True)
    write(output/f"{a}-{b}.csv.gz",rows)
    print(a,b,len(rows),rows[-1]["time"],"speed,force,slip,travel,fresh,work",
          *[float(max(abs(r[k]) for r in rows)) for k in
            ("speed","force","slip","travel","fresh_gap","friction","radiation")],flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("matches",nargs="+",help="Two history names separated by a hyphen")
    p.add_argument("--data",type=Path,default=root)
    p.add_argument("--output",type=Path,default=root/"rates")
    p.add_argument("--through",type=int)
    args = p.parse_args()
    for names in args.matches:
        temporal(*names.split("-"),args.data.resolve(),args.output,args.through)
