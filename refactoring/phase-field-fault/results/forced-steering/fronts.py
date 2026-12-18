"""Tip-specific growth, passage brackets and registrations, with up positive."""
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np
from history19c import History
from flanks import Horizontal
from contours import Vertical, locations, extremum
from chart import ell, save
from sections19 import station, panels, axial
from observe19 import component

times = (28,32,34,36,38,40,42,44)


def scan(h):
    """Use the actual accepted times for both joint tests and both registrations."""
    o = h.o
    pieces = {side:list(panels(o,side)) for side in (-1,1)}
    cuts = {side:[Horizontal(o,side,t) for t in (.3,-.3)] for side in pieces}
    timeline = defaultdict(list)
    for i,(us,d,slip,travel) in enumerate(h.chain()):
        for side in pieces:
            upper,lower = [q.measure(d,verify=False)["exit_mm"] for q in cuts[side]]
            row = dict(step=i,us=us,core=1.e6*slip[station(o,side,0.)],
                       F=(upper-lower)/2,r=(upper+lower)/(2000*ell),
                       **axial(o,d,side,pieces[side]))
            for x in (2.25,2.50):
                j = station(o,side,x)
                row[x] = (slip[j]*1.e6,travel[j]*1.e6,
                          np.interp(side*x,o.x.x/ell,np.asarray(slip,float))*1.e6,
                          np.interp(side*x,o.x.x/ell,np.asarray(travel,float))*1.e6)
            timeline[side].append(row)
    return timeline


def passages(h,side,rows):
    end = h.end(-1)
    for x,target in ((2.25,40),(2.5,44)):
        j = station(h.o,side,x)
        for index in (0,2):
            joint = [r["s020"]>=x and r[x][index]>=.01 and r[x][index+1]>=1. for r in rows]
            assert not joint[0]
            i = joint.index(True) if any(joint) else None
            if i:
                assert all(joint[i:])
            s = rows[i] if i else rows[-1]
            yield dict(x=x,interpolated=int(index>0),xi=h.o.x.x[j]/ell,
                       birth=end.birth[j]*1.e6,lower=rows[i-1 if i else -1]["us"],
                       upper=s["us"] if i else np.nan,passed=int(bool(i) and s["us"]<=target+1.e-9),
                       s020=s["s020"],slip_um=s[x][index],travel_um=s[x][index+1],
                       final_slip=rows[-1][x][index],final_travel=rows[-1][x][index+1])


def register(h,side,rows):
    lines = [Horizontal(h.o,side,t) for t in (.3,-.3)]
    for field,target in (("r",2.30),("core",70)):
        ids = [i for i,s in enumerate(rows) if s[field]>=target]
        if not ids:
            yield dict(tag=field,lower=rows[-1]["us"],upper=np.nan,us=np.nan,
                       F=np.nan,B=np.nan,r=np.nan,core=np.nan,error=np.nan)
            continue
        i = ids[0]
        assert i>0
        a,b = rows[i-1],rows[i]
        fraction = (target-a[field])/(b[field]-a[field])
        def interp(k):
            return a[k]+fraction*(b[k]-a[k])
        d = h.end(i-1).d*(1-fraction)+h.end(i).d*fraction
        high,low = [line.measure(d) for line in lines]
        F = (high["exit_mm"]-low["exit_mm"])/2
        assert not high["ambiguous"] and not low["ambiguous"]
        yield dict(tag=field,lower=a["us"],upper=b["us"],us=interp("us"),F=interp("F"),
                   B=interp("F")-rows[0]["F"],r=interp("r"),core=interp("core"),
                   error=max(abs(interp("F")-F),abs(b["F"]-a["F"])))


def growth(h,side,rows,cartesian):
    for key in ("020","002"):
        first,last = rows[0],rows[h.index(40)]
        across = last["r"+key]-first["r"+key]
        for kind in ("trace","arc","xy8","xy16"):
            if kind.startswith("xy"):
                n = int(kind[2:])
                x,y,c = cartesian[28,n][side,key]
                X,Y,C = cartesian[40,n][side,key]
                along,trans = X-x,Y-y
            else:
                x,X = first["s"+key],last["s"+key]
                if kind=="arc":
                    x,X = [h.o.chart.arc(t*ell)/ell for t in (x,X)]
                along,trans = X-x,across
                c = C = 0
            yield dict(level=key,mode=kind,along=along,across=trans,excess=along-trans,
                       components28=c,components40=C)


def horizontal(h,side,states):
    for height in (.30,.20,.40):
        lines = [Horizontal(h.o,side,t) for t in (height,-height)]
        for level in (.020,.010,.040,.002):
            for us,s in states.items():
                hi,lo = [line.measure(s.d,level) for line in lines]
                F = (hi["exit_mm"]-lo["exit_mm"])/2
                ok = int(np.isfinite(F) and not hi["ambiguous"] and not lo["ambiguous"])
                error = (hi["error_mm"]+lo["error_mm"])/2+1.e-8
                if us==28:
                    high,low,offset,valid,start = hi["exit_mm"],lo["exit_mm"],F,ok,error
                yield dict(us=us,height=height,level=level,upper=hi["exit_mm"],lower=lo["exit_mm"],
                           F=F,B=F-offset,up=hi["exit_mm"]-high,down=lo["exit_mm"]-low,
                           err_F=error,err_B=error+start,supported=ok*valid,
                           **{label+"_"+k:v for label,record in (("u",hi),("l",lo))
                              for k,v in record.items() if k!="exit_mm"})


def analyze(h):
    timeline = scan(h)
    states = {us:h.sample(us) for us in times if us<=h.times[-1]+1.e-9}
    o = h.o
    cartesian = {(us,n):component(o,states[us].d,n) for us in (28,40) for n in (8,16)}
    results = defaultdict(list)
    for side,rows in timeline.items():
        def record(name,row):
            results[name].append(dict(name=h.tag,side=side,**row))

        for series,source in (("joint",passages(h,side,rows)),("aligned",register(h,side,rows)),
                              ("growth",growth(h,side,rows,cartesian)),("horizontal",horizontal(h,side,states))):
            for row in source:
                record(series,row)
        vertical = {x:Vertical(o,side*x*ell) for x in locations}
        for us,s in states.items():
            profile = {}
            for x,line in vertical.items():
                profile[x],traces = line.measure(np.asarray(s.d,float).reshape(o.shape))
                for t in traces:
                    record("vertical",dict(us=us,x=x,**t))
            for x in (2.25,2.40):
                a,b = profile[2.],profile[x]
                delta = b["center"]-a["center"]
                record("secant",dict(us=us,x=x,delta=delta,error=a["error"]+b["error"]+2.e-4,
                       angle_deg=np.degrees(np.arctan(delta/(1000*ell*(x-2.)))),
                       supported=a["supported"]*b["supported"]))
            if us in (28,40,44):
                record("apex",dict(us=us,**extremum(o,s.d,side)))
            record("trace",dict(us=us,**{k:v for k,v in rows[h.index(us)].items()
                                          if k not in (2.25,2.50,"us")}))
    for k,rows in results.items():
        save(h.root/"data"/f"{k}-{h.tag}.csv",rows)
    for row in results["horizontal"]:
        if row["us"]==40 and row["height"]==.3 and row["level"]==.02:
            print(h.tag,row["side"],row["F"],row["B"],flush=True)


if __name__=="__main__":
    analyze(History(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3])))
