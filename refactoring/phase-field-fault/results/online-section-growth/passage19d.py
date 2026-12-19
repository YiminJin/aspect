"""Time of first capacity, later passage, physical exits and shear activity."""
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np
from sections19d import G, inputs, prior, here
from auditor19d import expanded, FullSearch
from material19d import restore
from chart import ell, table, save, magnitude, peak
from sections19 import station, connected, panels
from fronts import horizontal, passages
from compact19c import read, clocks
from localize import Samples


class History:
    """Read-only embedding of published compact stations for the 19C observers."""

    def __init__(self,root,tag):
        self.path = root/tag
        self.spec = inputs("3_f_0_split" if tag=="flat" else "3_p_0",2 if tag=="plus" else 0)
        self.tag = f"3_p_0@+{self.spec.dose_MPa}"
        self.solver = FullSearch(self.spec).solver
        self.o = self.solver.o
        self.files = [self.path/"start.npz",*sorted(self.path.glob("step*.npz"))]
        self.start = self.end(0)
        self.times = [float(self.start.time*1.e6)]+[float(r["us"]) for r in table(self.path/"history.csv")]

    def pair(self,i):
        a = restore(self.files[i],self.spec,self.o)
        return expanded(self.o,a.mid,a.labels),expanded(self.o,a.end,a.labels)

    def end(self,i):
        return self.pair(i)[1]

    def sample(self,us):
        i = np.argmin(abs(np.array(self.times)-us))
        assert abs(self.times[i]-us)<1.e-9
        return self.end(i)


def station_record(h,s,j):
    o = h.o
    phase = (o.N@s.d)[j::o.ns]
    H = magnitude*phase*(1+phase)/(1-phase)**2
    capacity = o.weights[:,j]@(H/(1+H)*o.R[j::o.ns])/G
    assert (capacity>0)==np.isfinite(s.birth[j])
    return dict(label=j,xi=o.x.x[j]/ell,us=s.time*1.e6,birth=s.birth[j]*1.e6,C=capacity,
                peak_d=max(phase),age=s.theta[j],f_Pa=s.f[j],slip_um=s.slip[j]*1.e6,
                travel_um=s.travel[j]*1.e6,variation_um=o.weights[:,j]@s.local[j::o.ns]*1.e6)


def formation(h,tag,results):
    o = h.o
    geometry = table(h.path/"geometry.csv")
    attempts = table(h.path/"attempts.csv")
    screens = table(h.path/"screen.csv")
    finish = h.end(-1)
    for r in table(h.path/"events.csv"):
        col,i = int(r["column"]),int(r["step"])
        ids = np.flatnonzero(o.x.cell==col)
        side = int(np.sign(o.x.x[ids[0]]))
        markers = [ids[::side][0]]
        if len(ids)==16:
            markers.append(ids[::side][8])
        markers.extend(j for j in (station(o,side,x) for x in (2.25,2.5)) if j in ids)
        low = h.end(i)
        mid,end = h.pair(i+1)
        events = [e for e in geometry if int(e["column"])==col]
        def instant(e):
            return float(attempts[int(e["attempt"])-1]["old"])*1.e6 if int(e["attempt"]) else h.times[0]
        allocated = next(e for e in events if e["event"] in ("provisional","expand"))
        neighbor = next(e for e in events if e["event"]=="provisional")
        queried = next(e for e in screens if str(col) in e["columns"].split())
        assert not np.any(low.theta[ids]) and np.all(mid.birth[ids]==low.time)
        assert np.all(mid.theta[ids]>0) and np.all(end.birth[ids]==low.time)
        assert np.all(finish.birth[ids]==low.time)
        assert int(next(e["attempt"] for e in events if e["event"]=="activate"))==int(r["attempt"])+1
        for j in sorted(set(markers)):
            for stamp,s in (("low",low),("first_mid",mid),("first_end",end),("finish",finish)):
                record = station_record(h,s,j)
                results["formation"].append(dict(tag=tag,side=side,step=i,column=col,count=len(ids),
                    row=r["row"],stage=stamp,allocated=instant(allocated),reason=allocated["event"],
                    neighbor=instant(neighbor),query_attempt=queried["attempt"],query_us=queried["us"],
                    high_us=float(r["hi"])*1.e6,low_margin=r["low"],high_margin=r["high"],**record))
        if tag=="flat":
            assert peak(finish.slip[ids])*1.e6>.01


def observe(h,tag,archive,results):
    o = h.o
    sides = (-1,1)
    pieces = {side:list(panels(o,side)) for side in sides}
    history = defaultdict(list)
    states = {28:h.start}
    samples = Samples(h,16)
    baseline = {k:[r for r in rows if r["name"]==h.tag] for k,rows in archive.items()}
    for i,us in enumerate(h.times):
        mid,s = h.pair(i)
        if i:
            samples.advance(mid,s)
        if any(abs(us-t)<1.e-9 for t in (32,34,36,38,40)):
            states[round(us)] = s
        for side in sides:
            front = connected(o,s.d,side,.020,pieces[side])
            row = dict(us=us,s020=front)
            for x in (2.25,2.50):
                j = station(o,side,x)
                row[x] = [v[j]*1.e6 for v in (s.slip,s.travel)]
                row[x].extend(np.interp(side*x,o.x.x/ell,np.asarray(v,float))*1.e6
                              for v in (s.slip,s.travel))
            history[side].append(row)
            if abs(us-round(us))<1.e-9 and round(us) in states:
                ref, = [r for r in baseline["trace"] if int(r["side"])==side and int(r["step"])==i]
                assert abs(float(ref["us"])-us)<1.e-9 and abs(front-float(ref["s020"]))<1.e-10
            results["front"].append(dict(tag=tag,side=side,step=i,us=us,s020=front,
                        slip_um=row[2.25][0],travel_um=row[2.25][1]))
    finish = s
    for side in sides:
        for r in passages(h,side,history[side]):
            a, = [q for q in baseline["joint"] if int(q["side"])==side and float(q["x"])==r["x"]
                  and int(q["interpolated"])==r["interpolated"]]
            if r["x"]==2.25:
                assert r["passed"] and r["birth"]<28
                for k in ("lower","upper","birth","s020","slip_um","travel_um"):
                    assert abs(r[k]-float(a[k]))<1.e-9
            else:
                assert not r["passed"] and float(a["lower"])>=40
            results["joint"].append(dict(tag=tag,side=side,**r))
            if not r["interpolated"]:
                for us in sorted(set([28,r["lower"],r["upper"] if r["passed"] else 40,40])):
                    j = station(o,side,r["x"])
                    s = h.sample(us)
                    front = connected(o,s.d,side,.020,pieces[side])
                    results["stations"].append(dict(tag=tag,side=side,x=r["x"],s020=front,
                                                    **station_record(h,s,j)))
        for r in horizontal(h,side,states):
            if r["height"]!=.30 or r["level"]!=.020:
                continue
            a, = [q for q in baseline["horizontal"] if int(q["side"])==side and int(q["us"])==r["us"]
                  and float(q["height"])==r["height"] and float(q["level"])==r["level"]]
            errors = {k:abs(float(a[k])-r[k]) for k in ("B","F","upper","lower")}
            assert r["supported"] and max(errors.values())<.005
            results["exits"].append(dict(tag=tag,side=side,us=r["us"],B=r["B"],F=r["F"],
                                    upper=r["upper"],lower=r["lower"],maximum_mm=max(errors.values())))
    for r in clocks(h):
        a, = [q for q in baseline["clocks"] if int(q["us"])==r["us"] and int(q["side"])==r["side"]
              and q["clock"]==r["clock"]]
        for k in ("labels","peak_d","motion_mm2","motion_y_mm","absolute_mm2","slip_mm2"):
            assert abs(float(a[k])-r[k])<1.e-10
        results["clocks"].append(r)
    front = {(side,40):history[side][-1]["s020"] for side in sides}
    for kind,r in samples.observe(finish,40,front):
        if kind!="band" or r["field"] not in ("A","cumulative","step"):
            continue
        keys = ("measure","field","domain","side")
        a, = [q for q in baseline["band"] if int(q["us"])==40 and all(q[k]==str(r[k]) for k in keys)]
        error = abs(r["y_mm"]-float(a["y_mm"]))
        delta = abs(r["amount_mm2"]-float(a["amount_mm2"]))
        assert error<.005 and delta<1.e-10
        results["active"].append(dict(tag=tag,**r,error_mm=error,error_mm2=delta))


if __name__=="__main__":
    results = defaultdict(list)
    archive = {k:read(prior/"data",k) for k in ("joint","trace","horizontal","clocks","band")}
    for tag in ("rise","neutral","plus","flat"):
        h = History(Path(sys.argv[1]),tag)
        formation(h,tag,results)
        if tag in ("neutral","plus"):
            observe(h,tag,archive,results)
        print(tag,{k:len(v) for k,v in results.items()},flush=True)
    for k,rows in results.items():
        save(here/"data"/(k+".csv"),rows)
