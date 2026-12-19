"""Certify paths, audit accepted rows, retain stops and numerical work."""
from pathlib import Path
import sys
import numpy as np
from history19c import History
from parents import digest, masks
from balance19c import recover
from chart import G, loading, peak, save, table
from summary19 import chain, cost
from walls import location, inspect

bounds = dict(momentum=1.e-13,divergence=1.e-13,gauge_Pa=1.e-5,ratio=1.,
              projection=5.e-10,inventory=1.e-15,age=1.e-13,travel=1.e-15,
              local=1.e-15,slip_error=1.e-15,law_Pa=1.e-4,weak=1.,
              identity=1.e-9,wall_error=1.e-9)


def lines(h,i):
    o,s = h.o,h.end(i)
    fields = recover(h.solver,s)
    H,F,A,Z,tau = [fields[k] for k in ("H","F","A","Z","tau")]
    J = o.metric.J
    R = s.f[o.station]/J**2
    dz = np.repeat(o.y.w,o.ns)*o.metric.g*o.metric.yr
    def line(v):
        return np.sum((v*dz).reshape(-1,o.ns),axis=0)
    shear = G*.5*(A*A-2*Z*A)
    storage = H*tau*tau/(2*G)
    condensed = F/(2*G)*(R**2-(G*Z)**2)
    inventory = peak(line(A/J)-s.slip)
    spring = abs(o.ds@line(J*storage)-fields["spring"])
    energy = peak(line(J*(shear+storage-condensed)))
    work = peak(line(J*R*A)-s.f*s.slip)
    assert inventory<1.e-15 and max(spring,energy,work)<1.e-9
    assert peak(o.integral(A)-s.slip)<1.e-15
    return dict(name=h.tag,time_us=h.times[i],inventory=inventory,spring=spring,
                energy=energy,work=work,cancellation=peak(line(abs(A)/J)-abs(s.slip)),
                clocked=np.count_nonzero(s.theta),peak_Pa=peak(fields["T"]))


def path_record(h,until):
    f = h.folder
    stop = (f/"failed.npz").exists()
    assert until in (40,44) and h.times[-1]<=until+1.e-9
    assert stop==(h.times[-1]<until-1.e-9)
    assert len(h.rows)==2*(len(h.paths)-1)
    assert all(p==f/f"step{i:04d}.npz" for i,p in enumerate(h.paths) if i)
    failure = [f/"failed_parent.npz",f/"failed.npz"] if stop else []
    if stop:
        failed = list(inspect(h))
        assert failed[0]["exterior"]>0 and min(r["exterior"] for r in failed[1:])<=0
        save(h.root/"data"/f"stop-{h.tag}.csv",failed)
    def group(pattern):
        return chain(sorted(f.glob(pattern)))
    return dict(name=h.tag,steps=len(h.paths)-1,accepted_us=h.times[-1],stop=int(stop),
                parent=h.spec.source_sha256,manifest=digest(h.manifest),initial=digest(h.paths[0]),
                native=chain(h.paths[1:]),audit=digest(f/"audit.csv"),brackets=group("high*.npz"),
                unconverged=group("unconverged*.npz"),splits=group("split*.npz"),
                rejected=chain(failure) if stop else "")


def gates(h):
    rows = h.rows
    values = {k:max(float(r[k]) for r in rows) for k in bounds}
    assert all(0<=values[k]<limit for k,limit in bounds.items())
    for k in ("min_C","wall_margin","dt","untouched"):
        values[k] = min(float(r[k]) for r in rows)
    for k in ("ratio_age","error_S","error_P","gap_S","gap_P","counterflow"):
        values[k] = max(float(r[k]) for r in rows)
    assert values["ratio_age"]<=.43 and min(values["min_C"],values["wall_margin"],values["dt"])>0
    assert max(values["error_S"],values["error_P"])*1.e6/G<1.e-9
    for k in ("work_S","work_P","friction","radiation","defect"):
        values[k] = sum(float(r[k]) for r in rows[1::2])
    assert values["work_S"]==0 and (not h.dose or values["work_P"]!=0)
    critical = min(rows,key=lambda r:float(r["wall_margin"]))
    previous = h.start
    for i,p in enumerate(h.paths[1:],1):
        mid,end = h.read(i)
        masks(p,previous,mid,end)
        assert np.all(previous.d<=mid.d) and np.all(mid.d<=end.d)
        assert np.array_equal(previous.birth[previous.theta>0],end.birth[previous.theta>0])
        assert np.array_equal(mid.birth,end.birth)
        assert np.all(mid.birth[(mid.theta>0)&(previous.theta==0)]==previous.time)
        a,b = rows[2*i-2:2*i]
        for r,s in ((a,mid),(b,end)):
            assert abs(s.time-float(r["time"]))<1.e-16 and int(r["step"])==i
            assert abs(float(r["P"])-h.spec.amplitude(s.time))<1.e-6
            assert int(r["components"])==1
        with np.load(p) as snap:
            assert str(snap["case"])==h.spec.identity
            assert np.all(np.diff([end.time,*snap["queue"]])>0)
        previous = end
    state,release,queue = loading.restore(h.spec,h.paths[-1])
    if h.times[-1]>44-1.e-9:
        assert not queue and not release.any()
    else:
        assert queue
    return dict(name=h.tag,**values,time_us=float(critical["time"])*1.e6,
                **location(h.o,int(critical["wall_row"])))


def statistics(h):
    result = cost(h.folder)
    records = table(h.folder/"cost.csv")
    runs = list({r["from_step"]:r for r in records}.values())
    result["weak_pivots"] = sum(int(r["weak_pivots"]) for r in runs)
    for k in ("rcond","min_pivot"):
        result[k] = min(float(r[k]) for r in runs)
    assert (not h.dose or not result["reduced"]) and result["rcond"]>0
    return result


def verify(root,tag,until=44):
    name,dose = tag.split("@")
    h = History(root,name,int(dose),neutral=False)
    native = path_record(h,until)
    data = root/"data"
    save(data/f"native-{h.tag}.csv",[native])
    save(data/f"gates-{h.tag}.csv",[gates(h)])
    save(data/f"cpu-{h.tag}.csv",[statistics(h)])
    save(data/f"lines-{h.tag}.csv",[lines(h,h.index(t)) for t in (28,32,34,36,38,40,42,44)
                                   if t<=h.times[-1]+1.e-9])
    print(h.tag,native["accepted_us"],native["stop"],flush=True)


if __name__=="__main__":
    root = Path(sys.argv[1])
    for tag in sys.argv[2:]:
        verify(root,tag)
