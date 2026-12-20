"""Resolve an unflagged release of existing material before the first grant."""
import sys
import numpy as np

from timing_audit import Observer, audit
from probes import Probes
from trajectories import track, file, arrivals, write
from incoming_ramp import final, refine
from experiment import Run, restore
from stages import ActivationPlane, partition, peak

coefficients = [2746,2755,5020,5029]


def interval():
    """One common window from the observed range of disagreeing pairs."""
    observed = []
    for name in arrivals:
        a = track(name)
        for j in range(1,a.first//2+1):
            with np.load(file(name,j)) as s:
                if min(s["ed"][coefficients])>0:
                    observed.append(j)
                    break
    assert len(observed)==len(arrivals)
    return min(observed)-1,max(observed)


def rerun(o):
    left,right = interval()
    name = "r8_early"
    study = Run(o,name,final("r8"),4)
    times = [study.old.time,*partition("u64",study.old.time)]
    fine = list(refine(times[left],times[right],64,.37))
    study.integrate(times[1:left+1]+fine+times[right+1:])
    audit(Observer(o),name)


def local(p,name):
    a = track(name)
    left,right = interval()
    t = a.t[1::2]
    previous = restore(file(name,left-1),p.o)
    start = t[left-2]
    for end in [start+(t[left-1]-start)/2,t[left-1]]:
        previous = p.test(name,left-1,previous,end,"earlier")
    samples = []
    for end in list(refine(t[left-1],t[right-1],32))+[t[right]]:
        before = previous[0][1]
        previous = p.test(name,left,previous,end,"refine")
        for s,r in zip(previous[0][:2],previous[0][2:]):
            assert (s.theta>0).sum()==64
            for j in coefficients:
                samples.append(dict(run=name,time=s.time,start=before.time,row=j,move=int(s.d[j]>before.d[j]),
                                    d=s.d[j],increment=s.d[j]-before.d[j],reaction=r[j]/p.o.mass[j]))
            before = s
    end = previous[0][1]
    old = restore(file(name,right+1),p.o)[0][1]
    assert old.time==end.time
    for j in coefficients:
        c = [r for r in samples if r["row"]==j]
        assert not c[0]["move"] and c[-1]["move"] and np.sum(np.diff([r["move"] for r in c])!=0)==1
        z = next(r for r in c if r["move"])
        yield dict(run=name,row=j,start=z["start"],end=z["time"],first=z["increment"],time=end.time,
                   phase=peak(old.d-end.d),rate=peak(old.V-end.V),f=peak(old.f-end.f),
                   age=peak(old.theta-end.theta),slip=peak(old.slip-end.slip))
    write("precursor_"+name,samples)


if __name__=="__main__":
    label,*names = sys.argv[1:]
    if label=="continue":
        rerun(ActivationPlane())
    else:
        test = Probes(label)
        write(label,(r for name in names for r in local(test,name)))
        test.finish()
