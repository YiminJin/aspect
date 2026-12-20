"""Retain every physical knot of the TR loading and save both complete stages."""
import resource
import sys
from time import perf_counter
import numpy as np

from timing_paths import prior, root
from stages import ActivationPlane, Unpredicted, gate, peak, ramp, save, restore, window, table
from experiment import runs, Run, same

knots = [0.,*ramp(),*[t for t in window() if t<=5.71875e-6]]
assert len(knots)==101 and knots[-1]==5.71875e-6


def refine(left,right,n,shift=0.):
    for i in range(0 if shift else 1,n):
        yield float(left+(right-left)*((i+shift)/n))
    yield right


def incoming(o,name,parts,shift=0.):
    """Use the same initial iterate as the original 100-pair TR ramp."""
    folder = runs/name
    folder.mkdir()
    solver = Unpredicted(o)
    old = o.initial_state()
    records = []
    start = perf_counter()
    for index,(left,right) in enumerate(zip(knots,knots[1:]),1):
        assert old.time==left
        for t in refine(left,right,parts(index),shift):
            trial = solver.trial(old,t,[])
            g,e,rg,re = trial
            for s,lower,r in ((g,old,rg),(e,g,re)):
                assert o.violation(s.d,lower.d,r)<1 and gate(o,s.theta>0,r)[0]>0
                assert np.array_equal(np.flatnonzero(s.theta),np.arange(1154,1218))
            step = len(records)+1
            save(folder/f"step{step:04}",trial,np.empty(0,int))
            if name=="r1":
                same(trial,restore(prior/"fe/ramp"/f"step{step:03}.npz",o)[0])
            records.append(dict(run=name,step=step,knot=index,common=int(t==right),time=t,dt=t-old.time,
                                pairs=solver.pairs,corrections=solver.corrections,evaluations=solver.iterations,
                                assembly=solver.assembly,factor=solver.factor,backsolve=solver.backsolve,
                                wall=perf_counter()-start,KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
            old = e
        table(folder/"cost.csv",records)
        print(name,index,step,t,peak(e.V),solver.corrections,round(records[-1]["wall"],2),flush=True)


def final(name):
    return max((runs/name).glob("step*.npz"))


if __name__=="__main__":
    o = ActivationPlane()
    for name in sys.argv[1:]:
        incoming(o,name,lambda i:int(name[1:]))
