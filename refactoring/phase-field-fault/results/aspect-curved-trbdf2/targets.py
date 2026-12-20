"""Resolve both sides of measured switches and match entry-stage clocks off the regular grids."""
import sys
import numpy as np

from stages import ActivationPlane, Coupled, root, gamma, keys, restore, peak, table
from experiment import Run, runs, validate
from audit_tr import check_pair, Sensitivity
from check_entry import recover
from clock_errors import read


def targets(name):
    return np.array([r["time"] for r in read(runs/name/"cost.csv")])


def sample_times(name):
    with np.load(runs/name/"start.npz") as z:
        left = float(z["etime"])
    for right in targets(name):
        yield float(left+gamma*(right-left))
        yield right
        left = right


def near_switch(o,case):
    original,shift,ref = ("u","v","free") if case=="edge" else ("e","s","fixed")
    trials = [original+"32-4",shift+"32-4",original+"32-7"]
    changes = [row for name in trials for row in read(runs/name/"changes.csv") if row["depth"]==0]
    lo = min(c["start"] for c in changes)
    hi = max(c["end"] for c in changes)
    anchors = targets(ref)
    previous = np.searchsorted(anchors,lo,side="left")
    study = Run(o,case,runs/ref/f"step{previous:03}.npz",formed=True)
    names = trials+[ref]+[s+n for s in (original,shift) for n in ("16","32","64")]
    observations = sorted(t for name in names for t in sample_times(name) if lo<=t<=hi)
    grid = []
    left = study.old.time
    # Resolve the actual transition times by feeding only sampling
    # clocks. No force, mask, tie, permission or switch is prescribed.
    for right in observations:
        if right-left>4*np.spacing(right):
            grid.extend([left+(right-left)/2,right])
            left = right
    study.integrate(grid)


def at_entry(o,ref,names):
    times = targets(ref)
    sens = Sensitivity(o)
    for name in names:
        events = read(runs/name/"event.csv")
        j = list(targets(name)).index(events[0]["entry"])
        for k in (2*j,2*j+1,2*j+2):
            time = list(sample_times(name))[k]
            i = np.searchsorted(times,time,side="left")
            assert times[i-1]<time<=times[i]
            prior,pending = restore(runs/ref/f"step{i:03}.npz",o)
            solver = Coupled(o)
            solver.incoming_stage = prior[0]
            old = prior[1]
            pair = solver.trial(old,time,pending)
            validate(o,old,pair)
            records = list(check_pair(o,old,pair,recover(o,old)))
            actual = restore(runs/name/f"step{k//2+1:03}.npz",o)[0][k%2]
            s = pair[1]
            assert np.array_equal(actual.theta>0,s.theta>0)
            for result,state,C,D,x in records:
                row = dict(run=name,other=ref,sample=k,clock=time,**result)
                if state is s:
                    row.update(force=peak(actual.f-s.f),speed=peak(actual.V-s.V),
                               new_force=peak((actual.f-s.f)[keys]),new_speed=peak((actual.V-s.V)[keys]),
                               theta=peak(actual.theta-s.theta),distance=peak(actual.travel-s.travel),
                               history=peak(actual.slip-s.slip))
                    sens.evaluate(s,pair[0],x,row)
                yield row


if __name__=="__main__":
    domain = ActivationPlane()
    for case in sys.argv[1:]:
        if case.startswith("free"):
            names = ("u32","u64","v64") if case=="free64" else ("u16","u32","v32")
            table(root/("entry-"+case+".csv"),list(at_entry(domain,case,names)))
        else:
            near_switch(domain,case)
