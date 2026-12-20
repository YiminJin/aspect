"""Two independent clocks around one observed group, without inserting a switch."""
import sys
import numpy as np
from timing_paths import root, prior
from stages import ActivationPlane, partition, restore
from incoming_ramp import final, refine
from experiment import Run, runs
from clock_errors import read


def interval(source):
    """Cover both observed changes plus a buffer on each side."""
    pilot = source+("_e64-4" if source=="pending" else "_u64-4")
    flags = [r for r in read(runs/pilot/"changes.csv") if r["depth"]==4]
    padding = max(r["end"]-r["start"] for r in flags)
    return min(r["start"] for r in flags)-padding,max(r["end"] for r in flags)+padding


def schedule(o,name):
    source,code = name.split("_")
    pending = source=="pending"
    start = prior/"fe/e64-4/start.npz" if pending else final(source)
    level = int(code[1:])
    offset = .37 if code[0] in "wv" else 0.
    retry = code[0]=="w"
    study = Run(o,name,start,4 if retry else 0)
    knots = [study.old.time,*partition("e1" if pending else "u1",study.old.time)]
    grid = [t for a,b in zip(knots,knots[1:]) for t in refine(a,b,level,offset)]
    if not retry:
        # Uniform finer steps over the whole flagged group. The coarse
        # controls have no additional samples in this region.
        left,right = interval(source)
        maximum = (2.e-12 if level==128 else .5e-12)
        count = int(np.ceil((right-left)/maximum))
        grid = [t for t in grid if t<left]+[left,*refine(left,right,count,offset)]+[t for t in grid if t>right]
    assert np.all(np.diff(grid)>0)
    study.integrate(grid)


def follow(o,label):
    """Continue the two short historical cessation probes on the original clocks."""
    path = prior/"fe"/label
    last = max(path.glob("step*.npz"))
    study = Run(o,"after_"+label,last,formed=True)
    times = [r["time"] for r in read(prior/"fe/e64-4/cost.csv") if r["time"]>study.old.time]
    study.integrate(times[:5])


if __name__=="__main__":
    plane = ActivationPlane()
    for name in sys.argv[1:]:
        if name.startswith("after_"):
            follow(plane,name.split("_")[1])
        else:
            schedule(plane,name)
