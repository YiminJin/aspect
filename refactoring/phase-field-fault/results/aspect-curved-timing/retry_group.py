"""Return to an earlier saved pair. Reapply the same group flag to depth eight."""
import sys
import numpy as np
from timing_audit import Observer, audit
from trajectories import directory, track, file, read, timing
from experiment import Run, ActivationPlane

depth = 8


def retry(o,label):
    history = track(label)
    changes = [r for r in read(directory(label)/"changes.csv") if r["depth"]==0]
    start = min(r["start"] for r in changes)
    end = max(r["end"] for r in changes)
    times = history.t[1::2]
    i = list(times).index(start)-3
    j = list(times).index(end)+3
    name = "deep_"+label
    run = Run(o,name,file(label,i+1),depth,formed=True)
    run.moving = run.old.d>run.solver.incoming_stage.d
    # Rebuild three full intervals before the flagged proposal. Supply
    # only the nominal clocks, with no carry-over of the internal splits.
    targets = read(directory(label)/"cost.csv")
    nominal = np.unique([r["target"] for r in targets if times[i]<r["target"]<=times[j]])
    assert nominal[0]<start and nominal[-1]>end
    run.integrate(nominal)
    audit(Observer(o),name)


def local_report(name):
    a = track(name)
    source = name.removeprefix("deep_")
    b = track(source)
    for r in timing(a):
        r["restart"] = a.start
        r["origin"] = b.start
        for event in ("release","stop"):
            for k in ("start","last","end"):
                r[event+"_delay_"+k] = r[event+"_"+k]-b.start
        yield r


if __name__=="__main__":
    o = ActivationPlane()
    for label in sys.argv[1:]:
        retry(o,label)
