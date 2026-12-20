"""Time-aligned controls through the last moving increment and the first held reaction."""
import sys
import numpy as np
from stages import ActivationPlane, root, tips
from experiment import Run, runs
from targets import targets, sample_times
from clock_errors import read


def through_change(o,name,case):
    # Re-integrate from identical clocks. Keep both the trial internal clock
    # and endpoint as targets and observe both sides on a finer grid.
    fixed = name=="e64-4"
    records = read(runs/name/"changes.csv")
    focus = [r for r in records if r["depth"]==4 and r["row"]==tips[0]]
    event, = focus
    left,right = event["start"],event["end"]
    i = list(targets(name)).index(right)
    assert i>0
    g = list(sample_times(name))[2*i]
    assert targets(name)[i-1]==left
    source = name if case=="parent" else ("corner" if fixed else "edge")
    start = list(targets(source)).index(left)+1
    study = Run(o,("c" if fixed else "b")+case,runs/source/f"step{start:03}.npz",formed=True)
    grid = []
    for a,b in [(left,g),(g,right)]:
        grid.extend(np.linspace(a,b,17)[1:])
    study.integrate(grid)


if __name__=="__main__":
    domain = ActivationPlane()
    for run in sys.argv[1:]:
        for case in ("parent","ref"):
            through_change(domain,run,case)
