"""Match internal and endpoint clocks using only the nominal partitions, independently of events."""
import sys
import numpy as np
from stages import ActivationPlane, gamma, partition
from experiment import Run
from onset import parent_file


def clocks(start,grids):
    targets = []
    for code in grids:
        left = start
        for right in partition(code,start):
            targets.extend((float(left+gamma*(right-left)),float(right)))
            left = right
    previous = start
    for time in sorted(targets):
        if time-previous>4*np.spacing(time):
            yield time
            previous = time


if __name__=="__main__":
    o = ActivationPlane()
    for case in sys.argv[1:]:
        free = case.startswith("free")
        run = Run(o,case,parent_file(100 if free else 102))
        grids = ("u16","u32","v32") if free else ("e16","e32","s32")
        if case.endswith("64"):
            grids = ("u32","u64","v64") if free else ("e32","e64","s64")
        run.integrate(list(clocks(run.old.time,grids)))
