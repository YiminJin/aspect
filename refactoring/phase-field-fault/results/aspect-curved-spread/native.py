"""One direct private ASPECT process. It reads restart data and physical clocks only."""
import sys

import numpy as np

from common import start, root, prior, read, wide
from cases import aspect
from fixed import control_rows
from advance import grid

runs = root/"native"


def prior_suffix(n):
    label = "active"+n
    records = read(prior/"data/formation.csv.gz")
    low, = [float(r["time"]) for r in records
            if r["run"]==label and r["side"]=="0" and r["stage"]=="1"]
    ends = [float(r["time"]) for r in control_rows("python"+n)[1::2]]
    return ends[ends.index(low)+1:]


def uninterrupted(n):
    # Retain 20C.8's still-unconsumed permission and cross the 5.75 µs split.
    times = prior_suffix(n)+grid(1,32,n=="64")[:2]
    aspect("across"+n,"handoff",times,restart=start/f"permission{n}.bin")


def from_checkpoint(name,source,restart):
    times = [float(r["time"]) for r in read(source/"stages.csv.gz") if int(r["stage"])]
    assert times and times[-1]<=8.e-6
    aspect(name,"handoff",times,restart=restart)


def series(label,first,last):
    n = {"coarse":"32","fine":"64"}[label]
    for i in range(first,last+1):
        restart = start/f"aspect{n}.bin" if i==1 else runs/f"{label}{i-1:02}"/"committed.bin"
        folder = root/label/f"{i:02}"
        assert (folder/"complete").exists()
        from_checkpoint(f"{label}{i:02}",folder,restart)


if __name__=="__main__":
    task,*args = sys.argv[1:]
    if task=="across":
        uninterrupted(*args)
    elif task=="cold":
        for n in args:
            aspect("cold"+n,"handoff",[],restart=start/f"aspect{n}.bin")
    else:
        series(task,*map(int,args))
