"""Matched times through the first new column, starting from a common 5.5 µs state."""
from pathlib import Path
import sys
import numpy as np

from verify_history import argument, read, check_stage, reconstruct, work
from coupled import System
from slab import Slab, save, peak
from entry import bracket, minimum


def window(o, parent, parts, narrow=False):
    system = System(o, 6)
    old = parent
    start = reconstruct(o, old)
    col = o.initial.sum()
    k = col*8
    birth = crossing = 0.
    wall = friction = radiation = defect = excursion = identity = 0.
    raw = compatibility = 0.
    release = None
    if narrow:
        times = list(np.arange(1, parts+1)/(16*parts)+5.8125)
        birth = old.birth[k]
    else:
        times = list(np.arange(1, parts+1)/parts+5.5)
    while times:
        t = times.pop(0)
        trial = system.trial(old, t*1.e-6, t*82.e6/8, release)
        release = None
        if minimum(o, trial[1], trial[3])[1] < 0:
            trial, _, _, _ = bracket(system, old, trial[1], trial)
            release = np.arange(o.nx) == col
            times.insert(0, t)
            birth = trial[1].time
        mid, end = trial[:2]
        middle, final = reconstruct(o, mid), reconstruct(o, end)
        dt = end.time-old.time
        for stage, previous, before, data, h in (
                (mid, old, start, middle, dt/2), (end, mid, middle, final, dt)):
            tests = check_stage(o, system.N, old, previous, stage, start, before, data, mid.V, h)
            raw = max(raw, tests["ratio"])
            compatibility = max(compatibility, tests["inventory"])
        delta, error = work(o, old, mid, end, start, final)
        identity = max(identity, error)
        wall += delta["wall"]
        friction += delta["friction"]
        radiation += delta["radiation"]
        defect += delta["defect"]
        x, y, z = [argument(system.N, s)[k:k+8] for s in (old, mid, end)]
        excursion = max(excursion, peak(abs(x-y)+abs(z-y)))
        if old.slip[k] < 1.e-8 <= end.slip[k]:
            crossing = (old.time, end.time)
        if release is None and t*8 == round(t*8):
            yield dict(parts=parts, us=t, birth=birth, U=end.slip[k], V=end.V[k],
                       age=end.theta[k], local=o.integral(end.local)[k],
                       d=end.d.reshape(o.shape)[0, col, 0, 0],
                       left=crossing[0] if crossing else "", right=crossing[1] if crossing else "",
                       excursion=excursion, wall=wall, friction=friction, radiation=radiation,
                       defect=defect, identity=identity, row_ratio=raw, compatibility=compatibility)
        old, start = end, final


if __name__ == "__main__":
    root, out = map(Path, sys.argv[1:3])
    o = Slab(3)
    narrow = "--narrow" in sys.argv
    time = 5.8125e-6 if narrow else 5.5e-6
    for file in sorted((root/"3-0-6-82-128").glob("step*.npz")):
        parent = read(file)[1]
        if abs(parent.time-time) < 1.e-14:
            break
    assert abs(parent.time-time) < 1.e-14
    records = []
    counts = (8, 32, 160, 320) if narrow else (8, 16, 32, 64, 128)
    for divisions in counts:
        records.extend(window(o, parent, divisions, narrow))
        print(records[-1], flush=True)
        save(out/("narrow.csv" if narrow else "window.csv"), records)
