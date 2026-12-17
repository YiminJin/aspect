"""Conditional replays of a resolved marker or an acceleration at one station."""
import sys
from pathlib import Path

import numpy as np

from hold import read, table, save, ell, argument, peak, Dc
from linear import Bordered
from advance import advance, unpack, reload
from observe import axes, traces


def window(folder, out, label, subdivisions):
    o, pressure, load, steps, _ = unpack(folder.name)
    if label == "acceleration":
        row = max(table(folder/"rates.csv"), key=lambda r: float(r["acceleration"]))
        x, station = float(row["x"]), int(row["station"])
        target = float(row["stop"])*1.e6
        threshold = None
    else:
        site, key = label.split("-")
        event, = [r for r in table(folder/"passages.csv") if r["site"] == site and r["event"] == key]
        x = float(event["s"])
        station = int(np.searchsorted(o.s/ell, x))
        target = float(event["right"])
        threshold = int(key)/1000 if key.isnumeric() else key

    dt = 8/steps
    steps_before = 4 if label == "acceleration" else 2
    start = max(16., (np.ceil(target/dt-1.e-9)-steps_before)*dt)
    end = min(40., start+(steps_before+1)*dt)
    path = folder/"start.npz"
    if start != 16.:
        history = table(folder/"audit.csv")[1::2]
        step, = [i for i, r in enumerate(history, 1) if abs(float(r["clock"])*1.e6-start) < 1.e-8]
        path = folder/f"step{step:04d}.npz"
    parent, release, _ = reload(path)
    assert not release.any()
    window = out/(folder.name+"_"+label+f"_{subdivisions}")
    window.mkdir(parents=True)
    solver = Bordered(o, pressure)
    ticks = round((end-start)/dt)*subdivisions
    times = list((start+np.arange(1, ticks+1)*dt/subdivisions)*1.e-6)
    advance(o, solver, load, window, parent, times, release)
    acceleration, excursion, global_x = -np.inf, 0., 0.
    crossing = ("", "")
    old = parent
    for file in sorted(window.glob("step*.npz")):
        mid, state = read(file)
        X, Y, Z = [argument(solver.N, s) for s in (old, mid, state)]
        change = abs(Y-X)+abs(Z-Y)
        excursion = max(excursion, change[station])
        global_x = max(global_x, peak(change))
        a = (state.V[station]-old.V[station])/(state.time-old.time)
        if a > acceleration:
            acceleration, at = a, state.time
        if threshold is not None and not crossing[1]:
            shape = state.d.reshape(o.shape)
            if threshold == "travelDc":
                passed = state.travel[station] >= Dc
            elif threshold == "slip10":
                passed = state.slip[station] >= 1.e-8
            else:
                passed = (axes(o, state.d)["s"+key] >= x-1.e-12 and
                          min(q[0, 0] for q in traces(o, shape, x)) >= threshold)
            if passed:
                crossing = (old.time, state.time)
        old = state
    audits = table(window/"audit.csv")
    def worst(key):
        return max(float(r[key]) for r in audits)
    def total(key):
        return sum(float(r[key]) for r in audits[1::2])
    area = o.integral(old.local-parent.local)
    return dict(case=folder.name, event=label, split=subdivisions, x=x,
                station=o.s[station]/ell, begin=start, end=end, left=crossing[0], right=crossing[1],
                accel=acceleration, at=at, X=excursion, all_X=global_x,
                U=old.slip[station], travel=old.travel[station],
                added=old.travel[station]-parent.travel[station], local=area[station], age=old.theta[station],
                speed=old.V[station], ratio=worst("ratio"), inventory=worst("inventory"),
                friction=total("friction"), radiation=total("radiation"), defect=total("defect"),
                identity=worst("identity"), stages=solver.calls, corrections=solver.corrections)


if __name__ == "__main__":
    folder, out = map(Path, sys.argv[1:3])
    for label in sys.argv[3:]:
        values = []
        for subdivisions in ((1, 2, 4, 8, 16) if label == "acceleration" else (1, 2, 4, 8)):
            values.append(window(folder, out, label, subdivisions))
            print(values[-1], flush=True)
            save(out/(folder.name+"_"+label+".csv"), values)
