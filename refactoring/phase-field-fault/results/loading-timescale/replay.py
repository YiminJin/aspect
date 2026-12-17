"""Shortened last steps at common slip and local time halving from native parents."""
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import brentq

from loading import (Case, Bordered, advance, audit, check_increment, minimum,
                     peak, read, reconstruct, restore, same, save)
from snapshot_fields import section, shape_record
from hold import argument, ell, table
from observe import axes, locations
from diagnose import exact_row
from variations import contributions


def reach(root, case, target):
    """Find a physical solution on the original branch, without changing the main path."""
    data = root/"measures"/case.name
    work = root/"work"/case.name
    match, = [r for r in table(data/"matched.csv") if int(r["target"]) == target]
    step = int(match["step"])
    old, release, queue = restore(case, work/f"step{step-1:04d}.npz")
    _, right = read(work/f"step{step:04d}.npz")
    assert old.slip[0] < target*1.e-6 <= right.slip[0] and right.time <= queue[0]
    o = case.plane()
    solver = Bordered(o, case.pressure_MPa)

    def residual(t):
        if t == old.time:
            return float(old.slip[0]*1.e6-target)
        return float(solver.trial(old, t, case.shear(t), release)[1].slip[0]*1.e6-target)

    t = brentq(residual, old.time, right.time, xtol=1.e-18)
    m, end, rm, re = solver.trial(old, t, case.shear(t), release)
    assert min(minimum(o, m, rm)[1], minimum(o, end, re)[1]) >= -o.tol/o.scale
    check_increment(case, solver.N, old, m, end)
    checks, energy, _ = audit(o, solver, old, reconstruct(o, old), m, end)
    assert abs(end.slip[0]-target*1.e-6) < 1.e-15
    values = section(o, end)[1]
    shape = shape_record(case, o, data, values, f"direct{target}", t, [])
    with np.load(data/f"u{target}.npz") as ref:
        assert np.array_equal(ref["live"], values["live"])
        errors = {}
        for key in ("d", "U", "theta", "spring"):
            delta, base = values[key]-ref[key], values[key]
            weights = o.ds
            if key == "d":
                delta, base, weights = o.N@delta, o.N@base, o.w
            errors[key+"_max"] = peak(delta)
            errors[key+"_rel"] = np.sqrt((weights@delta**2)/(weights@base**2))
    return dict(case=case.name, target=target, step=step, time=t, shear=end.shear,
                time_error=t-float(match["time"]), U=end.slip[0], s020=shape["s020"],
                r020=shape["r020"], delta_s=shape["s020"]-float(match["s020"]),
                delta_r=shape["r020"]-float(match["r020"]), **errors,
                ratio=max(check["ratio"] for check in checks), identity=energy["identity"],
                stages=solver.calls, corrections=solver.corrections)


def window(root, case, event, pieces):
    """Use the same original targets, with shorter subintervals and fresh event brackets."""
    o = case.plane()
    source = root/"work"/case.name
    data = root/"measures"/case.name
    rates = table(data/"rates.csv")
    if event == "passage":
        row, = [r for r in table(data/"passages.csv") if r["site"] == "one" and r["event"] == "slip10"]
        arrival = float(row["right"])
        k = np.searchsorted(o.s/ell, locations(o)["one"])
    else:
        key = "accel" if event == "acceleration" else "core_mid"
        row = max(rates, key=lambda r: float(r[key]))
        k = int(row["station"]) if event == "acceleration" else 0
        arrival = float(row["t"])
    clocks = np.array(list(case.targets()))
    index = np.searchsorted(clocks, arrival-1.e-17)
    # Cover the parent interval and one neighbor on each side, respecting
    # the ramp corner and any extra splits needed by the original guards.
    ticks = clocks[index-2:index+2]
    last = float(rates[-1]["t"])
    if ticks[-1] > last:
        # A guard can stop the parent history between nominal targets.
        ticks = np.r_[ticks[ticks < last], last]
    j, = [int(r["step"]) for r in rates if abs(float(r["t"])-ticks[0]) < 1.e-17]
    initial, pending, _ = restore(case, source/f"step{j:04d}.npz")
    window = root/"local"/f"{case.name}_{event}_{pieces}"
    queue = [t for a, b in zip(ticks, ticks[1:]) for t in np.linspace(a, b, pieces+1)[1:]]
    if window.exists():
        original, release, clocks = restore(case, window/"start.npz")
        assert same(initial, original) and np.array_equal(pending, release) and clocks == queue
    else:
        advance(case, window, o, initial, pending, queue)
    old = initial
    left = right = ""
    peak_rate = peak_mid = max_X = 0.
    acceleration = -np.inf
    for file in sorted(window.glob("step*.npz")):
        m, state = read(file)
        dt = state.time-old.time
        if event == "passage" and not right and old.slip[k] < 1.e-8 <= state.slip[k]:
            left, right = old.time, state.time
        a = (state.V[k]-old.V[k])/dt
        if a > acceleration:
            acceleration, at, width = a, state.time, dt
        X, Y, Z = (argument(case.pressure_MPa*1.e6, q)[k] for q in (old, m, state))
        max_X = max(max_X, abs(Y-X)+abs(Z-Y))
        peak_rate = max(peak_rate, abs(state.V[k]))
        peak_mid = max(peak_mid, abs(m.V[k]))
        old = state
    assert old.time == ticks[-1]
    rows = table(window/"audit.csv")
    total = {key: sum(float(r[key]) for r in rows[1::2])
             for key in ("wall", "friction", "radiation", "defect")}
    worst = {key: max(float(r[key]) for r in rows)
             for key in ("ratio", "identity", "weak", "ratio_age", "inventory")}
    # A moving row, probed by moments and by independently perturbed energy.
    idx = int(np.argmax(state.d-m.d))
    assert state.d[idx] > m.d[idx]
    moment = exact_row(o, state, idx)
    energy = contributions(o, state, idx)
    cost, = table(window/"cost.csv")
    cost["wall_seconds"] = cost.pop("wall")
    return dict(case=case.name, event=event, pieces=pieces, station=k, x=o.s[k]/ell,
                begin=initial.time, end=old.time, left=left, right=right, dt=width,
                at=at, acceleration=acceleration, max_mid=peak_mid, max_endpoint=peak_rate,
                X=max_X, final=old.V[k], travel=old.travel[k], added=old.travel[k]-initial.travel[k],
                U=old.slip[k], age=old.theta[k], s020=axes(o, old.d)["s020"],
                row=idx, exact=moment["exact"], raw=moment["direct"], fd=energy["fd"]*o.scale,
                **total, **worst, **cost)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    for key in sys.argv[2:]:
        case = Case.parse(key)
        save(root/"measures"/case.name/"direct.csv", [reach(root, case, 70)])
        records = []
        for event in ("passage", "acceleration", "core"):
            for pieces in (1, 2, 4, 8):
                records.append(window(root, case, event, pieces))
                save(root/"measures"/case.name/"local.csv", records)
            print(case.name, event, flush=True)
