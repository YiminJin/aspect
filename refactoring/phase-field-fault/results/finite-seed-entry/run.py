"""Coupled paths. Keep every native midpoint and endpoint in private build space."""
from pathlib import Path
import sys
import time
import numpy as np

from coupled import State, System, Dc
from slab import Slab, columns, save, peak
from entry import bracket, minimum, same, snapshot


def filename(case):
    return "-".join(map(str, case))


def store(file, mid, end):
    np.savez(file, **{prefix+k: v for prefix, state in (("m", mid), ("e", end))
                     for k, v in vars(state).items()})


def read(file):
    with np.load(file) as data:
        def state(prefix):
            values = {k[1:]: data[k] for k in data.files if k.startswith(prefix)}
            return State(**{key: value if value.ndim else value.item() for key, value in values.items()})
        return state("m"), state("e")


def run(root, case, secant_only=False):
    n, shift, N, load, steps, *box = case
    folder = root/filename(case)
    folder.mkdir(parents=True)
    o = Slab(n, shift, *box)
    system = System(o, N)
    old = State.initial(o)
    start = time.perf_counter()
    release = None
    saved, crossings, rejected = 0, [], 0

    def publish(mid, end):
        nonlocal old, saved
        assert np.all(old.d <= mid.d) and np.all(mid.d <= end.d)
        assert np.array_equal(np.isfinite(end.birth), np.repeat(columns(end.d, o), 8))
        saved += 1
        store(folder/f"step{saved:04d}", mid, end)
        old = end

    # A closer grid covers activation of sliding on the original seed.
    times = []
    for j in range(2*steps):
        parts = 8 if j < steps and load*j/steps < 7. else 1
        times.extend((j+np.arange(1, parts+1)/parts)*8.e-6/steps)
    while times:
        clock = times.pop(0)
        shear = load*1.e6*min(1., clock/8.e-6)
        try:
            trial = system.trial(old, clock, shear, release)
            mid, end, rm, re = trial
            if peak(mid.V)*(clock-old.time)/(2*Dc) > .43:
                raise ArithmeticError("Subdivide for aged inverse")
            _, left = minimum(o, mid, rm)
            _, right = minimum(o, end, re)
            if left < -o.tol/o.scale and right >= -o.tol/o.scale:
                raise ArithmeticError("Interior excursion")
            if right < -o.tol/o.scale:
                lo, hi, row, count = bracket(system, old, end, trial, secant_only)
                if minimum(o, lo[0], lo[2])[1] < -o.tol/o.scale:
                    raise ArithmeticError("Earlier midpoint release")
            else:
                lo = None
        except (ArithmeticError, RuntimeError) as error:
            print("Retry", clock, old.time, error, flush=True)
            rejected += 1
            if rejected == 1:
                snapshot(folder/"rejected.npz", old)
            if clock-old.time < 1.e-13 or rejected > 20:
                raise
            times[:0] = [old.time+.5*(clock-old.time), clock]
            continue
        if lo is not None:
            # Discard the crossing and replay from the saved pre-crossing parent.
            if not crossings:
                fresh = snapshot(folder/"before.npz", old)
                repeat = system.trial(fresh, clock, shear, release)
                assert same(mid, repeat[0]) and same(end, repeat[1]) and same(old, fresh)
            col = np.unravel_index(row, o.shape)[1]
            tag = len(crossings)
            store(folder/f"hi{tag}", *hi[:2])
            crossings.append(dict(step=saved+1, column=col, row=row, lo=lo[1].time,
                                  hi=hi[1].time, probes=count, discarded=clock))
            save(folder/"crossings.csv", crossings)
            publish(*lo[:2])
            release = np.arange(o.nx) == col
            times.insert(0, clock)
            print("Bracket", crossings[-1], flush=True)
        else:
            if release is not None:
                assert np.all(columns(mid.d, o)[release])
                if len(crossings) == 1:
                    fresh = snapshot(folder/"root.npz", old)
                    repeat = system.trial(fresh, clock, shear, release)
                    assert same(mid, repeat[0]) and same(end, repeat[1]) and same(old, fresh)
                    assert same(snapshot(folder/"after.npz", end), end)
            publish(mid, end)
            release = None
        if saved % 32 == 0:
            print(saved, old.time, old.shear, peak(old.travel), system.corrections, flush=True)
    cost = dict(steps=saved, stages=system.calls, corrections=system.corrections,
                crossings=len(crossings), retries=rejected)
    save(folder/"cost.csv", [cost])
    print("Finished", case, cost, time.perf_counter()-start, flush=True)


if __name__ == "__main__":
    secant = "--secant" in sys.argv
    run(Path(sys.argv[1]), tuple(int(x) for x in sys.argv[2:] if x != "--secant"), secant)
