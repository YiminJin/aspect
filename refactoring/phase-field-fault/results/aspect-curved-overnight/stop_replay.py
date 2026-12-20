"""Reproduce the sub-picosecond hold on the aligned pending reference itself."""
from copy import copy
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from fe_stream import (ActivationPlane, Coupled, Meter, Observer, empty, gamma, observe, refine, restore,
                       root, save, tips, validate, write)
from observe_time import parent
from activation_trace import trace


def prepare(o, folder):
    name = "pending_a512"
    a = trace(name)
    j, = a.transitions(tips[0])
    assert not j%2
    previous, grant = parent(o, name, j//2-1)
    solver = Coupled(o)
    solver.incoming_stage = previous[0]
    pair = solver.trial(previous[1], a.t[j-1], grant)
    validate(o, previous[1], pair)
    actual, _ = parent(o, name, j//2)
    for k, field in vars(pair[1]).items():
        assert np.array_equal(field, getattr(actual[1], k)), k
    assert np.array_equal(pair[0].d, actual[0].d)
    save(folder/"stop", pair, empty)
    write(folder/"span.csv", [dict(step=j//2+1, start=a.t[j-1], g=a.t[j], end=a.t[j+1])])


def solve(o, original, start, g, end, count, shift, scale):
    model = copy(o)
    model.tol = scale*o.tol
    observer = Observer(o)
    solver = Coupled(model)
    fields = observer.fields(original[1], True)
    meter = Meter(solver)
    assert start == original[1].time and float(start+gamma*(end-start)) == g
    records = []
    previous = original
    for t in refine(start, end, count, shift):
        old = previous[1]
        solver.incoming_stage = previous[0]
        pair = solver.trial(old, t, [])
        validate(o, old, pair)
        then = perf_counter()
        for r, _, _, fields, _, _ in observe(observer, old, pair, fields):
            records.append(dict(r, pieces=count, shift=shift, scale=scale))
        previous = pair
        meter.audit += perf_counter()-then
    results = []
    for row in tips[::2]:
        selected = [r for r in records if r["time"] <= g]
        by_g = selected[-1][f"d{row}"]-original[1].d[row]
        net = previous[1].d[row]-original[1].d[row]
        assert by_g == net
        results.append(dict(row=row, start=start, g=g, end=end, pieces=count, shift=shift, scale=scale,
                            net=net, held=next(r["time"] for r in records if not r[f"move{row}"]),
                            first=records[0][f"r{row}"], final=records[-1][f"r{row}"],
                            kkt=max(r["ratio"] for r in records), **meter.cost()))
    return results, records


if __name__ == "__main__":
    from fe_stream import read
    plane = ActivationPlane()
    full = "--prepare" in sys.argv
    folder = root if full else Path(__file__).resolve().parent/"data/replay"
    if full:
        prepare(plane, folder)
    parent_state, unused = restore(folder/"stop.npz", plane)
    span, = read(folder/"span.csv")
    clocks = [float(span[t]) for t in ("start", "g", "end")]
    settings = [(1, 0., 1.), (8, 0., 1.)]
    if full:
        settings += [(n, 0., 1.) for n in (2, 4, 16, 32)]
        settings += [(n, p, .01) for n in (8, 16, 32) for p in (0., .23)]
    logs, trials = [], []
    for n, place, scale in settings:
        result, checks = solve(plane, parent_state, *clocks, n, place, scale)
        logs.extend(checks)
        trials.extend(result)
        print(n, place, scale, [r["net"] for r in result], result[0]["elapsed"], flush=True)
    if full:
        write(root/"stop_replay.csv", trials)
        write(root/"stop_stages.csv.gz", logs)
    else:
        for r in trials:
            assert r["kkt"] < 1
            if r["pieces"] == 1:
                assert r["net"] == 0 and r["first"] > 0
            else:
                assert 2.9e-41 < r["net"] < 3.1e-41
