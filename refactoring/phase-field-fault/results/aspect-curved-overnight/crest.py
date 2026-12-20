"""Localized independent checks of the very last positive motion.

Use fixed reference clocks around the cessation bracket. Candidate clocks
request observations only. Their probes are never part of a trajectory.
"""
from copy import copy
from time import perf_counter
import sys
import numpy as np

from fe_stream import (ActivationPlane, Coupled, Meter, Observer, observe,
                       refine, root, tips, validate, write)
from activation_trace import trace
from observe_time import parent


def solve(o, name, candidates, factor, scale, shift):
    ref = trace(name)
    observed = list(ref.events())
    assert all(event["valid"] for event in observed)
    first = min(event["first"] for event in observed)//2
    start, last = first-6, first+6
    initial, grant = parent(o, name, start)
    assert not len(grant)
    old = initial[1]
    end = ref.t[2*last-1]
    times = list(refine(old.time, end, (last-start)*factor, shift))
    requests = []
    for candidate in candidates:
        a = trace(candidate)
        for i in np.flatnonzero((a.t > old.time) & (a.t <= end)):
            requests.append((a.t[i], candidate, i))
    requests.sort(reverse=True)
    model = copy(o)
    model.tol = o.tol*scale
    solver, obs = Coupled(model), Observer(o)
    f = obs.fields(old, True)
    meter = Meter(solver)
    rows, checks, probes = [], [], []
    def pair_at(previous, t, kind):
        before = previous[1]
        solver.incoming_stage = previous[0]
        pair = solver.trial(before, t, [])
        validate(o, before, pair)
        tick = perf_counter()
        observed = []
        for r, x, _, y, _, _ in observe(obs, before, pair, f):
            r.update(kind=kind, parent=before.time)
            checks.append(r)
            observed.append(r)
        meter.audit += perf_counter()-tick
        return pair, observed, y

    previous = initial
    for t in times:
        update, stages, fields = pair_at(previous, t, "path")
        rows.extend(stages)
        probe_time = None
        while requests and requests[-1][0] <= t:
            clock, candidate, i = requests.pop()
            if clock != probe_time:
                probe_time = clock
                sample = next((r for r in stages if r["time"] == clock), None)
                if sample is None:
                    sample = pair_at(previous, clock, "sample")[1][1]
            probes.append(dict(run=candidate, index=i, **sample))
        previous, f = update, fields
    assert not requests
    results = []
    for row in tips[::2]:
        m = np.array([r[f"move{row}"] for r in rows], bool)
        j = np.flatnonzero(~m)[0]
        results.append(dict(run=name, row=row, subdivision=factor, scale=scale, shift=shift,
                            start=old.time, end=end, pairs=len(times), dt=max(np.diff([old.time, *times])),
                            changes=np.count_nonzero(np.diff(m)), lo=rows[j-2]["time"], hi=rows[j]["time"],
                            last=rows[j-1]["time"], growth=rows[j-1][f"inc{row}"],
                            reaction=rows[j][f"r{row}"], final=rows[-1][f"d{row}"],
                            kkt=max(r["ratio"] for r in checks), **meter.cost()))
    label = f"{name}_crest{factor}x{round(1/scale)}"
    write(root/f"{label}.csv", results)
    write(root/f"{label}_stages.csv.gz", checks)
    if probes:
        write(root/f"{label}_samples.csv.gz", probes)
    print(label, results[0], flush=True)


if __name__ == "__main__":
    ref, factor, scale, *observations = sys.argv[1:]
    place = 0. if ref.split("_")[-1].startswith("a") else .41
    solve(ActivationPlane(), ref, observations, int(factor), float(scale), place)
