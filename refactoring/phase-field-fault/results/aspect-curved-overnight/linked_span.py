"""Check a disputed span on one irreversible path through BOTH observation clocks.

Diagnostic runs never contribute to reference event bounds. The same common
grid samples every requested path, coalescing clocks separated by at most four
binary64 ulps. No row gets its own search or its own timestep.
"""
from copy import copy
import sys
from time import perf_counter

import numpy as np

from fe_stream import (ActivationPlane, Coupled, Meter, Observer, observe, peak, refine, root, tips,
                       validate, write)
from activation_trace import boxes, trace
from observe_time import parent


def spans(names, hull):
    for name in names:
        a = trace(name)
        for row in tips[::2]:
            # Include the candidate's entire last moving through first held,
            # as well as every increment touching the independent stop.
            stops = a.transitions(row)
            indices = set()
            for i in stops:
                indices.update(range(i-1, i+2))
            indices.update(1+np.flatnonzero((a.t[:-1] <= hull["s1"]) & (a.t[1:] >= hull["s0"])))
            for i in sorted(indices):
                yield dict(run=name, row=row, index=i, start=a.t[i-1], time=a.t[i],
                           growth=a.rows[i][f"inc{row}"], reaction=a.rows[i][f"r{row}"])


def linked(o, ref, requests, hull, factor, scale, label):
    b = trace(ref)
    points = sorted({r[k] for r in requests for k in ("start", "time")})
    j = np.searchsorted(b.t[1::2], min(points[0], hull["s0"]))-2
    pair, grant = parent(o, ref, j)
    assert not len(grant)
    model = copy(o)
    model.tol = o.tol*scale
    obs, solver = Observer(o), Coupled(model)
    f = obs.fields(pair[1], True)
    meter = Meter(solver)
    records = []
    snapshots = {}
    left, right = hull["s0"]-1.e-12, hull["s1"]+1.e-12
    previous = None
    for t in points:
        if previous is not None and t-previous <= 4*np.spacing(t):
            snapshots[t] = snapshots[previous]
            continue
        start = pair[1].time
        targets = [u for u in (left, right) if start < u < t]+[t]
        for target in targets:
            start = pair[1].time
            cap = .25e-12/factor if left < target <= right else .25e-12
            count = int(np.ceil((target-start)/cap))
            for clock in refine(start, target, count):
                solver.incoming_stage = pair[0]
                old = pair[1]
                pair = solver.trial(old, clock, [])
                validate(o, old, pair)
                tick = perf_counter()
                for r, _, _, fields, _, _ in observe(obs, old, pair, f):
                    records.append(r)
                meter.audit += perf_counter()-tick
                f = fields
        assert t == pair[1].time
        previous = t
        snapshots[t] = records[-1]
    results = []
    for request in requests:
        row = request["row"]
        start, end = (snapshots[request[k]] for k in ("start", "time"))
        delta = end[f"d{row}"]-start[f"d{row}"]
        assert delta >= 0
        results.append(dict(**request, other=ref, factor=factor, scale=scale,
                            first=start[f"d{row}"], last=end[f"d{row}"], net=delta,
                            R=end[f"r{row}"], missing=int(delta > 0 and not request["growth"]),
                            spurious=int(delta == 0 and request["growth"] > 0)))
    tag = root/f"{label}_{ref}_linked{factor}"
    write(tag.with_suffix(".csv"), results)
    write(root/(tag.name+"_rows.csv.gz"), records)
    cost = dict(run=ref, scale=scale, subdivision=factor, samples=len(points), parent=j, **meter.cost())
    write(root/(tag.name+"_cost.csv"), [cost])
    print(label, ref, factor, cost["attempts"], sum(r["missing"] for r in results),
          peak(np.array([r["ratio"] for r in records])), cost["elapsed"], flush=True)


if __name__ == "__main__":
    source, label, level, *names = sys.argv[1:]
    refs = [source+"_"+tag+"512" for tag in ("a", "q")]
    hull = boxes(refs)
    requests = list(spans([source+"_"+n for n in names], hull))
    plane = ActivationPlane()
    for ref in refs:
        linked(plane, ref, requests, hull, int(level), .1 if int(level) <= 4 else .01, label)
