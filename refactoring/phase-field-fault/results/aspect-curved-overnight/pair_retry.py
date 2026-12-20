"""Replay both tips from the same checkpoint and from one pair earlier."""
from copy import copy
from pathlib import Path
import sys

import numpy as np

from fe_stream import (ActivationPlane, Coupled, Meter, Observer, base, data,
                       observe, read, refine, restore, root, tips, validate, write)

stops = tips[::2]


def published(source):
    name = "pending_e64-4" if source == "pending" else "r8_u64-4"
    rows = [r for r in read(data/"reactions.csv.gz")
            if r["run"] == name and r["other"] == source+"_a256" and int(r["row"]) == stops[0]]
    i, = np.flatnonzero([int(r["coupled"]) for r in rows])
    assert int(rows[i]["stage"]) == 0
    return tuple(float(r["time"]) for r in rows[i-1:i+2])


def solve(o, obs, source, path, n, earlier, scale):
    pair, grant = restore(path, o)
    assert not len(grant)
    start, g, end = published(source)
    model = copy(o)
    model.tol = o.tol*scale
    solver = Coupled(model)
    meter = Meter(solver)
    f = obs.fields(pair[1], True)
    rows = []

    def step(parent, fields, t, probe):
        old = parent[1]
        solver.incoming_stage = parent[0]
        trial = solver.trial(old, t, [])
        validate(o, old, trial)
        for r, x, _, y, masks, margin in observe(obs, old, trial, fields):
            s = trial[r["stage"]]
            r.update(source=source, n=n, earlier=earlier, scale=scale, probe=int(probe))
            rows.append(r)
            if s.time == g:
                snapshots[g] = s, margin
            if s.time == end:
                snapshots[end] = s, margin
        return trial, y

    snapshots = {}
    if earlier:
        for t in refine(pair[1].time, start, n):
            pair, f = step(pair, f, t, False)
    initial = pair[1]
    assert initial.time == start
    for t in refine(start, end, n):
        if n > 1 and pair[1].time < g < t:
            step(pair, f, g, True)
        pair, f = step(pair, f, t, False)
    sg, rg = snapshots[g]
    se, re = snapshots[end]
    cost = meter.cost()
    measures = []
    for row in stops:
        a = [r for r in rows if not r["probe"]]
        held = [i for i, r in enumerate(a) if not r[f"move{row}"]]
        i = min(held)
        assert held == list(range(i, len(a)))
        measures.append(dict(source=source, n=n, earlier=earlier, scale=scale, row=row, begin=start,
                             g=g, end=end, d_start=initial.d[row], dg=sg.d[row]-initial.d[row],
                             de=se.d[row]-initial.d[row], Rg=rg[row], Re=re[row],
                             first_hold=a[i]["time"], first_R=a[i][f"r{row}"],
                             kkt=max(r["ratio"] for r in rows), **cost))
    return measures, rows


def run(o, source, compact=False):
    obs = Observer(o)
    outputs = []
    stages = []
    for earlier in ([0] if compact else [0, 1]):
        index = (46 if source == "pending" else 103)-earlier
        if compact:
            path = (data/"replay/coarse.npz" if source == "pending" else
                    Path(__file__).resolve().parent/"data/replay/free.npz")
        else:
            path = base/(source+"_old64a")/f"state{index:04}.npz"
        for n in ([1, 4] if compact else [1, 2, 4, 8]):
            for scale in ([1., .1] if n == 4 and not compact else [1.]):
                results, rows = solve(o, obs, source, path, n, earlier, scale)
                outputs.extend(results)
                stages.extend(rows)
                print(source, earlier, n, scale, [(r["row"], float(r["dg"]), float(r["Rg"])) for r in results],
                      flush=True)
    if not compact:
        write(root/(source+"_pair.csv"), outputs)
        write(root/(source+"_pair_rows.csv.gz"), stages)
    return outputs


if __name__ == "__main__":
    model = ActivationPlane()
    for s in sys.argv[1:]:
        run(model, s)
