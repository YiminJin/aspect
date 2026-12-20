"""Measure the full stopping suffix on the other input's exact TR stage clocks."""
from time import perf_counter

import numpy as np

from activation_trace import trace
from fe_stream import ActivationPlane, Coupled, Meter, Observer, observe, root, tips, validate, write
from observe_time import parent
from signals import all_keys, mismatch


def replay(plane, observer, name, other):
    a, b = trace(name), trace(other)
    # Start before the last moving increment. A common endpoint must precede it.
    event, = (r for r in a.events() if r["stop"] == tips[0])
    first = (event["first"]-1)//2
    start = a.t[2*first-1]
    pos, = np.flatnonzero(b.t[1::2] == start)
    pair, grant = parent(plane, other, pos+1)
    assert not len(grant) and pair[1].time == start
    fields = observer.fields(pair[1], True)
    solver = Coupled(plane)
    meter = Meter(solver)
    results, checks = [], []
    for j in range(first, a.steps):
        old = pair[1]
        solver.incoming_stage = pair[0]
        pair = solver.trial(old, a.t[2*j+1], [])
        validate(plane, old, pair)
        then = perf_counter()
        for r, x, _, fields, _, _ in observe(observer, old, pair, fields):
            i = 2*j+r["stage"]
            assert r["time"] == a.t[i]
            checks.append(dict(r, run=name))
            for row in tips[::2]:
                reaction = a.rows[i][f"r{row}"]
                other_reaction = r[f"r{row}"]
                growth = a.rows[i][f"inc{row}"]
                net = r[f"inc{row}"]
                result = dict(run=name, other=other, row=row, index=i, time=r["time"], start=a.t[i-1],
                              growth=growth, net=net, R=reaction, S=other_reaction,
                              **mismatch(a.x[i], x, all_keys))
                if growth == net == 0 and min(reaction, other_reaction) > 0:
                    result["ratio"] = abs(reaction-other_reaction)/min(reaction, other_reaction)
                results.append(result)
        meter.audit += perf_counter()-then
    return results, checks, dict(run=name, other=other, **meter.cost())


if __name__ == "__main__":
    model = ActivationPlane()
    obs = Observer(model)
    tests, records, costs = [], [], []
    for source in ("i128", "i256", "i512"):
        result, stages, cost = replay(model, obs, source+"_64a_c4", "i512_64a_c4")
        tests.extend(result)
        records.extend(stages)
        costs.append(cost)
        print(source, cost["attempts"], cost["elapsed"], flush=True)
    write(root/"common_stages.csv.gz", records)
    write(root/"common_suffix.csv.gz", tests)
    write(root/"common_cost.csv", costs)
