"""A smaller step through both events on each uninterrupted reference path."""
from copy import copy
from time import perf_counter
import sys

import numpy as np

from activation_trace import boxes, trace
from fe_stream import (ActivationPlane, Coupled, Meter, Observer, observe, refine, root,
                       tips, validate, write)
from observe_time import parent
from signals import all_keys, mismatch


def refine_events(o, name, hull, offset):
    ref = trace(name)
    times = ref.t[1::2]
    start = times.searchsorted(hull["r0"]-2.e-12)
    last = times.searchsorted(hull["s1"]+2.e-12)
    previous, pending = parent(o, name, start)
    assert not len(pending)
    left, right = previous[1].time, times[last]
    count = int(np.ceil((right-left)/.0625e-12))
    model = copy(o)
    model.tol = .1*o.tol
    observer = Observer(o)
    solver = Coupled(model)
    meter = Meter(solver)
    fields = observer.fields(previous[1], True)
    checks, transitions, intervals = [], [], []
    incoming = previous[1].d > previous[0].d
    for t in refine(left, right, count, offset):
        old = previous[1]
        solver.incoming_stage = previous[0]
        pair = solver.trial(old, t, [])
        validate(o, old, pair)
        then = perf_counter()
        for r, x, _, fields, mask, _ in observe(observer, old, pair, fields):
            current = np.unpackbits(mask[0]).astype(bool)
            for j in np.flatnonzero(current != incoming):
                transitions.append(dict(run=name, row=j, time=r["time"], index=len(checks),
                                        moving=int(current[j]), stage=r["stage"]))
            checks.append(dict(r, run=name))
            incoming = current
        meter.audit += perf_counter()-then
        previous = pair
    results = []
    for stop, release in zip(tips[::2], tips[1::2]):
        i, = [r["index"] for r in transitions if r["row"] == release and r["moving"]]
        j, = [r["index"] for r in transitions if r["row"] == stop and not r["moving"]]
        r0, r1 = checks[i-1]["time"], checks[i]["time"]
        s0, s1 = checks[j-2]["time"], checks[j]["time"]
        results.append(dict(run=name, stop=stop, release=release, start=left, end=right, offset=offset,
                            dt=max(r["dt"] for r in checks), r0=r0, r1=r1, s0=s0, s1=s1,
                            low=s0-r1, high=s1-r0, switches=len(transitions), scale=.1,
                            last=checks[j-1]["time"], last_growth=checks[j-1][f"inc{stop}"],
                            first_R=checks[j][f"r{stop}"], end_R=checks[-1][f"r{stop}"],
                            change=checks[-1][f"d{stop}"]-ref.rows[2*last+1][f"d{stop}"],
                            **mismatch(x, ref.x[2*last+1], all_keys), **meter.cost()))
    write(root/f"{name}_refined_stages.csv.gz", checks)
    write(root/f"{name}_refined_changes.csv", transitions)
    write(root/f"{name}_refined.csv", results)
    m = results[0]
    print(name, m["attempts"], m["factors"], m["elapsed"], m["low"]*1.e12, m["high"]*1.e12,
          m["speed"], m["force"], flush=True)


if __name__ == "__main__":
    model = ActivationPlane()
    for source in sys.argv[1:]:
        family = [source+"_"+label+"512" for label in ("a", "q")]
        h = boxes(family)
        for ref, shift in zip(family, (0., .37)):
            if not (root/f"{ref}_refined.csv").exists():
                refine_events(model, ref, h, shift)
