"""Independently replay last pilots, unflagged proposals and both halves."""
from time import perf_counter
import sys

import numpy as np

from fe_stream import (ActivationPlane, Coupled, Meter, Observer, base, edge, observe,
                       peak, read, root, tips, validate, work, write)
from activation_trace import trace
from observe_time import parent
from signals import all_keys, mismatch
from switch_pilot import inspect


def sample(o, name):
    a = trace(name)
    points = [(float(r["start"]), float(r["end"]), int(r["depth"]))
              for r in read(base/name/"monitor.csv.gz") if int(r["change"]) and int(r["live"]) in (64, 260)]
    j = [i for i in (1, a.first//4, a.first//2+1, a.steps//3, a.steps-1) if i < a.steps]
    for record in a.events():
        j.extend([record["first"]//2-4, record["first"]//2+2])
    points.extend((a.t[2*i-1], a.t[2*i+1], -1) for i in j if i > 0)
    solver = Coupled(o)
    obs = Observer(o)
    meter = Meter(solver)
    rows, results, stages = [], [], []
    for start, end, depth in sorted(set(points)):
        k = int(np.searchsorted(a.t[1::2], start))+1 if start != a.start else 0
        previous, grant = parent(o, name, k)
        old = previous[1]
        assert old.time == start
        if len(grant) or start < a.origin <= end:
            continue

        def take(initial, t, f, method):
            solver.incoming_stage = initial[0]
            trial = solver.trial(initial[1], t, [])
            validate(o, initial[1], trial)
            then = perf_counter()
            for r, x, _, y, _, R in observe(obs, initial[1], trial, f):
                r.update(proposal=end, kind=method, start=start)
                stages.append(r)
            meter.audit += perf_counter()-then
            return trial, y, x, r, R

        f = obs.fields(old)
        full, _, x, r, R = take(previous, end, f, "full")
        mid, halfway, _, h, _ = take(previous, start+(end-start)/2, f, "first")
        last, _, y, s, S = take(mid, end, halfway, "second")
        # At a compact parent the predictor alone stores g. Use the
        # reconstructed incoming reactions from its preceding accepted pair.
        if k:
            p, q = a.rows[2*k-2:2*k]
            rg, re = np.zeros_like(R), np.zeros_like(R)
            for i in tips+edge:
                rg[i], re[i] = p[f"r{i}"]*o.mass[i], q[f"r{i}"]*o.mass[i]
            previous = previous[:2]+(rg, re)
        prior, first, final, changed, falling, slowing = inspect(o, previous, full)
        masks = np.array([prior, mid[0].d > old.d, mid[1].d > mid[0].d,
                          last[0].d > mid[1].d, last[1].d > last[0].d])
        half_flag = (masks != prior).any(axis=0)
        info = dict(run=name, start=start, end=end, depth=depth)
        results.append(dict(**info, phase=peak(full[1].d-last[1].d), reaction=peak(R-S),
                            coarse=changed.sum(), refined=half_flag.sum(), missed=(half_flag & ~changed).sum(),
                            **mismatch(x, y, all_keys), **{key:r[key]-s[key]-h[key] for key in work},
                            **meter.cost()))
        for i in tips+edge:
            rows.append(dict(**info, row=i, prior=int(prior[i]), g=int(first[i]), e=int(final[i]),
                             coarse=int(changed[i]), refined=int(half_flag[i]),
                             falling=int(falling[i]), slowing=int(slowing[i]),
                             R=R[i], S=S[i], full=full[1].d[i]-old.d[i], halves=last[1].d[i]-old.d[i]))
        print(name, start, end, depth, solver.pairs, results[-1]["elapsed"], flush=True)
    write(root/(name+"_trials.csv.gz"), results)
    write(root/(name+"_trigger.csv.gz"), rows)
    write(root/(name+"_halves.csv.gz"), stages)


if __name__ == "__main__":
    plane = ActivationPlane()
    for name in sys.argv[1:]:
        sample(plane, name)
