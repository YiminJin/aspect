"""A cheap independent pilot, with full and two half histories from a common parent."""
import sys
from time import perf_counter

import numpy as np

from fe_stream import (ActivationPlane, Meter, Observer, Unpredicted,
                       established, fields, knots, load_ramp, observe, peak, read,
                       root, validate, work, write)


def pilot(o):
    obs = Observer(o)
    solver = Unpredicted(o)
    meter = Meter(solver)
    old = o.initial_state()
    f = obs.fields(old, True)
    costs, stages, controls = [], [], []

    def step(parent, before, time, kind):
        pair = solver.trial(parent, time, [])
        validate(o, parent, pair)
        start = perf_counter()
        results = []
        for r, x, _, y, signs, R in observe(obs, parent, pair, before):
            r.update(knot=i, kind=kind)
            results.append(r)
            stages.append(r)
        meter.audit += perf_counter()-start
        return pair, results[-1], x[:, 98:162], y

    for i, end in enumerate(knots[1:], 1):
        full, r, x, a = step(old, f, end, "full")
        half, h, _, b = step(old, f, old.time+(end-old.time)/2, "first")
        both, s, y, c = step(half[1], b, end, "second")
        errors = abs(x-y)
        result = dict(knot=i, start=old.time, time=end, dt=end-old.time,
                      reaction=peak((a["phase"]-c["phase"])/o.mass),
                      phase=peak(full[1].d-both[1].d), maximum=peak(y[-1]),
                      rapid=peak(both[1].V-old.V), age_change=peak(both[1].theta-old.theta))
        for key, error in zip(fields, errors):
            result[key] = peak(error)
            result[key+"_key"] = established[np.argmax(error)]
        scale = np.maximum(abs(x[-1]), abs(y[-1]))
        result["relative"] = peak(errors[-1]/(1.e-8+1.e-4*scale))
        for key in work:
            result[key] = r[key]-h[key]-s[key]
        moving = np.array([u.d > v.d for u, v in ((full[0], old), (full[1], full[0]),
                                                   (half[0], old), (half[1], half[0]),
                                                   (both[0], half[1]), (both[1], both[0]))])
        result["changed"] = np.count_nonzero(np.ptp(moving.astype(int), axis=0))
        result["different"] = np.count_nonzero(moving[1] != moving[-1])
        controls.append(result)
        old, f = both[1], c
        costs.append(dict(knot=i, **meter.cost()))
        print(i, result["force"], result["relative"], result["changed"], costs[-1]["elapsed"], flush=True)
    write(root/"pilot_steps.csv.gz", stages)
    write(root/"pilot_cost.csv", costs)
    write(root/"embed.csv", controls)


def grades():
    """Monitor every interval. Quantize an error indicator for economy, then test independently."""
    rows = read(root/"embed.csv")
    # Scales only allocate work. No multiplier alters an acceptance test.
    criteria = dict(force=200., relative=.4, theta=2.e-6, slip=1.e-11, external=5.e-5,
                    friction=1.e-4, radiation=1.e-4, reaction=1.e-5)
    counts = []
    for r in rows:
        ratios = [abs(float(r[k]))/v for k, v in criteria.items()]
        # Use a square-root rule for accumulated error and extend one interval
        # across a rapid change, so the input to that interval is resolved too.
        count = 2**int(np.ceil(np.log2(max(1., np.sqrt(max(ratios))))))
        counts.append(max(count, 8 if int(r["changed"]) else 1))
    n = np.minimum(counts, 64)
    return np.maximum(n, np.r_[n[1:]//2, 0])


if __name__ == "__main__":
    o = ActivationPlane()
    if sys.argv[1] == "pilot":
        pilot(o)
    else:
        n = grades()
        print("Proposed", n, sum(n), flush=True)
        load_ramp(o, sys.argv[1], n, float(sys.argv[2]))
