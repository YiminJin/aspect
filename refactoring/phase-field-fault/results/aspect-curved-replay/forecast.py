"""Read-only release forecast. No solver imports these estimates."""
import sys

import numpy as np

from cases import (ActivationPlane, G, native, base, write, read, parent, peak, wide, root)
from matched_stages import as_trial, native_read, restore, results, magnitude

cases = ("alias", "alias-half", "parent", "parent-half", "iAll", "iDeep", "iAll-quiet")


def declining(o, pair):
    first, end, r0, r1 = pair
    held = o.eligible(end.theta > 0) & (first.d == end.d)
    use = held & (r0 > r1) & (r1 > 0)
    delay = np.full(len(held), np.inf, wide)
    delay[use] = (end.time-first.time)*r1[use]/(r0[use]-r1[use])
    return held, delay


def terms(o, s):
    # Reassemble both terms separately from the actual displacement, phase
    # and force, retaining the drive on intact points of a formed section.
    d = o.N@s.d
    H = magnitude*d*(1+d)/(1-d)**2
    Z = o.B@s.u+s.shear/G*o.metric.cos2
    tau = (G*Z-o.R*s.f[o.station])/(1+H)
    hp = magnitude*(1+3*d)/(1-d)**3
    drive = o.N.T@(o.w*hp*tau**2/(2*G))
    return o.direct(s.d)/o.mass, drive/o.mass


def score(o, incoming, later, name, side, step, horizon, ranks, events, counts):
    g, old, r0, r1 = incoming
    eligible, estimate = declining(o, incoming)
    end = later[-1][1].time
    forecast = estimate <= end-old.time
    first = np.zeros(len(eligible))
    lower = np.zeros_like(first)
    last = old
    for pair in later:
        for stage in pair[:2]:
            moved = eligible & (stage.d > last.d) & (first == 0)
            first[moved] = stage.time
            lower[moved] = last.time
            last = stage
    actual = first > 0
    key = dict(run=name, solver=side, step=step, horizon=horizon, start=old.time, end=end)
    counts.append(dict(**key, held=eligible.sum(), declining=np.isfinite(estimate).sum(),
                       warnings=forecast.sum(), released=actual.sum(), hits=sum(forecast & actual),
                       missed=sum(actual & ~forecast), false=sum(forecast & ~actual)))
    for i in np.flatnonzero(actual | forecast):
        events.append(dict(**key, row=i, predicted=int(forecast[i]), actual=int(actual[i]),
                           delay=estimate[i], last_hold=lower[i], first_move=first[i]))
    if horizon == "suffix":
        source = "independent"
        if side == "native" and name in ("iAll", "iDeep"):
            # The import diagnostic captured this before phase-row subtraction.
            folder = root/"terms"/("import-"+name)
            split = np.fromfile(folder/"incoming.bin", wide).reshape(4, len(o.mass))
            a, b, c, d = split/o.mass
            source = "ASPECT"
        else:
            a, b = terms(o, g)
            c, d = terms(o, old)
        assert max(peak(a-b-r0/o.mass), peak(c-d-r1/o.mass)) < 1.e-12
        for rank, i in enumerate(np.argsort(estimate, kind="stable"), 1):
            if not np.isfinite(estimate[i]):
                break
            ranks.append(dict(**key, assembly=source, rank=rank, row=i, delay=estimate[i], previous=g.time,
                              Rg=r0[i]/o.mass[i], R=r1[i]/o.mass[i],
                              fracture_g=a[i], drive_g=b[i], fracture=c[i], drive=d[i],
                              last_hold=lower[i], first_move=first[i], predicted=int(forecast[i])))


def forecast(o, name):
    folder = native/name
    records = read(results/(name+"_matched.csv.gz"))
    times = [float(r["time"]) for r in records[1::2]]
    ranks, events, counts = [], [], []
    for side in ("native", "python"):
        if side == "native":
            def get(step):
                return as_trial(native_read(folder/(f"pair{step}.bin" if step else "start.bin"), o))
        else:
            def get(step):
                if step:
                    return restore(base/name/f"pair{step}.npz", o)[0]
                source = "handoff" if name.startswith("active") else name.split("-")[0]
                return parent(o, source)[0]
        start = incoming = get(0)
        suffix = []
        for step, t in enumerate(times, 1):
            pair = get(step)
            assert pair[1].time == t
            score(o, incoming, [pair], name, side, step, "pair", ranks, events, counts)
            incoming = pair
            # Only time and phase enter the later observations.
            for s in pair[:2]:
                s.local = None
            suffix.append(pair)
        score(o, start, suffix, name, side, 0, "suffix", ranks, events, counts)
        print(counts[-1], [(r["row"], round(float(r["delay"])*1.e12, 3))
                           for r in ranks if r["solver"] == side][:5], flush=True)
    for label, rows in (("forecast", counts), ("declining", ranks), ("warnings", events)):
        if rows:
            write(results/f"{name}_{label}.csv.gz", rows)


if __name__ == "__main__":
    model = ActivationPlane()
    for run in sys.argv[1:] or cases:
        forecast(model, run)
