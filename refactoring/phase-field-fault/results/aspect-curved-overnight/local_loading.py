"""Resolve short difficult parts of the loading ramp from identical FE states."""
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from fe_stream import (ActivationPlane, Meter, Observer, Unpredicted, base, empty, established,
                       observe, peak, read, refine, restore, root, save, validate, wide, work, write)
from signals import block, clocks, ledger, mismatch
from force_history import split


def windows():
    candidates = read(root/"i128-i512_samples.csv.gz")
    fine = {int(r["knot"]) for r in read(root/"i512_grid.csv") if int(r["count"]) == 512}
    found = set()
    for criterion, group in (("mixed", fine), ("speed", fine), ("force", fine & {76, 77, 78, 79})):
        eligible = [r for r in candidates if int(r["knot"]) in group]
        worst = max(eligible, key=lambda r:float(r[criterion]))
        k = int(worst["knot"])
        a = block("i512", k, True)
        end = np.argmin(abs(a.t[1::2]-float(worst["time"])))
        assert abs(a.t[2*end+1]-float(worst["time"])) < 1.e-19
        first = max(0, min(end-4, 504))
        if (k, first) not in found:
            yield criterion, k, first, a
            found.add((k, first))


def integrate(o, obs, pair, grid, name):
    solver = Unpredicted(o)
    meter = Meter(solver)
    old = pair[1]
    fields = obs.fields(old)
    signs = np.packbits(old.d > pair[0].d)
    records, x, masks, changes = [], [], [], []
    for j, t in enumerate(grid):
        pair = solver.trial(old, t, empty)
        validate(o, old, pair)
        tick = perf_counter()
        for r, v, _, fields, flag, R in observe(obs, old, pair, fields):
            r.update(run=name, step=j+1)
            records.append(r)
            x.append(v[:, 98:162])
            masks.append(flag)
            stage = pair[r["stage"]]
            for i in np.flatnonzero(np.unpackbits(flag[0] ^ signs)):
                changes.append(dict(run=name, time=stage.time, stage=r["stage"], row=i, R=R[i],
                                    d=stage.d[i], moving=np.unpackbits(flag[0])[i]))
            signs = flag[0]
        meter.audit += perf_counter()-tick
        old = pair[1]
    return SimpleNamespace(t=np.array([r["time"] for r in records]), x=np.array(x), signs=np.array(masks),
                           changes=changes, rows=records, name=name, cost=meter.cost(), pair=pair,
                           totals=ledger(records, np.zeros(len(work), wide)))


def compare(a, b, location, minimum=8):
    p, q = clocks(a.t, b.t)
    assert len(p) >= minimum
    for i, j in zip(p, q):
        u, v = a.x[i], b.x[j]
        metrics = mismatch(u, v)
        key = metrics["mixed_key"]-established[0]
        parts = split(u[:, key], v[:, key])
        motion, negative, positive = np.unpackbits(a.signs[i] ^ b.signs[j], axis=1).sum(axis=1)
        yield dict(run=a.name, other=b.name, window=location, time=a.t[i], stage=i%2,
                   status=motion, negative=negative, positive=positive,
                   direct_speed=parts["rate_effect"], direct_age=parts["age_effect"],
                   **metrics, **dict(zip(work, a.totals[i]-b.totals[j])))


def main(o):
    obs = Observer(o)
    costs, changes, rows, results = [], [], [], []
    for label, k, first, a in windows():
        anchor = first//32*32
        folder = base/"i512"
        start = folder/(f"anchor{k:03}_{anchor:04}.npz" if anchor else f"k{k-1:03}.npz")
        parent, grant = restore(start, o)
        assert not len(grant)
        if first > anchor:
            warm = integrate(o, obs, parent, a.t[2*anchor+1:2*first:2], label+"_restore")
            parent = warm.pair
            assert np.array_equal(warm.x, a.x[2*anchor:2*first])
            costs.append(dict(run=warm.name, knot=k, first=anchor, **warm.cost))
            rows.extend(warm.rows)
        save(root/("local_"+label), parent, empty)
        original = [parent[1].time, *a.t[2*first+1:2*(first+8):2]]
        levels = []
        for factor, shift in ((1, 0.), (2, 0.), (4, 0.), (8, 0.), (16, 0.), (16, .23)):
            name = label+"_"+str(512*factor)+("q" if shift else "a")
            grid = [t for l, r in zip(original, original[1:]) for t in refine(l, r, factor, shift)]
            p = integrate(o, obs, parent, grid, name)
            if factor == 1:
                assert np.array_equal(p.x, a.x[2*first:2*(first+8)])
            costs.append(dict(run=name, knot=k, first=first, origin=original[0], end=original[-1],
                              dt=peak(np.diff([original[0], *grid])), **p.cost))
            rows.extend(p.rows)
            changes.extend(p.changes)
            if levels:
                results.extend(compare(levels[-1], p, label))
            print(name, k, first, len(p.changes), p.cost["elapsed"], flush=True)
            levels.append(p)
        for p in levels[:-2]:
            results.extend(compare(p, levels[-1], label))
        write(root/"local_stages.csv.gz", rows)
        write(root/"local_cost.csv", costs)
        write(root/"local_switches.csv", changes)
        write(root/"local_samples.csv.gz", results)


if __name__ == "__main__":
    main(ActivationPlane())
