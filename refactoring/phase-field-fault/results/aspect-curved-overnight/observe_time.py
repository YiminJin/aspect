"""Non-publishing endpoint solves on the fine path at requested physical times."""
from copy import copy
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from fe_stream import (ActivationPlane, Coupled, Observer, Meter, base, empty, keys, observe, read,
                       restore, root, validate, write, reaction_bins)
from signals import clocks
from activation_trace import region, trace


def parent(o, name, j):
    """Endpoint j is the accepted parent. Zero denotes the original initial state."""
    folder = base/name
    if j == 0:
        return restore(folder/"start.npz", o)
    block, k = divmod(j-1, 16)
    initial = o.initial_state()
    with np.load(folder/f"parents{block+1:03}.npz") as saved:
        def value(label, key):
            tag = label+key
            x = saved[tag][k]
            if tag+"_i" in saved:
                full = np.zeros_like(getattr(initial, key))
                if key == "birth":
                    full[:] = initial.birth
                full[saved[tag+"_i"]] = x
                return full
            return float(x) if not x.ndim else x

        old = copy(initial)
        for key in vars(initial):
            setattr(old, key, value("p", key))
        g = SimpleNamespace(**{key:value("g", key) for key in ("u", "d", "time")})
    assert np.array_equal(np.isfinite(old.birth), old.theta > 0)
    pending = keys if old.time == trace(name).origin else empty
    return (g, old, None, None), pending


def request(ref, candidate, full):
    """Always request matching starts and ends, following holds, and quiet probes."""
    b, a = trace(ref), trace(candidate)
    direct, _ = clocks(a.t, b.t)
    observed = set(direct.tolist())
    critical = region(a)
    for i in range(len(a.t)):
        if i in observed or (a.first and i == a.first-1):
            continue
        if full or i in critical:
            yield a.t[i]


def write_block(folder, block, rows, fields, costs):
    x, z, masks, d, R = map(np.array, zip(*fields))
    keep = (d.max(axis=0) > 0) | (R.min(axis=0) < 1.e-3)
    np.savez_compressed(folder/f"block{block:03}", x=x, z=z[:, :2], signs=masks, indices=np.flatnonzero(keep),
                        bins=reaction_bins(R), d=d[:, keep], R=R[:, keep].astype(float))
    write(folder/f"cost{block:03}.csv", costs)
    write(folder/f"rows{block:03}.csv.gz", rows)


def destinations(ref, names, tight):
    if tight:
        b = trace(ref)
        requested = {b.t[i//2*2+1] for i in region(b)
                     if i > b.first+1 and any(abs(i-r["first"]) < 7 for r in b.events())}
        for r in b.events():
            i, = b.transitions(r["release"])
            requested.update(b.t[j//2*2+1] for j in range(i-3, i+4))
    else:
        requested = set()
    for name in names:
        full = name.startswith("+")
        token = name.lstrip("+")
        if tight:
            a = trace(token)
            for r in a.events():
                i = r["first"]
                requested.update(a.t[i-3:i+5])
        else:
            requested.update(request(ref, token, full))
    if tight:
        # Repeat the accepted fine pair when the requested observation
        # and its endpoint coincide to the same four ulps as a direct match.
        # A new pair one ulp after that endpoint has no internal clock.
        times = np.array(sorted(requested))
        endpoints = b.t[1::2]
        i, j = clocks(times, endpoints)
        times[i] = endpoints[j]
        requested = set(times)
    return sorted(requested)


def solve_clocks(o, ref, names, tight=False):
    folder = root/("tight" if tight else "at")/ref
    folder.mkdir(exist_ok=True, parents=True)
    b = trace(ref)
    existing = sorted(folder.glob("rows*.csv.gz"))
    clocks = [float(r["time"]) for path in existing for r in read(path) if int(r["stage"])]
    pending = sorted(set(destinations(ref, names, tight))-set(clocks))
    if not pending:
        return
    obs = Observer(o)
    model = copy(o)
    if tight:
        model.tol = o.tol*.1
    solver = Coupled(model)
    meter = Meter(solver)
    order = len(existing)
    buffer, records, costs = [], [], []
    previous = None
    for k, t in enumerate(pending, 1):
        j = int(b.t[1::2].searchsorted(t))
        if previous != j:
            pair, grant = parent(o, ref, j)
            old = pair[1]
            assert old.time == (b.start if not j else b.t[2*j-1])
            f = obs.fields(old)
            previous = j
        assert old.time < t <= b.t[2*j+1]
        solver.incoming_stage = pair[0]
        trial = solver.trial(old, t, grant)
        validate(o, old, trial)
        then = perf_counter()
        for r, x, z, _, mask, R in observe(obs, old, trial, f):
            r.update(step=j, probe=k, parent=old.time, scale=.1 if tight else 1.)
            records.append(r)
            buffer.append((x, z, mask, trial[r["stage"]].d, R))
        meter.audit += perf_counter()-then
        costs.append(dict(start=old.time, time=t, step=j, **meter.cost()))
        if k % 16 == 0 or k == len(pending):
            order += 1
            before = perf_counter()
            write_block(folder, order, records, buffer, costs)
            meter.io += perf_counter()-before
            buffer, records, costs = [], [], []
            print(folder.name, tight, k, len(pending), t, solver.corrections, meter.cost()["elapsed"], flush=True)


if __name__ == "__main__":
    ref, *names = sys.argv[1:]
    tight = "--tight" in names
    solve_clocks(ActivationPlane(), ref, [n for n in names if n != "--tight"], tight)
