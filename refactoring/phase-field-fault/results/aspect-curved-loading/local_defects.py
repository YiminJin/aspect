"""Separate an inherited rate discrepancy from the local defect at the same clock."""
import sys

import numpy as np

from adaptive_ramp import (ActivationPlane, Integrator, base, mismatch, refine, restored,
                           safety, write)
from fe_stream import read, root
from matched_loading import Interval, observations


def inspections(path):
    """All final trials touching a switch plus the worst quiet check in each interval."""
    quiet = []
    for row in path.solves:
        if not row.get("score"):
            continue
        if float(row["score"]) > safety and row["reason"] != "shadow":
            continue
        checks = [path.solves[int(row[k])-1] for k in ("index", "left", "right")]
        if any(int(r["g"])+int(r["e"]) for r in checks):
            yield row
        else:
            quiet.append(row)
    if quiet:
        yield max(quiet, key=lambda r:float(r["score"]))


def resolve(solver, parent, times, n, shift, horizon=None):
    """Extra observations start at the previous microstep. They never enter the grid."""
    cursor = 0
    values = []
    for t in refine(parent.time, times[-1] if horizon is None else horizon, n, shift):
        while times[cursor] < t:
            values.append(solver.solve(parent, times[cursor], "local_probe").x)
            cursor += 1
            if cursor == len(times):
                return np.array(values)
        parent = solver.solve(parent, t, "local_reference")
        if times[cursor] == t:
            values.append(parent.x)
            cursor += 1
            if cursor == len(times):
                break
    assert cursor == len(times)
    return np.array(values)


def repeat(plane, name, k):
    folder = root/"defect"/name
    folder.mkdir(parents=True, exist_ok=True)
    label = f"{k:03}"
    if (folder/f"cost{label}.csv").exists():
        return
    path = Interval(name, k)
    solver = Integrator(plane)
    rows, fields = [], []
    with np.load(base/name/f"samples{label}.npz") as data:
        trial_x = data["x"]
    for r in inspections(path):
        start, end = float(r["start"]), float(r["end"])
        i = path.t.searchsorted(start, side="right")
        j = path.t.searchsorted(end, side="right")
        assert path.t[j-1] == end and j-i in (2, 4)
        assert i%2 == 0 and (i == 0 or path.t[i-1] == start)
        initial = solver.initial(restored(path.state(i//2), plane))
        assert initial.time == start
        times = path.t[i:j]
        aligned = resolve(solver, initial, times, 4, 0.)
        shifted = resolve(solver, initial, times, 16, .31)
        original = trial_x[2*int(r["index"])-1]
        coarse = mismatch(original, shifted[-1])
        for m, t in enumerate(times):
            spread = mismatch(aligned[m], shifted[m])
            fields.append(shifted[m])
            rows.append(dict(run=name, knot=k, index=r["index"], start=start, end=end, time=t,
                             stage=m%2, reason=r["reason"], estimator=r["mixed"],
                             coarse=coarse["mixed"], spread=spread["mixed"], spread_f=spread["force"],
                             **mismatch(path.x[i+m], shifted[m])))
    if rows:
        solver.store(folder, label)
        np.savez_compressed(folder/f"local{label}", x=fields)
        write(folder/f"differences{label}.csv.gz", rows)
    write(folder/f"cost{label}.csv", [dict(tested=len(rows), **solver.meter.cost())])
    print(name, k, len(rows), solver.meter.cost()["attempts"], max(float(r["mixed"]) for r in rows),
          max(float(r["spread"]) for r in rows), flush=True)


def decomposition(name, k, ref):
    """Signed terms at the station controlling the trajectory's mixed norm."""
    path = Interval(name, k)
    samples = observations(Interval(ref, k))
    folder = root/"defect"/name
    rows = read(folder/f"differences{k:03}.csv.gz")
    local = np.load(folder/f"local{k:03}.npz")["x"]
    for r, value in zip(rows, local, strict=True):
        t = float(r["time"])
        i = path.t.searchsorted(t)
        assert path.t[i] == samples[t].time == t
        x, y = path.x[i], samples[t].x
        delta = mismatch(x, y)
        j = delta["mixed_key"]-1154
        rate, refined, control = x[-1, j], value[-1, j], y[-1, j]
        yield dict(other=ref, total=delta["mixed"], key=delta["mixed_key"],
                   rate=rate, local=rate-refined, incoming=refined-control, control=control, **r)


if __name__ == "__main__":
    plane = ActivationPlane()
    name, first, last = sys.argv[1:]
    for k in range(int(first), int(last)+1):
        repeat(plane, name, k)
