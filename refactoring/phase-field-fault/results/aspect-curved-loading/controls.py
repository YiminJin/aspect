"""Archive-only grouping and equal-clock FE controls for the isolated loading switch."""
from itertools import groupby, product
import sys

import numpy as np

from adaptive_ramp import ActivationPlane, Observer, Loading, baseline, refine, restored, write
from fe_stream import read, root
from local_loading import integrate
from experiment import same
from signals import mismatch

replay = baseline/"data/replay"
request, = read(replay/"loading_clock.csv")
a, b = float(request["start"]), float(request["end"])
c = b+(b-a)


def episodes():
    samples = [r for r in read(baseline/"data/load_samples.csv.gz")
               if r["run"] == "i256" and r["other"] == "i512"]
    assert len(samples) == 13741 and np.all(np.diff([float(r["time"]) for r in samples]) > 0)
    changes = [r for r in read(baseline/"data/load_changes.csv.gz") if r["run"] == "i256"]
    result = []
    for fail, seq in groupby(enumerate(samples), lambda item: float(item[1]["mixed"]) > 1):
        if fail:
            group = list(seq)
            i, first = group[0]
            before = float(samples[i-1]["time"])
            switches = [r for r in changes if before < float(r["time"]) <= float(first["time"])]
            assert switches and all(int(r["mixed_key"]) in (1154, 1217) for _, r in group)
            result.append(dict(previous=before, first=first["time"], last=group[-1][1]["time"],
                               changes=len(switches), same=sum(int(r["status"]) == 0 for _, r in group),
                               count=len(group), worst=max(float(r["mixed"]) for _, r in group)))
    assert [r["count"] for r in result] == [3, 19, 5, 13, 4]
    assert sum(r["same"] for r in result) == 43
    return result


def adaptive(plane, parent):
    folder = root/"isolated"
    loading = Loading(plane, folder, "all")
    loading.interval(parent, "001", [b], False)
    tested = [r for r in loading.trials if "score" in r]
    assert tested[0]["mixed"] > 7 and tested[0]["g"]+tested[0]["e"] > 0
    assert sum(r["accepted"] for r in loading.trials) > 2
    print("Adaptive checks", [(r["depth"], float(r["mixed"])) for r in tested])


def delayed(plane, parent):
    """Force a late notification in this test only. The two FE proposals are ordinary."""
    folder = root/"delayed"
    trial = Loading(plane, folder, "screen")
    trial.label = "001"
    trial.current = trial.initial(parent)
    before = trial.solve(trial.current, b, "proposal")
    after = trial.solve(before, c, "proposal")
    after.changed = True
    rebuilt = trial.resolve(before, after, False)
    assert after.row["discard"] and rebuilt.row["kind"] == "rollback"
    corrected = restored(root/"isolated/k001.npz", plane)
    same(trial.current.pair, corrected)
    fresh = trial.solve(trial.initial(corrected), c, "restart")
    same(rebuilt.pair, fresh.pair)
    trial.store(folder, trial.label)
    write(folder/"cost001.csv", [trial.meter.cost()])
    print("Delayed warning, correction and restored next proposal", mismatch(rebuilt.x, after.x))


def refined(plane, parent, shift):
    """Independent placements to measure the resolution of the compact comparator."""
    run = "compactShift" if shift else "compactAligned"
    fine = integrate(plane, Observer(plane), parent, list(refine(a, b, 128, shift)), run)
    assert len(fine.t) == 2*(128+int(shift > 0))
    write(root/f"{run}_checks.csv.gz", fine.rows)
    write(root/f"{run}_cost.csv", [dict(run=run, **fine.cost)])
    np.savez_compressed(root/run, time=fine.t, x=fine.x, masks=fine.signs)


def controls(plane, parent):
    observer = Observer(plane)
    costs = []
    traces = {}

    def solve(label, grid):
        path = integrate(plane, observer, parent, grid, label)
        assert max(r["ratio"] for r in path.rows) < 1
        costs.append(dict(run=label, **path.cost))
        write(root/f"{label}_checks.csv.gz", path.rows)
        return path

    for n in (1, 2, 8, 32):
        grid = [*refine(a, b, n), *[b+i*(b-a) for i in range(1, 49)]]
        path = solve(f"tail{n}", grid)
        traces[n] = tuple(x[2*n-1:] for x in (path.t, path.x, path.signs))
        np.savez_compressed(root/f"tail{n}.npz", t=traces[n][0], x=traces[n][1], signs=traces[n][2])
        print(n, path.cost["attempts"], path.cost["factors"], path.cost["elapsed"], flush=True)
    clocks, x, masks = traces[32]
    samples = []
    for n in (1, 2, 8):
        times, signals, flags = traces[n]
        assert np.array_equal(clocks, times) and np.array_equal(masks[:, 0], flags[:, 0])
        for i, t in enumerate(times):
            samples.append(dict(pieces=n, time=t, stage=1-i%2, **mismatch(signals[i], x[i])))
    retries = []
    assert c == clocks[2]
    for n, m in product((1, 2, 8), (1, 2)):
        if m == 1:
            other = traces[n][1][2]
        else:
            other = solve(f"later{n}", [*refine(a, b, n), *refine(b, c, m)]).x[-1]
        retries.append(dict(first=n, second=m, time=c, **mismatch(other, x[2])))
    assert abs(retries[1]["mixed"]-8.143) < .001 and abs(retries[2]["mixed"]-.714) < .001
    write(root/"groups.csv", episodes())
    write(root/"tail.csv.gz", samples)
    write(root/"retry.csv", retries)
    write(root/"control_cost.csv", costs)


if __name__ == "__main__":
    model = ActivationPlane()
    initial = restored(replay/"loading_pair.npz", model)
    assert initial[1].time == a
    if "adaptive" in sys.argv:
        adaptive(model, initial)
    elif "delayed" in sys.argv:
        delayed(model, initial)
    elif "fine" in sys.argv:
        refined(model, initial, float(sys.argv[-1]))
    else:
        controls(model, initial)
