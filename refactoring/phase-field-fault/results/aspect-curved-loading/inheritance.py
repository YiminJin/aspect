"""Replay the largest every-step discrepancy on identical grids from two earlier histories."""
from shutil import copyfile
import sys

import numpy as np

from adaptive_ramp import ActivationPlane, Integrator, here, mismatch, refine, restored, write
from audit_archive import certified
from fe_stream import read, root
from matched_loading import Interval, observations

folder = here/"data/replay"
names = ("iAll", "iDeep")


def prepare():
    records = read(root/"resolved_matched.csv.gz")
    worst = max((r for r in records if (r["run"], r["other"]) == names), key=lambda r:float(r["mixed"]))
    t, k = float(worst["time"]), int(worst["knot"])
    a, b = [Interval(n, k) for n in names]
    start = max(u for u in a.endpoints.keys() & b.endpoints.keys() if u < t)
    native = {}
    for path, sample in ((a, a.sample(a.t.searchsorted(t))), (b, observations(b)[t])):
        assert sample.time == t
        copyfile(path.state(1+path.endpoints[start]//2), folder/(path.name+".npz"))
        native[path.name] = sample.x
    np.savez_compressed(folder/"native.npz", start=start, time=t, **native)


def test(n):
    model = ActivationPlane()
    trial = Integrator(model)
    native = np.load(folder/"native.npz")
    t, start = float(native["time"]), float(native["start"])
    parents = {name:trial.initial(restored(folder/(name+".npz"), model)) for name in names}
    assert all(s.time == start for s in parents.values())
    destination = root/f"histories{n}"
    destination.mkdir(exist_ok=True)
    rows, changes = [], []
    for shift in (0., .31):
        results = {}
        for name, parent in parents.items():
            for clock in refine(start, t, n, shift):
                step = trial.solve(parent, clock, "suffix")
                previous = parent.moving
                for i in (0, 1):
                    current = trial.masks[i-2][0]
                    for j in np.flatnonzero(np.unpackbits(previous ^ current)):
                        changes.append(dict(run=name, start=trial.receipts[-2]["time"] if i else parent.time,
                                            end=trial.receipts[i-2]["time"], row=j, shift=shift,
                                            moving=np.unpackbits(current)[j]))
                    previous = current
                parent = step
            assert parent.time == t
            results[name] = parent.x
        i = mismatch(native["iAll"], native["iDeep"])["mixed_key"]-1154
        x, y = native["iAll"][-1, i], native["iDeep"][-1, i]
        u, v = results["iAll"][-1, i], results["iDeep"][-1, i]
        r = dict(pieces=n, shift=shift, start=start, time=t, native=x-y, first=x-u, last=v-y,
                 history=u-v, first_gap=mismatch(native["iAll"], results["iAll"])["mixed"],
                 last_gap=mismatch(native["iDeep"], results["iDeep"])["mixed"],
                 **mismatch(results["iAll"], results["iDeep"]))
        rows.append(r)
        print(n, shift, start, t, r["mixed"], x-y, u-v, x-u, v-y, flush=True)
    trial.store(destination, "001")
    write(destination/"samples.csv", rows)
    write(destination/"changes.csv", changes)
    write(destination/"cost.csv", [trial.meter.cost()])
    write(destination/"audit.csv", [certified("histories"+str(n), destination/"stages001.csv.gz")])


if __name__ == "__main__":
    if "--prepare" in sys.argv:
        prepare()
    test(int(sys.argv[-1]))
