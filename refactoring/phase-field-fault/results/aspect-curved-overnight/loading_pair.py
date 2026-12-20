"""Replay just one difficult incoming TR-BDF2 pair, changing only its subdivisions."""
from pathlib import Path
import sys

import numpy as np

from fe_stream import ActivationPlane, Observer, empty, read, refine, restore, root, save, write
from local_loading import compare, integrate
from signals import block


def prepare(plane, observer):
    tests = [r for r in read(root/"local_samples.csv.gz")
             if r["run"] == "mixed_512a" and r["other"] == "mixed_1024a"]
    clock = float(max(tests, key=lambda r:float(r["mixed"]))["time"])
    parent, _ = restore(root/"local_mixed.npz", plane)
    loc, = [r for r in read(root/"local_cost.csv") if r["run"] == "mixed_512a"]
    a = block("i512", int(loc["knot"]), True)
    first, end = int(loc["first"]), int(np.argmin(abs(a.t[1::2]-clock)))
    assert a.t[2*end+1] == clock
    if first < end:
        restored = integrate(plane, observer, parent, a.t[2*first+1:2*end:2], "restart")
        assert np.array_equal(restored.x, a.x[2*first:2*end])
        parent = restored.pair
        write(root/"restart_stages.csv.gz", restored.rows)
        write(root/"restart_cost.csv", [restored.cost])
    assert parent[1].time == a.t[2*end-1]
    save(root/"loading_pair", parent, empty)
    write(root/"loading_clock.csv", [dict(start=parent[1].time, end=clock)])


def solve(plane, observer, source, levels):
    trial, grant = restore(source/"loading_pair.npz", plane)
    request, = read(source/"loading_clock.csv")
    start, end = float(request["start"]), float(request["end"])
    assert start == trial[1].time and not len(grant)
    costs, events, stages, differences = [], [], [], []
    paths = {}
    for n in levels:
        for shift in ((0., .23) if n >= 4 else (0.,)):
            name = ("q" if shift else "a")+str(n)
            grid = list(refine(start, end, n, shift))
            run = integrate(plane, observer, trial, grid, name)
            stages.extend(run.rows)
            events.extend(run.changes)
            paths[name] = run
            costs.append(dict(run=name, pieces=n, shift=shift, start=start, end=end,
                              maximum_step=max(np.diff([start, *grid])), **run.cost))
            pairs = []
            if shift:
                pairs.append(paths["a"+str(n)])
            elif n > 1:
                pairs.append(paths["a"+str(n//2)])
            if n == levels[-1] and shift:
                pairs.extend(p for p in paths.values() if p.name.startswith("a") and p.name != pairs[0].name)
            for a in pairs:
                measures = list(compare(a, run, "pair", 1))
                differences.extend(measures)
                m = measures[-1]
                print(m["run"], name, len(measures), m["time"], m["force"], m["speed"],
                      m["mixed"], m["tight"], flush=True)
    return costs, events, stages, differences


if __name__ == "__main__":
    o = ActivationPlane()
    obs = Observer(o)
    if "--prepare" in sys.argv:
        prepare(o, obs)
        result = solve(o, obs, root, [2**i for i in range(10)])
        for key, table in zip(("cost", "switches", "stages", "comparisons"), result):
            write(root/f"one_{key}.csv.gz", table)
    else:
        folder = Path(__file__).resolve().parent/"data/replay"
        costs, switches, records, measures = solve(o, obs, folder, [1, 2])
        point, = measures
        assert point["force"] < 822 and point["speed"] > 1.e-8 and point["mixed"] > 1
        assert len(records) == 6 and max(r["ratio"] for r in records) < 1
