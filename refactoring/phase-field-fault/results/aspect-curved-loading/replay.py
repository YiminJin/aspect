"""Restore a missed proposal without reconstructing the full loading ramp."""
from shutil import copyfile
import sys

from adaptive_ramp import ActivationPlane, Integrator, base, here, mismatch, restored, write
from audit_archive import certified
from fe_stream import read, root
from local_defects import resolve

evidence = here/"data/replay"


def prepare():
    """Choose a counterexample only after screening has finished."""
    folder = base/"iScreen"
    rows = [dict(knot=k, **r) for k in range(82, 87)
            for r in read(folder/f"trials{k:03}.csv.gz") if r.get("reason") == "shadow"]
    r = max(rows, key=lambda x:float(x["mixed"]))
    evidence.mkdir(exist_ok=True)
    assert int(r["parent"]) > 0
    copyfile(folder/f"state{r['knot']:03}_{r['parent']}.npz", evidence/"parent.npz")
    write(evidence/"request.csv", [r])


def run():
    request, = read(evidence/"request.csv")
    plane = ActivationPlane()
    solve = Integrator(plane)
    start = solve.initial(restored(evidence/"parent.npz", plane))
    assert start.time == float(request["start"])
    end = float(request["end"])
    full = solve.solve(start, end, "whole")
    first = solve.solve(start, (start.time+end)/2, "half")
    second = solve.solve(first, end, "half")
    estimate = mismatch(full.x, second.x)
    assert not full.changed and estimate["mixed"] > 1
    assert abs(estimate["mixed"]-float(request["mixed"])) < 1.e-6
    print("No moving-row change, full versus halves", estimate["mixed"], estimate["mixed_key"])
    if "--short" in sys.argv:
        return
    times = [full.pair[0].time, end]
    aligned = resolve(solve, start, times, 32, 0.)
    shifted = resolve(solve, start, times, 32, .31)
    samples = []
    for i, t in enumerate(times):
        for label, x in (("whole", solve.signals[i]), ("aligned", aligned[i])):
            samples.append(dict(run=label, time=t, **mismatch(x, shifted[i])))
    samples.append(dict(run="halves", time=end, **mismatch(second.x, shifted[1])))
    folder = root/"missed"
    folder.mkdir(exist_ok=True)
    solve.store(folder, "001")
    write(folder/"cost.csv", [solve.meter.cost()])
    write(folder/"samples.csv", samples)
    write(folder/"audit.csv", [certified("missed", folder/"stages001.csv.gz")])
    for r in samples:
        print(r["run"], r["time"], r["mixed"], r["speed"], r["force"])


if __name__ == "__main__":
    if "--prepare" in sys.argv:
        prepare()
    run()
