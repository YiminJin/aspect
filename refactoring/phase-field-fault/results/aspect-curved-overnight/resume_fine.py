"""Restore a completed 128-pair checkpoint, charging the failed tail to the new run."""
import sys
from time import perf_counter

import numpy as np

from fe_stream import ActivationPlane, base, root, read, restore, write
from time_paths import PathRun, reference_grid, offsets


def resume(o, name):
    source, code = name.split("_")
    previous = root/"failed"/name
    path = sorted(previous.glob("state*.npz"))[-1]
    step = int(path.stem[5:])
    assert step % 128 == 0
    run = PathRun(o, name, source, 0, True)
    grid = reference_grid(source, run.old.time, int(code[1:]), offsets[code[0]], .25e-12)
    for key in ("event.csv", "low.npz", "high.npz", "rejected.npz"):
        if (previous/key).is_file():
            (run.folder/key).hardlink_to(previous/key)
    for checkpoint in previous.glob("state*.npz"):
        (run.folder/checkpoint.name).hardlink_to(checkpoint)
    for block in range(1, step//16+1):
        for stem in ("rows%03d.csv.gz", "parents%03d.npz", "block%03d.npz", "cost%03d.csv"):
            filename = stem % block
            (run.folder/filename).hardlink_to(previous/filename)
        rows = read(previous/("rows%03d.csv.gz" % block))
        run.clocks.extend(float(r["time"]) for r in rows[1::2])
    run.previous, run.pending = restore(path, o)
    g, run.old, rg, run.rows = run.previous
    run.solver.incoming_stage = g
    run.f = run.observer.fields(run.old, True)
    run.block = step//16
    assert run.old.time == run.clocks[-1] and not len(run.pending)
    clocks = [t for t in run.clocks if t != run.old.birth[1056]]
    assert clocks == list(grid[:len(clocks)])
    cost, = read(sorted(previous.glob("cost*.csv"))[-1])
    completed, = read(previous/("cost%03d.csv" % run.block))
    for dst, src in (("pairs", "attempts"), ("corrections", "factors"), ("iterations", "evaluations")):
        setattr(run.solver, dst, int(cost[src]))
    for key in ("assembly", "factor", "backsolve"):
        setattr(run.solver, key, float(cost[key]))
    run.meter.start -= float(cost["elapsed"])
    run.meter.audit += float(cost["audit"])
    run.meter.io += float(cost["io"])
    record = {key:float(cost[key])-float(completed[key]) for key in
              ("step", "attempts", "factors", "elapsed", "audit")}
    write(run.folder/"resume.csv", [dict(recovered=step, **record)])
    print(name, step, record, flush=True)
    run.run(grid[len(clocks):])


if __name__ == "__main__":
    resume(ActivationPlane(), sys.argv[1])
