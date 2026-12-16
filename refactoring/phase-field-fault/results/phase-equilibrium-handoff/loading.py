"""Virgin prescribed-slip histories, reversible cycles and native transfer states."""
import csv
from pathlib import Path
import resource
import shutil
import sys
import time

import numpy as np

from phase import (C, G, Profile, frozen, higher, initial, maximum, measures, precision,
                   save, target)
from checks import actions, face_readings, warm_start


def run_name(space, n, steps=32, order=8, walls=4, radius=1.4):
    return f"{space}-{n}-{steps}-{order}-{walls}-{radius}"


def cases():
    for space in ("uniform", "Q2"):
        for n in (8, 16, 32, 64, 128, 192, 256):
            yield space, n, 32, 8, 4, 1.4
        for steps in (8, 16, 64, 128):
            yield space, 64, steps, 8, 4, 1.4
        for order in (4, 12):
            yield space, 64, 32, order, 4, 1.4
        for walls in (3, 6):
            yield space, 64, 32, 8, walls, 1.4
        for n in (16, 64):
            yield space, n, 32, 8, 4, 1.9
        # Shift the outer cell relative to the tip of the free interval.
        for n in (48, 112, 240):
            yield space, n, 32, 8, 4, 1.4


def archive(path, s, state, parent, absolute, travel):
    """Save both the true phase obstacle and the converged native values."""
    np.savez_compressed(path, D=state["D"], lower=parent, U=state["U"], T=state["t"],
                        r=s.ell*s.x, weights=s.weights, edges=s.ell*s.nodes, t=state["stress"],
                        A=state["A"], absolute=absolute, travel=travel, phase_rows=state["R"])


def cycle(s, loaded):
    """Check the accepted obstacle along an independent unload and reload branch."""
    parent = loaded
    baseline = measures(s, loaded)
    work = precision(0.)
    for factor in (.9, .5, 0., .5, .9, 1., 1.0001, 1.01):
        lower = parent["D"]
        state, test = s.advance(lower, target*precision(str(factor)), lower)
        change = maximum(state["D"]-loaded["D"])
        assert (change == 0) if factor <= 1 else (change > 0)
        work += (state["t"]+parent["t"])*(state["U"]-parent["U"])/2
        data = measures(s, state)
        spring_only = work-(data["surface"]-baseline["surface"]+data["spring"]-baseline["spring"])
        wall_work = work+s.length*(state["t"]**2-loaded["t"]**2)/(2*G)
        error = wall_work-sum(data[k]-baseline[k] for k in ("surface", "bulk", "spring"))
        assert abs(error-spring_only+data["variance"]-baseline["variance"]) < 1.e-9
        if factor <= 1:
            assert abs(error) < 1.e-9
        yield dict(factor=factor, change=change, work=work, wall_work=wall_work,
                   spring_only=spring_only, defect=error, **data, **test)
        parent = state


def path(folder, case):
    space, n, steps, order, walls, radius = case
    name = run_name(*case)
    start = time.perf_counter()
    s = Profile(n, space, order, walls)
    previous = lower = frozen(np.zeros(s.count, precision))
    shear = np.zeros_like(s.x, precision)
    absolute = shear.copy()
    work = travel = precision(0.)
    last = 0.
    reaction = C
    checks, loading = [], []
    for i in range(1, steps+1):
        U = target*i/steps
        if i == 1:
            guess = initial(s, U, radius) if n<=32 else warm_start(s, U, radius)
        else:
            guess = 2*lower-previous
        state, test = s.advance(lower, U, guess)
        work += (reaction+state["t"])*(U-last)/2
        absolute += abs(state["A"]-shear)
        travel += abs(U-last)
        checks.append(test)
        measures_now = measures(s, state)
        if name == run_name(space, 64):
            loading.append(dict(step=i, work=work, **measures_now, **test))
        previous, lower = lower, state["D"]
        last, reaction, shear = U, state["t"], state["A"]

    duration = time.perf_counter()-start
    wall_work = work+s.length*reaction**2/(2*G)
    summary = dict(name=name, space=space, n=n, steps=steps, order=order, walls=walls, radius=radius,
                   **measures_now, work=work, wall_work=wall_work,
                   defect=wall_work-sum(measures_now[k] for k in ("surface", "bulk", "spring")),
                   min_change=min(row["min_increment"] for row in checks),
                   reaction_work=sum(abs(row["reaction_work"]) for row in checks),
                   iterations=sum(row["iterations"] for row in checks),
                   seconds=duration, MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    for field in ("kkt", "free", "wrong", "replay"):
        summary[field] = max(row[field] for row in checks)
    save(folder, "loaded", [summary])
    save(folder, "faces", list(face_readings(s, state)))
    archive(folder/"parent.npz", s, state, previous, absolute, travel)
    if loading:
        save(folder, "loading", loading)
        save(folder, "cycle", list(cycle(s, state)))
        save(folder, "actions", list(actions(s, lower, target, "loaded")))
    if name == run_name(space, n) and n in (32,64,128,256):
        # Continue the increasing branch independently of the cycle.
        step = (higher-target)/16
        for j in range(1, 17):
            guess = lower+(lower-previous)*(step/(target/steps) if j==1 else 1.)
            state, test = s.advance(lower, target+j*step, guess)
            previous, lower = lower, state["D"]
        save(folder, "higher", [dict(**measures(s, state), **test)])
    print(name, float(summary["T_MPa"]), float(summary["defect"]), duration, flush=True)


def collect(root):
    """Keep one native history of each kind and compact path and row diagnostics."""
    out = root/"data"
    summaries = {}
    for case in cases():
        name = run_name(*case)
        folder = root/"sections"/name
        for key in ("loaded", "higher", "faces", "actions", "loading", "cycle"):
            file = folder/(key+".csv")
            if file.is_file():
                with file.open() as stream:
                    records = [dict(name=name, **{k:v for k,v in r.items() if k!="name"})
                               for r in csv.DictReader(stream)]
                summaries.setdefault(key, []).extend(records)
        if name == run_name(case[0], 64):
            shutil.copyfile(folder/"parent.npz", out/(case[0]+".npz"))

    by_name = {r["name"]:r for r in summaries["loaded"]}
    assert len(by_name) == len(list(cases()))
    for space in ("uniform", "Q2"):
        fine = by_name[run_name(space, 256)]
        for field, ref, tolerance in (("peak", .25, 1.e-6), ("T_MPa", 57.019733, 1.e-5),
                                      ("support_mm",119.09364,.25), ("c_um_MPa",.727622,1.e-6),
                                      ("upper_um_MPa",.849664,1.e-6)):
            assert abs(float(fine[field])-ref)<tolerance
        assert float(fine["demand"]) < 1
        errors = [float(by_name[run_name(space, 64, count)]["defect"]) for count in (8,16,32,64,128)]
        assert all(3.9 < a/b < 4.1 for a,b in zip(errors, errors[1:]))
        for n in (16,64):
            a,b = [by_name[run_name(space, n, radius=w)] for w in (1.4,1.9)]
            assert abs(float(a["T_MPa"])-float(b["T_MPa"])) < 1.e-9
    assert all(float(r["demand"])>1 for r in summaries["higher"])
    for name, rows in summaries.items():
        save(out, name, rows)


if __name__ == "__main__":
    base = Path(sys.argv[1])
    if sys.argv[2:] == ["collect"]:
        collect(base)
        sys.exit(0)
    # Optional partition number and count for independent one-thread jobs.
    start, stride = map(int, sys.argv[2:]) if len(sys.argv)>2 else (0, 1)
    for case in list(cases())[start::stride]:
        folder = base/run_name(*case)
        folder.mkdir(parents=True)
        path(folder, case)
