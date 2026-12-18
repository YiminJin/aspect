"""Certify the reviewed native paths and reproduce the internal reference first."""
from pathlib import Path
import sys
import time

import numpy as np

here = Path(__file__).resolve().parent
prior = here.parent/"initial-state-identifiability"
sys.path.insert(0, str(prior))
from hypotheses import root, case, history, keys, loading, offsets
from match import fingerprint
from native import save, table, ell
from restart import chronology
from contrast import role

assert __debug__
data = root/"data"
archive = Path(sys.argv[2]).resolve()
assert root != archive
for name in ("driver/coupled.py", "driver/verify_history.py", "archive", "data/frozen.csv"):
    assert (root/name).read_bytes() == (archive/name).read_bytes()
assert (data/"frozen.csv").read_bytes() == (prior/"data/frozen.csv").read_bytes()
original = {(r["grid"], r["model"]):r for r in table(prior/"data/paths.csv")}
assert len(original) == 43


def inputs(grid, model):
    record = original[grid, model]
    mode = record["mode"]
    spec = case(grid, mode, record["k" if mode == "I" else "z"])
    assert role(record, offsets()) == model
    if mode == "P":
        return spec, loading.history(archive, spec), spec
    return spec, *history(spec)


def internal(o, state):
    """Integrate the linear station interpolant exactly, including partial panels."""
    x = o.s/ell
    def mean(values, a, b):
        points = np.r_[a, x[(x > a) & (x < b)], b]
        return np.trapezoid(np.interp(points, x, values), points)/(b-a)

    row = {}
    for prefix, v in (("",state.travel), ("U",state.slip)):
        values = v.astype(float)
        row[prefix+"M"] = mean(values, 2., 2.5)
        row[prefix+"W"] = np.interp(1.5, x, values)
        row[prefix+"A"] = mean(values, 1.45, 1.55)
    return row


def verify(grid, model, markers, brackets):
    start = time.process_time()
    spec, source, written = inputs(grid, model)
    files = sorted(source.glob("step*.npz"))
    meta = fingerprint(spec, source, written, files)
    assert all(str(v) == original[grid, model][k] for k,v in meta.items())
    o = spec.plane()
    assert o.nx == spec.width*spec.grid+spec.shift and o.ny == 4*spec.grid
    assert abs(o.nx*o.x.h-spec.width*ell) < 1.e-15 and abs(o.ny*o.y.h-4*ell) < 1.e-15
    old = loading.restore(written,source.parent.parent/"work"/written.name/"start.npz")[0]
    assert loading.same(old,loading.State.initial(o))
    queue = chronology(source.parent.parent, written)
    assert queue["steps"] == len(files) and not any(queue[k] for k in ("remaining","release","rejected"))
    events = table(source/"events.csv")
    assert len(events) == len(brackets) == float(original[grid, model]["entries"])
    for event, ref in zip(events, brackets):
        assert all(float(event[k]) == float(ref[k]) for k in ("step","row","column","lo","hi","proposed"))
    samples = []
    times = [float(r["clock"]) for r in table(source/"audit.csv")][1::2]
    for tick in (60,65,70):
        ref = markers["u"+str(tick)]
        left, right = map(float, (ref["left"], ref["right"]))
        i = times.index(right)
        a,b = [loading.read(files[j])[1] for j in (i-1,i)]
        assert spec.T <= left == a.time and b.time == right
        alpha = (tick*1.e-6-a.slip[0])/(b.slip[0]-a.slip[0])
        assert 0 < alpha <= 1 and abs(alpha-float(ref["alpha"])) < 1.e-12
        lo,hi = internal(o,a),internal(o,b)
        values = {k:float(lo[k]+alpha*(hi[k]-lo[k])) for k in lo}
        values["time"] = float(left+alpha*(right-left))
        assert max(abs(v-float(ref[k])) for k,v in values.items()) < 1.e-16
        samples.append(values)
    increments = {k:samples[-1][k]-samples[0][k] for k in samples[0]}
    if (grid,model) == ("3","base"):
        print(increments,flush=True)
        for k,value in zip(("time","M","W"),(3.990641,2.007188,5.644217)):
            assert abs(increments[k]*1.e6-value) < .5e-6
    return dict(grid=grid,model=model,**meta,entries=len(events),**increments,
                cpu=time.process_time()-start)


if __name__ == "__main__":
    markers = table(prior/"data/markers.csv")
    brackets = table(prior/"data/brackets.csv")
    for grid in sys.argv[3:] or keys:
        results = []
        for g,model in original:
            if g == grid:
                def subset(rows):
                    return [r for r in rows if (r["grid"],r["model"]) == (grid,model)]
                results.append(verify(grid,model,{r["tag"]:r for r in subset(markers)},
                                      [r for r in subset(brackets) if r["side"] == "lo"]))
        save(root/f"internal-{grid}.csv",results)
        print(grid,len(results),flush=True)
