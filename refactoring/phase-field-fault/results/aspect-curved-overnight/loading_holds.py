"""Check the two late held-row exceptions on both ramp parents, including the original g."""
from time import perf_counter
import numpy as np

from fe_stream import (ActivationPlane, Meter, Observer, Unpredicted, base, empty, observe, read,
                       refine, restore, root, validate, write)
from signals import block, mismatch


def solve(o, obs, old, grid, records, tag):
    solver = Unpredicted(o)
    meter = Meter(solver)
    fields = obs.fields(old)
    stages = []
    for time in grid:
        pair = solver.trial(old, time, empty)
        validate(o, old, pair)
        start = perf_counter()
        for r, x, _, fields, _, R in observe(obs, old, pair, fields):
            records.append(dict(r, run=tag))
            s = pair[r["stage"]]
            stages.append((s.time, s.d, R, x[:, 98:162]))
        meter.audit += perf_counter()-start
        old = pair[1]
    return old, stages, meter.cost()


def inspect(o, obs, n, end, selected, stages, costs):
    k, = {int(r["knot"]) for r in selected}
    rows = np.array([int(r["row"]) for r in selected])
    a = block("i256", k, True)
    i = int(a.t.searchsorted(end))
    assert i%2 and a.t[i] == end
    start, g = a.t[i-2:i]
    # Reconstructing the midpoint from rounded endpoints can shift it by one ulp.
    # Use the original loading lattice for the two-piece control on both parents.
    fine = block("i512", k, True)
    left = int(fine.t.searchsorted(start))
    native = fine.t[left+2:left+5:2]
    assert fine.t[left] == start and native[-1] == end
    for source in ("i256", "i512"):
        b = block(source, k, True)
        j = int(np.argmin(abs(b.t[1::2]-start)))+1
        assert b.t[2*j-1] == start
        first = j//32*32
        path = f"anchor{k:03}_{first:04}.npz" if first else f"k{k-1:03}.npz"
        parent = restore(base/source/path, o)[0][1]
        if first < j:
            name = f"{source}_{n}_prior"
            parent, restored, cost = solve(o, obs, parent, b.t[2*first+1:2*j:2], stages, name)
            assert np.array_equal([r[-1] for r in restored], b.x[2*first:2*j])
            costs.append(dict(run=name, **cost))
        for pieces, offset in ((1, 0.), (2, 0.), (8, 0.), (32, 0.), (128, 0.), (128, .23)):
            name = f"{source}_{n}_{pieces}"+("q" if offset else "a")
            grid = list(native) if pieces == 2 else list(refine(start, end, pieces, offset))
            if pieces >= 8:
                grid = sorted(grid+[g])
            final, values, cost = solve(o, obs, parent, grid, stages, name)
            costs.append(dict(run=name, **cost))
            if (source == "i256" and pieces == 1) or (source == "i512" and pieces == 2):
                assert np.array_equal(values[-1][-1], b.x[2*(j+pieces)-1])
            for row in rows:
                at_g = next((r for r in values if r[0] == g), None)
                d = np.r_[parent.d[row], [r[1][row] for r in values]]
                delta = np.diff(d)
                pos = np.flatnonzero(delta > 0)
                last = values[pos[-1]][0] if len(pos) else start
                yield dict(run=name, source=source, row=row, pieces=pieces, shift=offset, start=start,
                           g=g, end=end, R=values[-1][2][row], d=final.d[row], last=last,
                           growth=d[-1]-d[0], final_growth=delta[-1], moving=len(pos),
                           after_g=d[-1]-at_g[1][row] if at_g else "",
                           Rg=at_g[2][row] if at_g else "",
                           **mismatch(values[-1][-1], a.x[i]))
            print(name, cost["attempts"], cost["elapsed"], flush=True)


if __name__ == "__main__":
    samples = read(root/"loading_rows.csv.gz")
    late = sorted({float(r["time"]) for r in samples if float(r["time"]) > 1.e-6})
    plane = ActivationPlane()
    observer = Observer(plane)
    results, checks, costs = [], [], []
    for index, t in enumerate(late):
        chosen = [r for r in samples if float(r["time"]) == t]
        results.extend(inspect(plane, observer, index, t, chosen, checks, costs))
        write(root/"held_comparison.csv.gz", results)
        write(root/"held_stages.csv.gz", checks)
        write(root/"held_cost.csv", costs)
