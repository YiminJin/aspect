"""Reproduce the old sign failures and measure the interior solve at fixed parent."""
from types import SimpleNamespace

import numpy as np

from cases import configuration, full_plane, prior, root, source, table
from native_checks import witness, native_log, match


def check(name, run, start, old, solver, geometry):
    folder = root/name
    label = old.name
    high, = (p for p in folder.glob("high*.bin") if p.name[4:8].isdigit())
    j = int(high.stem[4:])
    count = match(folder/"restored.bin", source/run/f"step{start:04d}.bin")
    for k in range(start+1, j):
        count += match(folder/f"step{k:04d}.bin", old/f"step{k:04d}.bin")
    count += match(folder/"original-low.bin", old/f"step{j:04d}.bin")
    before, after = prior.ledger(old), prior.ledger(folder)
    assert all(np.array_equal(before[k], after[k]) for k in range(start+1, j))
    record = []
    review = SimpleNamespace(o=solver.o, solver=solver, j=j,
                             record=lambda _, **r: record.append(dict(name=name, **r)))
    original = prior.read(old/f"step{j:04d}.bin", solver.o)
    other = prior.read(old/f"high{j:04d}.bin", solver.o)
    low = witness(review, "old-low", original, original.ties, geometry)
    high = witness(review, "old-witness", other, original.ties, geometry)
    former = native_log(source/"logs"/label, j)
    assert former["repeat"] == 0 and former["low"] == original.end.state.time
    for a, b in zip(low, high):
        assert np.array_equal(np.intersect1d(a[1], b[1]), original.ties) and b[0] < 0
    assert 0 <= low[0][0] < 2.e-9 and (low[1][0] < 0) == label.startswith("w")
    new = table(root/"audit"/name/"witness.csv")
    evaluations = ("native", "recovered", "exact", "sampled")
    for row in new:
        if row["probe"] in ("original-low", "repeat-low"):
            for key in evaluations:
                previous = next(q for q in record if q["probe"] == "old-low" and q["row"] == int(row["row"]))
                assert float(row[key]) == float(previous[key])
        record.append(dict(name=name, **row))
    for probe in ("original-low", "old-witness", "search-high", "selected-low", "selected-high",
                  "accepted", "reissued"):
        rows = [q for q in record if q["probe"] == probe]
        assert len(rows) == 4
        if probe in ("selected-low", "accepted"):
            assert all(0 <= min(float(r[k]) for r in rows) < 2.e-9 for k in evaluations)
        elif probe != "original-low":
            assert all(min(float(r[k]) for r in rows) < 0 for k in evaluations)
    old_values = [q for q in record if q["probe"] == "old-low"]
    lower = [q for q in record if q["probe"] == "accepted"]
    latest = min(float(r[k]) for r in lower for k in evaluations)
    width = max(max(float(q[k]) for k in evaluations)-min(float(q[k]) for k in evaluations)
                for q in old_values)
    assert latest > width
    shift = (float(lower[0]["time"])-former["low"])*1.e15
    print(name, j, count, "old spread", width, "new minimum", latest, "shift fs", shift)
    return record, dict(name=name, step=j, matched=count, shift_fs=shift, spread=width,
                        old_low=former["low"], bound=former["high"], old_high=former["reissued"],
                        repeated_error=former["repeat"], new_min=latest)


if __name__ == "__main__":
    solver = full_plane(configuration("A"))
    geometry = np.loadtxt(source/"A/geometry0.txt")
    totals, probes = [], []
    inputs = [("A397-"+part+"-interior", "A", 397, source/part)
              for part in ("w399-upstream-2", "w399-upstream-8", "w399-uniform-32", "w399-incoming-1")]
    inputs += [("A397-1-interior", "A", 397, source/"A"), ("D1558-1-interior", "D", 1558, source/"D")]
    for case in inputs:
        rows, summary = check(*case, solver, geometry)
        probes.extend(rows)
        totals.append(summary)
    # Two histories share their complete physical prefix through 43.75 µs.
    for step in (398, 399, 400):
        match(*(root/args[0]/f"step{step:04d}.bin" for args in (inputs[0], inputs[3])))
    prior.save(root/"signs.csv", totals)
    prior.save(root/"evaluations.csv", probes)
