"""Measure the cost of enforcing two different pilot allocations over the hardest knots."""
from types import SimpleNamespace
import sys

import numpy as np

from fe_stream import (ActivationPlane, Observer, base, knots, read, refine, restore,
                       root, save, wide, work, write)
from local_loading import compare, integrate
from signals import ledger, numbers


def pilot():
    records = read(root/"i256-i512_samples.csv.gz")
    hard = [int(r["knot"]) for r in records if float(r["mixed"]) > 1]
    subset = [r for r in records if min(hard) <= int(r["knot"]) <= max(hard)]
    assert len(subset) == 256*(1+max(hard)-min(hard))
    assert all(int(r["stage"]) == int(r["peer_stage"]) == 1 for r in subset)
    for label in ("mixed", "tight"):
        counts = np.ones(len(subset), int)
        for i, r in enumerate(subset):
            while float(r[label]) > .5*counts[i]**2:
                counts[i] *= 2
        for i, r in enumerate(subset):
            r[label+"_n"] = max(counts[max(0, i-1):i+2])
    return min(hard)-1, subset


def solve(name):
    start, allocation = pilot()
    reference = name == "shift"
    source = "i512" if reference else "i256"
    folder = root/("budget_"+name)
    folder.mkdir(exist_ok=True)
    model = ActivationPlane()
    obs = Observer(model)
    left = knots[start]
    pair, grant = restore(base/source/f"k{start:03}.npz", model)
    assert pair[1].time == left and len(grant) == 0
    for first in range(0, len(allocation), 32):
        prefix = folder/f"block{first:04}"
        records = prefix.with_suffix(".csv.gz")
        grid = []
        for cell in allocation[first:first+32]:
            right = float(cell["time"])
            n = 2*cell["tight_n"] if reference else cell[name+"_n"]
            grid.extend(refine(left, right, n, .31 if reference else 0.))
            left = right
        if records.is_file():
            pair, grant = restore(prefix.with_suffix(".npz"), model)
            assert pair[1].time == left and len(grant) == 0
            continue
        a = integrate(model, obs, pair, grid, name)
        pair = a.pair
        save(prefix, pair, grant)
        np.savez_compressed(folder/f"signals{first:04}", t=a.t, x=a.x, signs=a.signs)
        cost = dict(run=name, source=source, first=first, end=left,
                    dt=min(r["dt"] for r in a.rows), **a.cost)
        write(folder/f"cost{first:04}.csv", [cost])
        write(records, a.rows)
        print(name, first, left, cost["attempts"], cost["elapsed"], flush=True)


def history(name):
    folder = root/("budget_"+name)
    records = [r for path in sorted(folder.glob("block*.csv.gz")) for r in numbers(path)]
    values = []
    for file in sorted(folder.glob("signals*.npz")):
        with np.load(file) as a:
            values.append((a["t"], a["x"], a["signs"]))
    t, x, signs = [np.concatenate(seq) for seq in zip(*values)]
    assert np.all(np.diff(t) > 0) and len(t) == len(records)
    assert t[-1] == float(pilot()[1][-1]["time"])
    return SimpleNamespace(name=name, t=t, x=x, signs=signs, totals=ledger(records, np.zeros(len(work), wide)))


def measure():
    write(root/"budget_grid.csv.gz", pilot()[1])
    runs = {name:history(name) for name in ("mixed", "tight", "shift")}
    records = []
    for left, right in (("mixed", "tight"), ("mixed", "shift"), ("tight", "shift")):
        pairs = list(compare(runs[left], runs[right], "budget"))
        assert len(pairs) >= len(pilot()[1])
        print(left, right, len(pairs), *(max(r[k] for r in pairs) for k in ("force", "speed", "mixed", "tight")))
        records.extend(pairs)
    write(root/"budget_points.csv.gz", records)


if __name__ == "__main__":
    if sys.argv[1] == "measure":
        measure()
    else:
        solve(sys.argv[1])
