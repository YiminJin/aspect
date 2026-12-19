"""Clean solve of a selected grid with no estimator or rejected candidates."""
import os
from pathlib import Path
import sys
import numpy as np
from cases import advance, full_plane, independent, prior, root, table

case, method = sys.argv[1:]
original = root/"windows"/(case+"-"+method)
destination = root/"clean"/original.name
grid = np.loadtxt(original/"partition.txt").tolist()
spec, state, pending, nominal = independent(case)
assert set(nominal) <= set(grid)
assert any(not int(row["passed"]) for row in table(original/"tests.csv"))
advance(destination, full_plane(spec), state, pending, grid)
files = sorted(original.glob("*.npz"))
assert [p.name for p in files] == sorted(p.name for p in destination.glob("*.npz"))
counts = []
for file in files:
    values = 0
    with np.load(file) as left, np.load(destination/file.name) as right:
        assert left.files == right.files
        for key in left.files:
            assert np.array_equal(left[key], right[key]), (file, key)
            values += left[key].size
    counts.append(dict(name=file.name, fields=values))
for name in ("events", "probes", "audit"):
    file = original/(name+".csv")
    if file.exists():
        assert file.read_bytes() == (destination/file.name).read_bytes()
prior.save(destination/"identical.csv", counts)
print(len(files), "identical records and complete ledger")
