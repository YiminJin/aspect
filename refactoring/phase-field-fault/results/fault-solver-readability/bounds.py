"""Enclose exported Q2 phase fields by interpolation on 16 x 16 subcells."""
import csv
import sys
from pathlib import Path

import numpy as np


def bernstein(t):
    return np.column_stack(((1-t)**2, 2*t*(1-t), t**2))


# Evaluate the original polynomial at each subinterval's ends and midpoint.
# Interpolate those samples back into degree-two Bernstein coefficients.
nodes = np.array([0., .5, 1.])
restriction = np.vstack([np.linalg.solve(bernstein(nodes), bernstein((k+nodes)/16))
                         for k in range(16)])
tolerance = 128 * np.finfo(float).eps
root = Path(sys.argv[1])
runs = sorted([*root.glob("small-*"), *root.glob("signed-*")])
assert len(runs) == 8
for run in runs:
    cells = 128 if run.name.startswith("small-") else 2048
    for step in (0, 1):
        patches = {}
        for path in (run / "output").glob(f"fields-{step:04d}-r*.csv"):
            with path.open() as stream:
                rows = csv.reader(stream)
                next(rows)
                for cell, component, local, value in rows:
                    if component == "7":  # Fourth composition in this 2-D pilot.
                        if cell not in patches:
                            patches[cell] = np.full(9, np.nan)
                        patches[cell][int(local)] = float(value)
        assert len(patches) == cells
        coefficients = np.stack(list(patches.values())).reshape(-1, 3, 3)
        pieces = restriction @ coefficients @ restriction.T
        print(run.name, step, len(patches), coefficients.min(), coefficients.max(),
              pieces.min(), pieces.max())
        assert pieces.min() >= -tolerance and pieces.max() <= 1 + tolerance
