"""Tighten the envelope of the .002 strike contour on the accepted interpolant."""
from collections import defaultdict

import numpy as np

from experiment import root, case
from birth_observers import folder
from comparisons import metadata, read
from intervals import ages
from native import save
from observe import front

slip = np.linspace(60.e-6, 70.e-6, 1001)


def trace(path):
    # Use the actual field at each native endpoint. Interpolate coefficients
    # in signed core slip, then locate the connected component afresh.
    key, _, age = path.name.split("_")
    spec = case(key, age[5:])
    nodes = read(path/"knots.csv")
    # Round-trip the native extended precision before converting to double.
    U = np.array([r["core"] for r in nodes], dtype=np.longdouble)
    nx = spec.width*spec.grid+spec.shift
    profiles = {}
    for file in reversed(sorted(folder(spec).glob("step*.npz"))):
        with np.load(file) as data:
            u = data["eslip"][0]
            if u < U[0]:
                break
            if u <= U[-1]:
                profiles[u] = data["ed"].reshape(-1, nx, 3, 3)[0, :, 0, :].astype(float)
    lines = np.array([profiles[u] for u in U])
    assert np.min(np.diff(lines, axis=0)) >= 0
    width = spec.width/nx
    for d, row in zip(lines, nodes):
        assert abs(front(d, .002, width)-float(row["s002"])) < 1.e-10
    j = np.searchsorted(U, slip, side="right").clip(1, len(U)-1)
    f = ((slip-U[j-1])/(U[j]-U[j-1]))[:, None, None]
    assert f.min() >= 0 and f.max() <= 1
    return np.array([front(d, .002, width) for d in (1-f)*lines[j-1]+f*lines[j]])


if __name__ == "__main__":
    by_box = defaultdict(dict)
    for path in sorted((root/"checks").glob("*/knots.csv")):
        box, mesh, age = metadata(path.parent.name)
        by_box[box][mesh, age] = trace(path.parent)
    result = []
    for box, paths in by_box.items():
        meshes = sorted({mesh for mesh, age in paths})
        ref = np.array([paths[m,1.] for m in meshes])
        for age in ages:
            y = np.array([paths[m,age] for m in meshes])
            assert np.min(np.diff(y, axis=1)) >= -1.e-12
            spread = y[:,1:].max(axis=0)-y[:,:-1].min(axis=0)
            for m, values, baseline in zip(meshes, y, ref):
                observed = abs(values-baseline)
                bound = np.maximum(values[1:]-baseline[:-1], baseline[1:]-values[:-1])
                assert observed.max() <= bound.max()+1.e-12
                result.append(dict(box=box, n=m[0], shift=m[1], factor=m[2], age=age,
                    spread_bound=spread.max(), observed=observed.max(), at=slip[observed.argmax()],
                    upper=bound.max(), left=slip[bound.argmax()], right=slip[bound.argmax()+1]))
    save(root/"data/front_bounds.csv", result)
