"""How much of the 6 × 4 reference slip interval is numerically usable?"""
from pathlib import Path
import sys

import numpy as np

from native import Case, Runs, read, table, save
from front_observers import axes, Strip, point_weights


def native_path(runs, case):
    o = case.plane()
    folder = runs.output(case)
    _, paths = runs.steps(case, o)
    u = np.array([float(r["U"]) for r in table(folder/"endpoints.csv")])
    assert len(paths) == len(u) and (np.diff(u) > 0).all()
    a, b = np.searchsorted(u, [55.e-6, 70.e-6])
    assert 0 < a < b < len(paths)
    strip = Strip(o)
    point = point_weights(o, 2.25)
    result = []
    for j in range(a-1, b+1):
        state = read(paths[j])[1]
        assert float(state.slip[0]) == u[j]
        if result:
            assert (state.d >= previous).all()
        previous = state.d
        result.append(dict(core=u[j], L225=point@state.travel, **axes(o, state.d),
                           **strip.measures(state.d, state.travel)))
    return {k: np.array([float(r[k]) for r in result]) for k in result[0]}


def compare(paths, start, end):
    knots = [start, end]
    for path in paths:
        U = path["core"]
        knots.extend(U[(U > start) & (U < end)])
    knots = np.unique(knots)
    meta = dict(start=start, end=end, paths=len(paths), knots=len(knots))
    for k in ("L225", "travel", "gain"):
        # On each open subinterval all pairwise ratios of positive affine
        # functions are monotone or constant. It suffices to check both ends.
        series = np.array([np.interp(knots, p["core"], p[k]) for p in paths])
        assert series.min() > 0
        spread = np.ptp(series, axis=0)
        relative = spread/series.min(axis=0)
        j = relative.argmax()
        yield dict(**meta, field=k, left=knots[j], right=knots[j], absolute=spread[j],
                   relative=relative[j], passes=int(relative[j] <= .02))
    for k in ("s002", "r002", "s020", "r020"):
        # Positive Bernstein basis and irreversible coefficients make the
        # axis-connected fronts nondecreasing, including at a DG trace.
        lower, upper = [], []
        for p in paths:
            assert np.diff(p[k]).min() >= -1.e-12
            lo = np.searchsorted(p["core"], knots[:-1], side="right")-1
            hi = np.searchsorted(p["core"], knots[1:])
            assert (hi == lo+1).all()
            lower.append(p[k][lo])
            upper.append(p[k][hi])
        envelope = np.max(upper, axis=0)-np.min(lower, axis=0)
        j = envelope.argmax()
        yield dict(**meta, field=k, left=knots[j], right=knots[j+1], absolute=envelope[j],
                   relative="", passes=int(envelope[j] <= .05))


if __name__ == "__main__":
    runs = Runs(*map(Path, sys.argv[1:]))
    cases = [Case(8, n, refinement=q, shift=shift) for n, q, shift in
             ((3, 1, 0), (3, 2, 0), (4, 1, 0), (4, 2, 0), (4, 1, 2), (5, 1, 0))]
    paths = [native_path(runs, case) for case in cases]
    rows = [row for a in (55, 60, 65) for row in compare(paths, a*1.e-6, (a+5)*1.e-6)]
    save(runs.root/"data/interval.csv", rows)
