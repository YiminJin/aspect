"""Bound between-marker spreads of the same observer used at the markers."""
import numpy as np

amplitudes = ("point", "mean", "gain")
fronts = ("s002", "r002", "s020", "r020")
ages = (.1, 1., 10.)


def sample(paths):
    """Form the union across ages and repeats, clipping to the common slip interval."""
    samples = {}
    nodes = [60.e-6, 65.e-6, 70.e-6]
    for key, rows in paths.items():
        p = {k: np.array([float(r[k]) for r in rows]) for k in ("core", *amplitudes, *fronts)}
        s = p["core"]
        assert np.all(np.diff(s) > 0)
        if s[0] > nodes[0] or s[-1] < nodes[2]:
            raise ValueError(("missing common interval", key))
        nodes.extend(s[(s > nodes[0]) & (s < nodes[2])])
        samples[key] = p
    U = np.unique(nodes)
    values, bounds = {}, {}
    for key, p in samples.items():
        s = p["core"]
        values[key] = {k: np.interp(U, s, p[k]) for k in amplitudes}
        lo = np.searchsorted(s, U[:-1], side="right")-1
        hi = np.searchsorted(s, U[1:])
        assert np.all(lo+1 == hi)
        for field in fronts:
            assert min(np.diff(p[field])) >= -1.e-12
            bounds[key, field] = p[field][lo], p[field][hi]
    return U, values, bounds


def sign_test(lo, hi, grids):
    if grids < 2:
        return "unrepeated"
    if lo > 2*(hi-lo):
        return "positive"
    if -hi > 2*(hi-lo):
        return "negative"
    return "unresolved"


def compare(box, paths):
    """Each path key is a discretization and an initial age."""
    U, y, edges = sample(paths)
    variants = sorted({mesh for mesh, age in paths})
    grids = len({m[0] for m in variants})
    for age in ages:
        info = dict(box=box, age=age, count=len(variants), knots=len(U))
        for field in amplitudes:
            v = np.array([y[m, age][field] for m in variants])
            assert v.min() > 0
            spread = np.ptp(v, axis=0)
            fraction = spread/v.min(axis=0)
            i = fraction.argmax()
            summary = dict(**info, field=field, worst_U=U[i], spread=spread[i],
                           percent=100*fraction[i], passes=int(fraction[i] <= .02))
            if age == 1:
                yield summary
                continue
            base = np.array([y[m, 1.][field] for m in variants])
            change = v-base
            percent = 100*change/base
            low, high = change.min(axis=0), change.max(axis=0)
            signs = {sign_test(l, h, grids) for l, h in zip(low, high)}
            # Test each common slip independently. Variation along the
            # trajectory is physical and does not enter the repeat spread.
            minimum = np.where(low > 0, low, np.where(high < 0, -high, 0))
            yield dict(**summary, low=low.min(), high=high.max(),
                       percent_low=percent.min(), percent_high=percent.max(),
                       max_range=max(high-low), min_margin=min(minimum-2*(high-low)),
                       sign=signs.pop() if len(signs) == 1 else "unresolved",
                       exceeds=int(percent.min() > 2 or percent.max() < -2))
        for field in fronts:
            pairs = [edges[(m, age), field] for m in variants]
            low, high = (np.array(x) for x in zip(*pairs))
            envelope = high.max(axis=0)-low.min(axis=0)
            i = envelope.argmax()
            summary = dict(**info, field=field, worst_U=U[i], spread=envelope[i],
                           passes=int(envelope[i] <= .05))
            if age == 1:
                yield summary
                continue
            refs = [edges[(m, 1.), field] for m in variants]
            left, right = (np.array(x) for x in zip(*refs))
            lo, hi = low-right, high-left
            yield dict(**summary, low=lo.min(), high=hi.max(),
                       max_range=max(hi.max(axis=0)-lo.min(axis=0)),
                       within=int(max(abs(lo.min()), abs(hi.max())) <= .05))


def wall_interval(paths, start, end):
    """Compare paired physical changes at equal slip across two boxes."""
    common = paths[start].keys() & paths[end].keys()
    meshes = sorted({grid for grid, age in common})
    if not meshes:
        return
    grids = len({m[0] for m in meshes})
    U, y, _ = sample({(box, m, age): paths[box][m, age]
                      for box in (start, end) for m, age in common})
    for age in (.1, 10.):
        for field in amplitudes:
            effects, percentages = [], []
            for box in (start, end):
                reference = np.array([y[box, m, 1.][field] for m in meshes])
                values = np.array([y[box, m, age][field] for m in meshes])
                effects.append(values-reference)
                percentages.append(100*(values-reference)/reference)
            interaction = effects[1]-effects[0]
            lo, hi = interaction.min(axis=0), interaction.max(axis=0)
            signs = {sign_test(a,b,grids) for a,b in zip(lo,hi)}
            # Bound each ratio by its own endpoint extrema before subtraction.
            # The difference of the ratios need not be monotone on a piece.
            first, second = percentages
            lower = np.minimum(second[:,1:],second[:,:-1])-np.maximum(first[:,1:],first[:,:-1])
            upper = np.maximum(second[:,1:],second[:,:-1])-np.minimum(first[:,1:],first[:,:-1])
            yield dict(start=start, end=end, age=age, field=field, knots=len(U), grids=grids,
                       low=lo.min(), high=hi.max(), max_range=max(hi-lo),
                       sign=signs.pop() if len(signs)==1 else "unresolved",
                       pp_lower=lower.min(), pp_upper=upper.max())
