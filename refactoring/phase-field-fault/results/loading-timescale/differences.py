"""Native weighted errors and mesh uncertainty of the *paired* ramp contrast."""
from functools import lru_cache
from itertools import combinations

import numpy as np

from loading import Case, history, peak
from hold import ell, read, table
from observe import traces
from snapshot_fields import (milestones, hold_times, fractions, previous, station,
                             section, interpolate)


@lru_cache(maxsize=12)
def plane(grid, shift, width, height, length):
    return Case(8, grid, shift=shift, width=width, height=height, length=length).plane()


def mesh(case):
    return plane(case.grid, case.shift, case.width, case.height, case.length)


def values(root, case, tag):
    with np.load(root/"measures"/case.name/(tag+".npz")) as data:
        return dict(data)


def norm(delta, reference, w):
    absolute = np.sqrt(w@delta**2)
    base = np.sqrt(w@reference**2)
    return dict(maximum=peak(delta), norm=absolute, rel=absolute/base if base else "",
                reference=base, measure=sum(w))


def profile(o, d, x):
    """Evaluate each side of a fixed strike cut at the original normal rule."""
    left, right = traces(o, d.reshape(o.shape), x)
    return tuple((line@o.y.phase.T).ravel() for line in (left, right))


def native(o, left, right, meta):
    """Full slab L2 norms. Restrict new sections by the prepared support face."""
    new = o.s > o.edge*ell
    common = left["live"] & right["live"]
    for key in ("d", "gain", "U", "theta", "spring"):
        if key in ("d", "gain"):
            mask = np.tile(new, len(o.r))
            weight = 4*o.w
            x, y = (o.N@(row["d"]-(o.base if key == "gain" else 0)) for row in (left, right))
        else:
            mask = new
            weight = 2*o.ds*common if key == "theta" else 2*o.ds
            x, y = left[key], right[key]
        for region, w in (("all", weight), ("new", weight*mask)):
            use = w > 0
            if use.any():
                yield dict(**meta, field=key, region=region, **norm((x-y)[use], y[use], w[use]))
    for x in (0., 1.5, 2.25):
        for k, (u, v) in enumerate(zip(profile(o, left["d"], x), profile(o, right["d"], x))):
            yield dict(**meta, field="profile", region=f"{x}_{k}", **norm(u-v, v, 2*o.dr))


def same_mesh(root, cases):
    """Keep ramp comparisons, time controls, pilot pairing and direct replays distinct."""
    tags = [f"h{x}" for x in hold_times]+[f"f{round(10000*f)}" for f in fractions[:-1]]
    tags += [f"u{x}" for x in milestones]+["direct70"]
    for left, right in combinations(sorted(cases, key=lambda c: (c.ramp_us, c.refinement)), 2):
        if mesh_key(left) != mesh_key(right):
            continue
        if (left.peak_MPa, left.pressure_MPa) != (right.peak_MPa, right.pressure_MPa):
            continue
        if left.refinement > right.refinement and left.ramp_us != right.ramp_us:
            continue
        for tag in tags:
            if not all((root/"measures"/case.name/(tag+".npz")).is_file() for case in (left, right)):
                continue
            x, y = (values(root, case, tag) for case in (left, right))
            meta = dict(first=left.name, second=right.name, tag=tag,
                        common=sum(x["live"] & y["live"]), unmatched=sum(x["live"] != y["live"]))
            yield from native(mesh(left), x, y, meta)


def mesh_key(case):
    return case.grid, case.shift, case.width, case.height, case.length


def overlay(x, y, order):
    """Positive quadrature on the union of panel breaks."""
    points, weights = np.polynomial.legendre.leggauss(order)
    cuts = np.unique(np.round(np.r_[x, y], decimals=14))
    h = np.diff(cuts)[:, None]
    return (cuts[:-1, None]+.5*h*(points+1)).ravel(), (.5*h*weights).ravel()


def transfer(q, h, n):
    j = (q/h).astype(int)
    t = q/h-j
    result = np.zeros((len(q), n*3))
    result[np.arange(len(q))[:, None], j[:, None]*3+np.arange(3)] = np.c_[(1-t)**2, 2*t*(1-t), t*t]
    return result


def common_rules(o, p):
    """Q3 for piecewise biquadratic phase differences, Q2 for linear line interpolants."""
    def axes(o, p, axis):
        def cuts(mesh):
            op = getattr(mesh, axis)
            return np.arange(getattr(mesh, "n"+axis)+1)*op.h
        return overlay(cuts(o), cuts(p), 3)

    x, wx = axes(o, p, "x")
    y, wy = axes(o, p, "y")
    s, ws = overlay(o.s[o.s <= min(o.s[-1], p.s[-1])], p.s[p.s <= min(o.s[-1], p.s[-1])], 2)
    common = (s > max(o.s[0], p.s[0])) & (s < min(o.s[-1], p.s[-1]))
    s, ws = s[common], ws[common]
    for model in (o, p):
        X = transfer(x, model.x.h, model.nx)
        Y = transfer(y, model.y.h, model.ny)
        j = np.searchsorted(model.s, s)
        weights = (s-model.s[j-1])/(model.s[j]-model.s[j-1])
        yield X, Y, 4*np.kron(wy, wx), j, weights, 2*ws


def resample(o, field, rules):
    X, Y, _, j, w, _ = rules
    phase = field["d"].reshape(o.shape).transpose(0, 2, 1, 3).reshape(o.ny*3, o.nx*3)
    results = dict(d=(Y@phase@X.T).ravel(), live=field["live"][j-1] & field["live"][j])
    for key in ("U", "theta", "spring"):
        values = field[key]
        results[key] = (1-w)*values[j-1]+w*values[j]
    return results


def paired(root, cases):
    """Estimate resolution of the contrast, allowing correlated errors to cancel."""
    for T, U in ((8, 80), (8, 800), (80, 800)):
        for source, first, second in (("time", (3, 0, 1), (3, 0, 2)),
                                      ("mesh", (3, 0, 1), (4, 0, 1)),
                                      ("alignment", (4, 0, 1), (4, 2, 1)),
                                      ("shifted", (3, 0, 1), (4, 2, 1))):
            paths = [Case(t, n, refinement=level, shift=shift)
                     for n, shift, level in (first, second) for t in (T, U)]
            if any(case not in cases for case in paths):
                continue
            o, p = mesh(paths[0]), mesh(paths[2])
            left, right = common_rules(o, p)
            for slip in milestones:
                tag = f"u{slip}"
                if not all((root/"measures"/c.name/(tag+".npz")).exists() for c in paths):
                    continue
                arrays = [resample(model, values(root, case, tag), rule)
                          for model, rule, case in zip((o, o, p, p), (left, left, right, right), paths)]
                for key in ("d", "U", "theta", "spring"):
                    w = left[2] if key == "d" else left[-1]
                    if key == "theta":
                        w = w*np.logical_and.reduce([row["live"] for row in arrays])
                    a, b, c, d = (row[key] for row in arrays)
                    def length(v):
                        return np.sqrt(w@v**2)
                    scale = length(d)
                    if scale == 0:
                        continue
                    yield dict(T=T, U=U, source=source, slip=slip, field=key,
                               first=length(a-b)/scale, second=length(c-d)/scale,
                               contrast_change=length((a-b)-(c-d))/scale,
                               change_T=length(a-c)/scale, change_U=length(b-d)/scale,
                               common=sum(w))


def common_anchor(root, parents, extended):
    """Rematch at a fixed material coordinate inside the first two stations on every grid."""
    for n, shift in ((3, 0), (4, 0), (4, 2)):
        fields = {}
        for T in (8, 80, 800):
            case = Case(T, n, shift=shift)
            o = mesh(case)
            assert o.s[0] < .01*ell < o.s[1]
            folder = history(root, case)
            files = (sorted(folder.glob("step*.npz")) if folder.exists()
                     else previous(case, o, parents, extended))
            rows = table(root/"measures"/case.name/"matched.csv")
            near, = [r for r in rows if r["tag"] == "u70"]

            def at(s):
                return station(o, s.slip, s.theta > 0, .01)

            j = int(near["step"])-1
            while at(read(files[j])[1]) < 70.e-6:
                j += 1
            a, b = (read(f)[1] for f in files[j-1:j+1])
            assert at(a) < 70.e-6 <= at(b) and a.time >= case.T
            w = (70.e-6-at(a))/(at(b)-at(a))
            fields[T] = interpolate(section(o, a)[1], section(o, b)[1], w)
            if T != 8:
                diff = o.N@(fields[T]["d"]-fields[8]["d"])
                error = norm(diff, o.N@fields[T]["d"], 4*o.w)
                yield dict(grid=n, shift=shift, T=T, x=.01, nearest=o.s[0]/ell,
                           left=a.time, right=b.time, coreU=fields[T]["U"][0],
                           registration=a.time+w*(b.time-a.time)-float(near["time"]),
                           **error)


if __name__ == "__main__":
    from pathlib import Path
    import sys
    from hold import save
    root, parents, extended = map(Path, sys.argv[1:])
    save(root/"data"/"anchor.csv", list(common_anchor(root, parents, extended)))
