"""Prespecified spatial markers. All distances here are in units of ell."""
import numpy as np
from slab import columns, ell, seed

levels = (.01*seed, .1*seed)
targets = (0., .25, .5, 1.)


def value(o, d, x):
    q = x*ell/o.x.h
    i = min(int(q+1.e-12), o.nx-1)
    z = max(0., q-i)
    return float(d.reshape(o.shape)[0, i, 0]@np.array([(1-z)**2, 2*z*(1-z), z*z]))


def positions(o, d):
    """Outermost connected centerline contour, testing both traces."""
    result = {}
    for level, name in zip(levels, ("outer", "inner")):
        end = 0.
        for i, (a, b, c) in enumerate(np.asarray(d.reshape(o.shape)[0, :, 0], float)):
            roots = np.roots([a-2*b+c, 2*(b-a), a-level])
            cuts = sorted([0., 1.]+[z.real for z in roots if z.imag == 0 and 0 < z.real < 1])
            for left, right in zip(cuts, cuts[1:]):
                t = (left+right)/2
                if (1-t)**2*a+2*t*(1-t)*b+t*t*c < level:
                    break
                end = i+right
            if end < i+1:
                break
        result[name] = end*o.x.h/ell
    active = columns(d, o)
    result["edge"] = (np.flatnonzero(active)[-1]+1)*o.x.h/ell
    result["islands"] = int(np.sum(np.diff(active.astype(int)) > 0))
    for index, offset in enumerate(targets):
        result[f"d{index}"] = value(o, d, o.edge+offset)
    return result
