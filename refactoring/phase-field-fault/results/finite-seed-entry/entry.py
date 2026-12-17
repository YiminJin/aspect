"""Event trials on the unchanged parent. The support is always an output."""
from dataclasses import fields
import numpy as np

from coupled import State, columns


def snapshot(file, state):
    np.savez(file, **vars(state))
    with np.load(file, allow_pickle=False) as saved:
        return State(*(saved[f.name].copy() if saved[f.name].ndim else saved[f.name].item()
                       for f in fields(state)))


def same(x, y):
    return all(np.array_equal(a, b) for a, b in zip(vars(x).values(), vars(y).values()))


def minimum(o, state, rows):
    inactive = ~columns(state.d, o)
    test = np.broadcast_to(inactive[None, :, None, None], o.shape).ravel() & o.allowed
    index = np.argmin(np.where(test, rows, np.inf))
    return index, float(rows[index]/o.scale)


def bracket(system, old, end, trial, secant_only=False):
    """Localize the minimum constrained row. Keep both sides of the crossing."""
    o = system.o
    rd = o.local(old.u, old.d, old.shear, old.f)[1]
    left, right = 0., 1.
    hi = trial
    _, a = minimum(o, old, rd)
    index, b = minimum(o, trial[1], trial[3])
    assert a >= -o.tol/o.scale and b < 0
    for count in range(32 if secant_only else 60):
        if left > 0 and a < 2.e-9 and right-left < 2.e-6:
            return lo, hi, index, count
        fraction = a/(a-b)
        x = left+fraction*(right-left)
        if fraction < 1.e-6:
            x = left+min((right-left)/2, 1.e-6)
        if fraction > 1-1.e-6:
            x = right-min((right-left)/2, 1.e-6)
        if not secant_only and count >= 15 and (left == 0 or right == 1 or count % 3 == 0):
            x = (left+right)/2
        time = old.time+x*(end.time-old.time)
        load = old.shear+x*(end.shear-old.shear)
        candidate = system.trial(old, time, load)
        row, value = minimum(o, candidate[1], candidate[3])
        if value >= 0:
            lo, left, a = candidate, x, value
        else:
            hi, right, b, index = candidate, x, value, row
    raise ArithmeticError(("bracket", left, right, a, b))
