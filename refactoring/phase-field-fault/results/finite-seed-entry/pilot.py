"""Static selection of the two loads, independent of time integration and age."""
from pathlib import Path
import sys
import numpy as np
from scipy.sparse.linalg import splu

from slab import Slab, columns, ell, G, density, peak, save, wide
from observations import positions


def static(o, lower, load, initial, constrained=True):
    """At prescribed resistance, hold all virgin columns at zero for the pilot."""
    active = np.repeat(o.initial, 8)
    f = np.where(active, min(6., load)*1.e6, 0.)
    allowed = o.allowed.copy()
    if constrained:
        allowed.reshape(o.shape)[:, ~o.initial] = False
    u, d = initial
    for it in range(30):
        rm, rd, H, F, tau, A, Hp = o.local(u, d, load*1.e6, f)
        free = allowed & ((d > lower) | (rd < -o.tol))
        if peak(rm) < 1.e-16 and peak(rd[free]) < o.tol:
            return u, d, rd, A, f
        while True:
            fixed = np.where(free, 0., lower-d)
            if fixed.any():
                rm, rd, H, F, tau, A, Hp = o.local(u, d+fixed, load*1.e6, f)
            jac = o.tangent(F, tau, Hp, d+fixed, free, np.zeros(len(f), bool))
            update = splu(jac).solve(-np.r_[rm, rd[free]/G].astype(float))
            proposal = lower.copy()
            proposal[free] = d[free]+update[len(u):]
            if np.min(proposal-lower) >= 0:
                break
            free[proposal < lower] = False
        if max(proposal) >= 1:
            break
        u, d = u+update[:len(u)], proposal
    raise ArithmeticError((load, it, peak(rm), peak(rd[free])))


def pilot(o, loads):
    u, d = np.zeros(o.K.shape[0]), o.base
    for load in loads:
        try:
            u, d, rows, A, f = static(o, d, load, (u, d))
        except ArithmeticError as error:
            print("Static branch failed", error)
            yield dict(load=load, row="", margin="", peak="", slip_um="", growth="", tip=o.edge)
            break
        outside = np.where(~o.initial[None, :, None, None], rows.reshape(o.shape), np.inf)
        i = np.argmin(outside)
        yield dict(load=load, row=i, margin=float(rows[i]/o.scale),
                   peak=float(max(d)), slip_um=float(max(o.integral(A))*1.e6),
                   growth=float(max(d-o.base)), tip=o.edge)


if __name__ == "__main__":
    data, parents = [], []
    for n, k in ((2, 0), (3, 0), (4, 0), (4, 2)):
        slab = Slab(n, k)
        parents.append(dict(n=n, shift=k, **positions(slab, slab.base)))
        for row in pilot(slab, [0, 10, 20, 30, 40, 50, 60, 65, 70, 74, 78, 80, 82]):
            data.append(dict(n=n, shift=k, **row))
            print(n, k, row, flush=True)
    save(Path(sys.argv[1])/"pilot.csv", data)
    save(Path(sys.argv[1])/"support.csv", parents)
