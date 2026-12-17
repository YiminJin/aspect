"""Disk and capsule preparation, free-response compliance and intact twins."""
from pathlib import Path
import sys

import numpy as np
from scipy.sparse.linalg import splu

from hold import Plane, G, reconstruct, State, System, save, surface_rows, peak
from observe import front, maximum, traces
from controls import preparation


def measure(o):
    # Diagnostic elastic response to 1 MPa nominal load at fixed d and
    # prescribed f=0. This test advances no frictional history.
    F = reconstruct(o, State.initial(o))["F"]
    K = o.K-o.B.T@o.B.multiply(np.asarray(o.w*F, float)[:, None])
    rhs = o.B.T@(o.w*F*1.e6/G)
    u = splu(K.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=.001).solve(
        np.asarray(rhs, float))
    rm, _, _, _, _, A, _ = o.local(u, o.base, 1.e6, np.zeros(o.ns))
    assert peak(rm) < 1.e-13
    return dict(**preparation(o), capacity=o.integral(F)[0]/G,
                core_um_per_MPa=o.integral(A)[0]*1.e6,
                slip_area_per_Pa=2*o.ds@o.integral(A)*1.e-6)


def line_checks(o):
    # Positive endpoints hide an interior gap. Ignore the second island.
    line = np.array([[.4, 0., .4], [.4, .6, .4]])
    assert abs(front(line, .25, 1.)-.25) < 1.e-13
    assert abs(maximum(line)-.5) < 1.e-13
    # A falling jump arrests connected length exactly at a DG face.
    shape = np.zeros(o.shape)
    shape[:, :3] = .4
    left, right = traces(o, shape, 1.)
    assert np.all(left == .4) and not right.any()
    assert front(shape[0, :, 0], .25, 1/3) == 1.


def intact(o, S):
    o.base = np.zeros_like(o.base)
    o.initial[:] = False
    o.reference = surface_rows(o, o.base)
    parent = State.initial(o)
    for t in (8., 16., 28., 40.):
        mid, end, rm, re = System(o, 6).trial(parent, t*1.e-6, S*1.e6)
        for state, rows in ((mid, rm), (end, re)):
            assert peak(rows/o.scale-(1-(state.shear/85.e6)**2)) < 1.e-13
            assert not any(np.any(x) for x in (state.u, state.theta, state.travel,
                                               state.f, state.d, state.slip, state.local))
        parent = end
    energy = reconstruct(o, parent)
    wall = 2*o.nx*o.x.h*o.ny*o.y.h*(S*1.e6)**2/G
    assert abs(wall-energy["bulk"]) < 1.e-9
    return dict(load=S, margin=min(re)/o.scale, wall=wall, bulk=energy["bulk"], age=peak(parent.theta))


if __name__ == "__main__":
    root, out = map(Path, sys.argv[1:])
    line_checks(Plane(3))
    specs = set()
    for folder in root.glob("*/axes.csv"):
        n, k, N, S, steps, width, height, length, *_ = map(int, folder.parent.name.split("-"))
        specs.add((n, k, width, height, length))
    states, twins = [], []
    for n, k, width, height, length in sorted(specs):
        o = Plane(n, k, width, height, length)
        meta = dict(n=n, shift=k, width=width, height=height, length=length)
        states.append(dict(**meta, **measure(o)))
        if length == 0:
            for S in (30., 82.):
                twins.append(dict(**meta, **intact(o, S)))
    save(out/"preparation.csv", states)
    save(out/"intact.csv", twins)
