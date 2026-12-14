"""Refine only the implicated incoming DG leg at fixed time and displacement."""
from pathlib import Path
import sys

import numpy as np

from check import write
from check_finite_slip import frame, rigid_trial
from mobile import advect, along, bounded, moments, nodes, reconstruct, values, weights
from records import check, compliance, exact, peak
from run import G, H, B
from sharp import knot_terms, split_force


def first_stages(phi, shape, expected):
    """Strong differentiation and inflow lifting, including each stage limiter."""
    derivative = np.column_stack((nodes*0, np.ones(6), 3*nodes)) @ moments
    trace = np.array([[1, -1, 1], [1, 1, 1]]) @ moments
    lifting = (values @ [1, -3, 5])[None, :, None, None]
    base = phi.reshape(shape)
    records = []
    for step in range(10):
        u = base
        for stage, weight in enumerate((1., .25, 2/3), 1):
            faces = along(trace, u)
            upstream = np.roll(faces[:, 1], 1, axis=0)
            upstream[0] = 0.
            rhs = -2*along(derivative, u)+lifting*(upstream-faces[:, 0])[:, None]
            trial = (1-weight)*base+weight*(u+.096*rhs)
            modal = along(moments, along(moments, trial), 3)
            u = along(values, along(values, bounded(modal)), 3)
            # The first and worst receivers are symmetric in y. Record the
            # full first path and check its reflection at every stage.
            loc = 28-16, slice(None), 10-8, slice(None)
            a, b = trial[loc], u[loc]
            check(b, u[28-16, :, 12-8, ::-1])
            w = np.outer(weights, weights)/4
            check((w*a).sum(), (w*b).sum())
            records.append(dict(step=step+1, stage=stage, min_before=a.min(), min_after=b.min(),
                                max_change=peak(a-b), mean=(w*a).sum(), before=a[0, 5], after=b[0, 5]))
        base = u
    check(base.ravel(), expected)
    return records


def replay(nx, steps, out):
    # Keep all loaded cells, a zero buffer and both signed lobes. Verify
    # the crop by reproducing the full 64-cell pilot gates below.
    h = 2/nx
    shape = (nx//2, 6, nx//4, 6)
    i, j = np.arange(nx//2), np.arange(nx//4)
    gx = .5+h*(i[:, None]+.5*(1+nodes))
    gy = .25+h*(j[:, None]+.5*(1+nodes))
    x, y = (a.ravel() for a in np.broadcast_arrays(gx[:, :, None, None], gy[None, None]))
    area = np.broadcast_to(.25*h*h*weights[:, None, None]*weights, shape).ravel()
    phi, _, tau, a = exact(x, y, 0.)
    motion = .03/h
    free = advect(phi.reshape(shape), motion, steps, 0.).ravel()
    phase = advect(phi.reshape(shape), motion, steps, 0., True).ravel()
    if (nx, steps) == (64, 10):
        write(out/"stages.csv", first_stages(phi, shape, phase))
    parent = advect(tau.reshape(shape), motion, steps, 2500.125).ravel()
    r = reconstruct(a.reshape(shape), compliance(phi.reshape(shape)),
                    compliance(phase.reshape(shape)), motion, steps)
    actual = r["final"].ravel()
    target, q, stress, strain = exact(x, y, .03)
    N = frame(x, y, .03)[2]
    rate = rigid_trial(phase, parent, actual, area, N, True)
    error = B*(parent-G*H*rate)-2500
    active = target > 0
    rms = np.sqrt(np.average(error[active]**2, weights=area[active]))
    center = split_force(h, 6)
    force = knot_terms(x, y, area, rate, parent, h, center)
    if (nx, steps) == (64, 10):
        check([peak(error), rms, force["slip"], force["maxwell"]],
              [680.8312682072128, 63.392430511715105, -17.653732820494138, 17.664851765708757])
    return dict(nx=nx, h=h, steps=steps, dt=H/steps, shift=.03, free=peak(free-target), minimum=free.min(),
                phase=peak(phase-target), stress=peak(parent-stress), a=peak(actual-strain),
                limiter=peak(r["correction"]), q=peak(rate-q), maximum=peak(error), rms=rms,
                reference=center, budget=.02*abs(center), **force)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    rows = []
    for nx, steps in ((64, 10), (64, 20), (64, 40), (128, 40), (256, 40)):
        rows.append(replay(nx, steps, out))
        print(nx, steps, rows[-1]["maximum"], rows[-1]["phase"], flush=True)
    write(out/"refinement.csv", rows)
