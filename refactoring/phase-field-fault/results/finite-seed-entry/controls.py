"""Preparation, event-free controls and coupled Jacobian actions."""
from pathlib import Path
import sys
import numpy as np

from verify_history import read, reconstruct
from coupled import State, System
from slab import Slab, surface_rows, peak, G, save
from observations import positions


def preparation(o):
    parent = State.initial(o)
    terms = reconstruct(o, parent)
    raw = o.violation(o.base, o.core, terms["phase"])
    assert raw < o.tol
    assert not terms["H"].reshape(-1, o.ns)[:, parent.theta == 0].any()
    assert not parent.local.any() and not parent.slip.any() and not parent.travel.any()
    assert not terms["bulk"] and not terms["spring"]
    core = 2*o.core@(surface_rows(o, o.core)+o.surface0)
    assert core >= terms["fracture"]-1.e-10
    mid, end, rm, re = System(o, 6).trial(parent, 8.e-6, 0.)
    for stage, rows in ((mid, rm), (end, re)):
        assert np.array_equal(stage.d, parent.d)
        assert o.violation(stage.d, parent.d, rows) < o.tol
        assert not stage.u.any() and not stage.f.any() and not stage.travel.any()
        assert np.array_equal(stage.theta, np.where(parent.theta > 0, np.longdouble(1)+stage.time, 0.))
    return dict(core=float(core), relaxed=float(terms["fracture"]), raw=float(raw),
                free=np.sum(o.base > o.core), existing=np.sum(parent.theta > 0),
                intact=np.sum(parent.theta == 0), hold_change=peak(end.d-parent.d),
                **positions(o, o.base))


def twins(o):
    o.base = np.zeros_like(o.base)
    o.initial[:] = False
    o.reference = surface_rows(o, o.base)
    for S in (30.e6, 82.e6):
        old = State.initial(o)
        for t in (8.e-6, 16.e-6):
            mid, end, rm, re = System(o, 6).trial(old, t, S)
            for state, rows in ((mid, rm), (end, re)):
                fields = reconstruct(o, state)
                margin = 1-(state.shear/85.e6)**2
                assert peak(rows/o.scale-margin) < 1.e-13 and margin > 0
                assert not any(x.any() for x in (state.d, state.u, state.theta, state.V,
                                                state.travel, fields["A"], fields["F"]))
            old = end
        work = 2*(o.nx*o.x.h)*(o.ny*o.y.h)*S*S/G
        naive = 2*sum(o.w)*S*S/G
        assert abs(work-fields["bulk"]) < 1.e-9
        yield dict(S=S/1.e6, margin=float(min(re)/o.scale), wall=work,
                   bulk=float(fields["bulk"]), naive_error=naive-work,
                   travel=peak(end.travel), age=peak(end.theta))


def directions(o, folder):
    """Recover a manufactured mixed/phase increment from differences of true rows."""
    system = System(o, 6)
    files = sorted(folder.glob("step*.npz"))
    for i, file in enumerate(files):
        mid, end = read(file)
        if abs(end.time-6.e-6) < 1.e-14:
            break
    old = read(files[i-1])[1]
    rng = np.random.default_rng(1818)
    for name, previous, state, h in (("mid", old, mid, mid.time-old.time), ("end", mid, end, 0.)):
        free = state.d > previous.d
        assert free.any()
        u = rng.normal(size=len(state.u))*1.e-5
        u[o.nu:] *= 10
        delta = (state.d-previous.d)*rng.normal(size=len(free))
        def residual(scale):
            return system.evaluate(old, state.u+u*scale, state.d+delta*scale,
                                   state.shear, h, end.slip)
        data = residual(0.)[4]
        for step in (1.e-3, 1.e-4, 1.e-5):
            plus, minus = residual(step), residual(-step)
            rm, rd = [(m-p)/(2*step) for p, m in zip(plus[:2], minus[:2])]
            du, dd = system.correction(rm, rd, data, free)
            mixed = peak(du-u)/peak(u)
            phase = peak(dd-delta[free])/peak(delta)
            if step == 1.e-4:
                assert mixed < 1.e-6 and phase < 1.e-6, (mixed, phase)
            yield dict(stage=name, step=step, mixed=float(mixed), phase=float(phase),
                       phase_tests=sum(free), force_action=float(peak(plus[2]-minus[2])/(2*step)))


if __name__ == "__main__":
    root, out = map(Path, sys.argv[1:])
    parents, controls = [], []
    for n, shift, width, height in ((2, 0, 6, 4), (3, 0, 6, 4), (4, 0, 6, 4),
                                    (4, 2, 6, 4), (2, 0, 8, 6), (3, 0, 8, 6)):
        o = Slab(n, shift, width, height)
        meta = dict(n=n, shift=shift, width=width, height=height)
        parents.append(dict(**meta, **preparation(o)))
        if n == 2 and width == 6:
            save(out/"actions.csv", list(directions(o, root/"2-0-6-82-128")))
        controls.extend(dict(**meta, **row) for row in twins(o))
    save(out/"parents.csv", parents)
    save(out/"twins.csv", controls)
