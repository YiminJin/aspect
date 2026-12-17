"""Independently integrate the intact exterior row from Q2 nodal values."""
from pathlib import Path
import sys

import numpy as np

from native import (Runs, Case, G, ell, peak, reconstruct, same, read, save,
                    columns, restore, table, prior)
sys.path.insert(0, str(prior))
from checks import blocked
from diagnose import exact_row
from coupled import b, Dc


def displacement(o, state):
    """Undo symmetry and exterior Dirichlet elimination in the positive quadrant."""
    shape = (2*o.ny+1, 2*o.nx+1)
    along, normal = np.zeros(shape), np.zeros(shape)
    split = (2*o.ny-1)*2*o.nx
    along[1:-1, :-1] = state.u[:split].reshape(along[1:-1, :-1].shape)
    normal[:-1, 1:-1] = state.u[split:o.nu].reshape(normal[:-1, 1:-1].shape)
    return along, normal


def basis(t):
    """Nodal Q2, derivative with respect to unit coordinate and Bernstein DGQ2."""
    return (np.c_[(1-t)*(1-2*t), 4*t*(1-t), t*(2*t-1)],
            np.c_[4*t-3, 4-8*t, 4*t-1],
            np.c_[(1-t)**2, 2*t*(1-t), t*t])


def rms(o, state, index, order):
    i, j, a, b = np.unravel_index(index, o.shape)
    z, w = np.polynomial.legendre.leggauss(order)
    P, dP, B = basis(.5*(1+z))
    u, v = (field[2*i:2*i+3, 2*j:2*j+3] for field in displacement(o, state))
    stress = state.shear+G*(dP@u@P.T/o.y.h+P@v@dP.T/o.x.h)
    weight = np.outer(w*B[:, a], w*B[:, b])
    assert abs(weight.sum()/4-1/9) < 1.e-14
    return np.sqrt(np.sum(stress**2*weight)/weight.sum()), np.sqrt(w@(stress**2)@w/4)


def check(o, case, state, stage):
    terms = reconstruct(o, state)
    raw = o.local(state.u, state.d, state.shear, state.f)[1]
    row = np.argmin(np.where(o.allowed, np.inf, terms["phase"]))
    i, j, r, s = np.unravel_index(row, o.shape)
    support = np.flatnonzero(columns(state.d, o))
    gap = (o.nx-support[-1]-1)*o.x.h/ell
    shape = state.d.reshape(o.shape)
    # Require the entire stencil to be intact, including the far trace of each face.
    stencil = shape[max(0, i-1):i+2, max(0, j-1):j+2]
    assert not stencil.any() and not state.f[8*j:8*j+8].any()
    moment = exact_row(o, state, row)
    assert abs(moment["surface"]-o.scale) < 1.e-13
    assert moment["penalty"] == moment["consistency"] == 0
    coarse, _ = rms(o, state, row, 4)
    fine, wrong = rms(o, state, row, 6)
    estimate = 1-(fine/85.e6)**2
    actual = raw[row]/o.scale
    error = abs(estimate-actual)
    assert abs(coarse-fine) < 1.e-6 and error < 1.e-12
    assert abs(estimate-terms["phase"][row]/o.scale) < 1.e-12
    assert (estimate < 0) == (actual < 0)
    return dict(case=case.name, stage=stage, time=state.time, row=row, x=(j+s/2)*o.x.h/ell,
                y=(i+r/2)*o.y.h/ell, gap=gap, max_stencil=peak(stencil),
                resistance=peak(state.f[8*j:8*j+8]), surface=moment["surface"], mass=o.scale,
                penalty=moment["penalty"], consistency=moment["consistency"],
                rms=fine, difference=abs(coarse-fine), normalized=estimate, direct=actual,
                error=error, scaled=error/(o.tol/o.scale), unweighted=wrong,
                wrong_margin=1-(wrong/85.e6)**2,
                weak=peak(o.integral(terms["H"]))*case.pressure_MPa*1.e6*b/(G*Dc))


def inspect(runs, case):
    o = case.plane()
    folder, files = runs.steps(case, o)
    if not folder or not (folder/"stop.csv").is_file():
        return
    status, = table(folder/"stop.csv")
    assert status["cause"] == "wall"
    # Re-create the rejected attempt, including a possible event search.
    result = blocked(folder, case)
    old, release, queue = restore(case, folder/"failed_parent.npz")
    assert same(old, read(files[-1])[1])
    rows = [check(o, case, state, tag) for tag, state in zip(
            ("accepted", "mid", "end"), (old, *read(folder/"failed.npz")))]
    first = next(row for row in rows if row["normalized"] <= 0)
    assert rows[0]["normalized"] > 0 and first["time"] == float(status["stage"])
    assert first["row"] == int(status["row"])
    result.update(first_stage=first["stage"], row=first["row"], queue_size=len(queue))
    dest = runs.output(case)
    dest.mkdir(exist_ok=True, parents=True)
    save(dest/"stop.csv", [result])
    save(dest/"wall.csv", rows)
    print(case.name, [(r["row"], r["rms"], r["normalized"]) for r in rows], flush=True)


if __name__ == "__main__":
    runs = Runs(*map(Path, sys.argv[1:5]))
    for name in sys.argv[5:]:
        inspect(runs, Case.parse(name))
