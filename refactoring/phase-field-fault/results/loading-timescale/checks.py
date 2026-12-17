"""Preparation, affine twins, revised queue recovery and independent entry work."""
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np

from loading import (Case, Bordered, State, G, peak, read, save, same, advance,
                     restore, reconstruct, audit, columns)
from hold import table, wide
from diagnose import exact_row
from variations import contributions


def controls(case):
    o = case.plane()
    solver = Bordered(o, case.pressure_MPa)
    old = State.initial(o)
    ref = reconstruct(o, old)
    raw = o.violation(old.d, o.core, ref["phase"])
    assert raw < o.tol and not old.slip.any() and not old.travel.any()
    assert not ref["spring"] and not ref["bulk"]
    times = [case.T*q for q in (.25, .5, .75, 1.)]+[case.T+q*1.e-6 for q in (8, 20, 32)]
    for t in times:
        mid, end = solver.trial(old, t, 0.)[:2]
        audit(o, solver, old, reconstruct(o, old), mid, end)
        for state in (mid, end):
            assert np.array_equal(state.d, o.base)
            assert not state.u.any() and not state.f.any() and not state.travel.any()
            assert peak(state.theta-np.where(state.theta > 0, wide(1)+state.time, 0.)) < 1.e-15
        old = end
    o.base = np.zeros_like(o.base)
    o.initial[:] = False
    old = State.initial(o)
    worst = 0.
    for t in times:
        mid, end, rm, re = solver.trial(old, t, case.shear(t))
        for state, rows in ((mid, rm), (end, re)):
            now = reconstruct(o, state)
            assert not any(x.any() for x in (state.d, state.u, state.theta, state.f, state.local,
                                             state.slip, state.travel, state.V, now["A"]))
            for test in (rows, now["phase"]):
                worst = max(worst, peak(test/o.scale-(1-(state.shear/85.e6)**2)))
                assert min(test) > 0 and worst < 1.e-13
            assert peak(now["t"]-state.shear) < 1.e-7
            energy = 2*o.nx*o.x.h*o.ny*o.y.h*state.shear**2/G
            assert abs(energy-now["bulk"]) < 1.e-9
        old = end
    return dict(case=case.name, raw=raw, preparation=ref["fracture"], zero_change=0,
                twin_margin=min(re)/o.scale, twin_error=worst, twin_bulk=energy)


def restart(root, out):
    case = Case(8)
    o = case.plane()
    folder = root/"work"/case.name
    first = table(folder/"events.csv")[0]
    checkpoint = folder/f"step{int(first['step']):04d}.npz"
    old, pending, queue = restore(case, checkpoint)
    assert pending.sum() == 1 and queue[0] == float(first["proposed"])
    # Keep only the outgoing interval. Deliberately reject the first
    # proposal and require the retried half and original target on resume.
    test, repeat = root/"outgoing", root/"resume"
    advance(case, test, o, old, pending, queue[:1], split_first=True)
    saved = test/"split0.npz"
    parent, release, targets = restore(case, saved)
    assert same(parent, old) and np.array_equal(pending, release)
    assert targets == [old.time+(queue[0]-old.time)/2, queue[0]]
    advance(case, repeat, o, parent, release, targets.copy())
    for j in (1, 2):
        file = f"step{j:04d}.npz"
        with np.load(test/file) as left, np.load(repeat/file) as right:
            assert all(np.array_equal(left[k], right[k]) for k in left.files)
    for key in vars(case):
        try:
            restore(replace(case, **{key: getattr(case, key)+1}), saved)
        except ValueError as error:
            assert str(error) == "checkpoint case mismatch"
        else:
            raise AssertionError(key)
    save(out/"restart.csv", [dict(case=case.name, parent=old.time, column=first["column"],
                                  revised=targets[0], original=targets[1], identical_steps=2,
                                  rejected_mismatches=len(vars(case)))])


def variations(folder, case):
    o = case.plane()
    solver = Bordered(o, case.pressure_MPa)
    for entry in table(folder/"events.csv"):
        j, idx, col = (int(entry[k]) for k in ("step", "row", "column"))
        old, release, queue = restore(case, folder/f"step{j-1:04d}.npz")
        assert not release.any()
        first = read(folder/f"step{j+1:04d}.npz")[0]
        born = (first.theta > 0) & (old.theta == 0)
        assert born.sum() == 8 and np.all(born[8*col:8*col+8])
        for sign, file in ((1, f"step{j:04d}"), (-1, f"high{j}")):
            state = read(folder/(file+".npz"))[1]
            moment = exact_row(o, state, idx)
            energy = contributions(o, state, idx)
            phase = o.local(state.u, state.d, state.shear, state.f)[1]
            virgin = o.allowed & ~np.broadcast_to(columns(state.d, o)[None, :, None, None], o.shape).ravel()
            rows = np.sort(phase[virgin])
            ties = np.count_nonzero(rows <= rows[0]+o.tol)
            assert sign*phase[idx] >= 0
            # Recheck each sign outside the roundoff-sensitive last bits.
            finish = float(entry["proposed"])
            delta = (finish-old.time)*.001
            probe = (max(state.time-delta, .5*(state.time+old.time)) if sign > 0
                     else min(finish, state.time+delta))
            _, other, _, residual = solver.trial(old, probe, case.shear(probe), release)
            wider = exact_row(o, other, idx)
            fd = contributions(o, other, idx)["fd"]*o.scale
            assert min(sign*x for x in (residual[idx], wider["exact"], wider["direct"], fd)) > o.tol
            yield dict(case=case.name, **entry, side="lo" if sign > 0 else "hi",
                       shear=state.shear, raw=phase[idx], exact=moment["exact"], direct=moment["direct"],
                       fd=energy["fd"]*o.scale, fd_error=energy["error"]*o.scale, tolerance=o.tol,
                       ties=ties, next_gap=rows[1]-rows[0], born=born.sum(), probe=probe,
                       wider=wider["exact"], wider_fd=fd)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    out = root/"data"
    if sys.argv[2] == "controls":
        restart(root, out)
        specs = [Case(T, peak_MPa=S, pressure_MPa=N)
                 for T in (8, 80, 800) for S, N in ((82, 6), (30, 6), (82, 70))]
        save(out/"controls.csv", list(map(controls, specs)))
    else:
        for event in sorted((root/"work").glob("*/events.csv")):
            folder = event.parent
            if not (folder/"rows.csv").exists():
                print(folder.name, flush=True)
                save(folder/"rows.csv", list(variations(folder, Case.parse(folder.name))))
