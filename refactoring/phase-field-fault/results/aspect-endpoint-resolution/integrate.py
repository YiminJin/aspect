"""Independent full-plane FE trajectories. SI clocks, no input from native runs."""
import argparse
import ctypes
from dataclasses import replace
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent/"aspect-sustained-growth"))
import check20b as prior
from chart import loading, columns, table, wide
from mechanics import initial
from propagate import minimum
from steering import Steering
from balance19c import recover, audit


def configuration(run):
    spec = replace(prior.inputs("3_f_0_split"), refinement={"A": 1, "B": 2, "D": 4}[run])
    targets = list(spec.targets())
    count = {"A": 106, "B": 205, "D": 410}[run]
    assert targets[count-1] == spec.T and targets[-1] == spec.T + 36.e-6
    assert len(targets) == count + 288*spec.refinement
    assert np.allclose(np.diff(targets[count-1:]), 125.e-9/spec.refinement, rtol=5.e-13, atol=0)
    return spec


def full_plane(spec):
    solver = Steering(spec.plane(), spec)
    solver.library = ctypes.CDLL(os.environ["UMFPACK"])
    assert solver.lift is None and solver.o.ns == 304 and not spec.dose_MPa
    return solver


def locate(solver, parent, proposal, width=5.e-18, aim=2.e-15):
    """Interpolate the signed lower reaction, then probe the other side.

    Tighten both signs independently of the positive-pair retry. All clocks
    are binary64, including probes formed with extended-precision margins.
    """
    o, spec = solver.o, solver.spec
    left, right = float(parent.time), float(proposal[1].time)
    duration = right-left
    lower = minimum(o, parent, recover(solver, parent)["phase"])
    upper = minimum(o, proposal[1], proposal[3])
    a, b = lower.min(), upper.min()
    assert b < 0 and a >= -max(o.tol/o.mass)
    lo, hi = None, proposal
    probes = []

    for k in range(64):
        gap = right-left
        adjacent = np.nextafter(left, right) == right
        if lo and gap < 2.e-6*duration and (adjacent or (a <= 4*aim and gap <= width)):
            ties = np.flatnonzero((lower <= a+1.e-12) & (upper <= b+1.e-12))
            assert 0 <= a < 2.e-9 and b < 0 and len(ties)
            return lo, hi, ties, probes

        assert not adjacent, (left, right, a, b)
        t = float(left+gap*(a-aim)/(a-b))
        if lo and a <= 4*aim and gap > width:
            t = left+min(gap/2, .75*width)
        if not left < t < right:
            # Very close to one end: test the adjacent clock first.
            t = np.nextafter(left, right) if t <= left else np.nextafter(right, left)
        if k >= 8 and k % 2 == 0:
            t = left+gap/2
        assert left < t < right
        result = solver.trial(parent, t, spec.shear(t))
        rows = minimum(o, result[1], result[3])
        value = rows.min()
        probes.append(dict(time=t, margin=value, row=rows.argmin()))
        if value >= 0:
            left, lo, lower, a = t, result, rows, value
        else:
            right, hi, upper, b = t, result, rows, value
    raise ArithmeticError(("bracket", left, right, a, b))


def attempt(solver, parent, pending, target):
    spec, o = solver.spec, solver.o
    assert parent.time < target and not parent.time < spec.T < target
    proposal = solver.trial(parent, target, spec.shear(target), pending)
    mid, end, rm, re = proposal
    assert np.array_equal(columns(mid.d, o) & ~columns(parent.d, o), pending)
    loading.check_increment(spec, solver.N, parent, mid, end)

    def loss(state, reactions):
        return (minimum(o, state, reactions) < -o.tol/o.mass).any()

    if not (loss(mid, rm) or loss(end, re)):
        return proposal, None, [], []
    if pending.any() or not loss(end, re):
        raise ArithmeticError("separate entries")
    lo, hi, ties, probes = locate(solver, parent, proposal)
    if loss(lo[0], lo[2]):
        raise ArithmeticError("earlier midpoint entry")
    # Recompute after shortening from the same immutable parent.
    repeat = solver.trial(parent, lo[1].time, spec.shear(lo[1].time), pending)
    lower = minimum(o, repeat[1], repeat[3])
    upper = minimum(o, hi[1], hi[3])
    assert 0 <= lower.min() < 2.e-9 and upper.min() < 0
    assert np.array_equal(ties, np.flatnonzero((lower <= lower.min()+1.e-12) &
                                              (upper <= upper.min()+1.e-12)))
    entries = [dict(row=i, column=i//9 % o.nx, lo=lo[1].time, hi=hi[1].time, proposed=target,
                    probes=len(probes), low=lower[i], high=upper[i],
                    repeat=(lo[3][i]-repeat[3][i])/o.mass[i]) for i in ties]
    return repeat, hi, entries, probes


def advance(folder, solver, parent, pending, queue):
    """Each queue contains absolute proposed times, retained over permissions."""
    spec, o = solver.spec, solver.o
    wall, cpu = time.perf_counter(), time.process_time()
    folder.mkdir(parents=True)
    start = recover(solver, parent)
    loading.snapshot(folder/"start.npz", spec, parent, parent, parent, pending, queue)
    rows, events, retries, probes, costs = [], [], [], [], []
    j = 0
    correction0 = solver.corrections

    def flush():
        costs.append(dict(step=j, time=parent.time, retries=len(retries), probes=len(probes),
                          corrections=solver.corrections-correction0, cpu=time.process_time()-cpu,
                          wall=time.perf_counter()-wall, peak_KiB=resource.getrusage(0).ru_maxrss))
        for name, records in (("audit", rows), ("events", events), ("retries", retries),
                              ("probes", probes), ("cost", costs)):
            prior.save(folder/(name+".csv"), records)
        print(folder.name, j, parent.time*1.e6, len(events), costs[-1], flush=True)

    while queue:
        j += 1
        assert j <= 750*spec.refinement + 2048
        while True:
            try:
                pair, hi, entries, search = attempt(solver, parent, pending, queue[0])
                break
            except (ArithmeticError, RuntimeError) as error:
                retries.append(dict(step=j, time=parent.time, target=queue[0], cause=str(error)))
                print(retries[-1], flush=True)
                loading.snapshot(folder/f"retry{len(retries)}.npz", spec, parent, parent, parent, pending, queue)
                if queue[0]-parent.time < 1.e-13 or len(retries) > 30:
                    flush()
                    raise
                queue.insert(0, .5*(parent.time+queue[0]))
        mid, end = pair[:2]
        checks, work, final = audit(spec, solver, parent, start, mid, end)
        for row in checks:
            for key, limit in prior.bounds.items():
                assert {**row, **work}[key] < limit, (j, key, row, work)
        pending = np.zeros(o.nx, bool)
        if entries:
            loading.snapshot(folder/f"high{j:04d}.npz", spec, parent, *hi[:2], pending, queue[1:])
            pending[[r["column"] for r in entries]] = True
            probes.extend(dict(step=j, **r) for r in search)
            events.extend(dict(step=j, **r) for r in entries)
        else:
            assert end.time == queue.pop(0)
        loading.snapshot(folder/f"step{j:04d}.npz", spec, parent, mid, end, pending, queue)
        rows.extend(dict(step=j, **row, **work) for row in checks)
        parent, start = end, final
        if entries or j % 25 == 0 or not queue:
            flush()
    assert not pending.any()


def run(root, name):
    assert __debug__
    spec = configuration(name)
    solver = full_plane(spec)
    advance(root/name, solver, initial(solver.o, spec.birth_age),
            np.zeros(solver.o.nx, bool), list(spec.targets()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("name", choices=["A", "D"])
    run(**vars(parser.parse_args()))
