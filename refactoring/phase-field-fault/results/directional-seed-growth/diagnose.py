"""Independent energy derivatives, failed 18B row and linear-system equivalence."""
import sys
from pathlib import Path
import time

import numpy as np

from hold import (Plane, Slab, System, restore, audit, reconstruct, table, ell,
                  G, peak, read, save, wide)
from advance import unpack, reload
from linear import Bordered
from slab import density, magnitude
from variations import contributions


def exact_row(o, state, index):
    """Polarize the AT1 quadratic energy using exact Bernstein moments.

    Derivative of the reduced mechanical potential at fixed q and f.
    Only this term uses the native (nonpolynomial) quadrature.
    """
    i, j, a, b = np.unravel_index(index, o.shape)
    D = state.d.reshape(o.shape)
    cell = D[i, j]
    M = np.array([[6, 3, 1], [3, 4, 3], [1, 3, 6]], wide)/30
    K = np.array([[4, -2, -2], [-2, 4, -2], [-2, -2, 4]], wide)/3
    hx, hy = wide(o.x.h), wide(o.y.h)
    gradient = hy/hx*(M@cell@K)[a, b]+hx/hy*(K@cell@M)[a, b]
    penalty = consistency = slope_term = 0.
    for axis, h, width, first, second in ((0, hy, hx, a, b), (1, hx, hy, b, a)):
        for direction in (-1, 1):
            ni, nj = (i+direction, j) if axis == 0 else (i, j+direction)
            if not (0 <= ni < o.ny and 0 <= nj < o.nx):
                continue
            p, q = cell, D[ni, nj]
            if axis == 1:
                p, q = p.T, q.T
            face = 1+direction
            jump = p[face]-q[2-face]
            mean = (p[face]-p[1]+q[1]-q[2-face])/h
            trace = int(first == face)
            # This direction lives on one side. Its mean slope is half
            # the one-sided Bernstein derivative.
            slope = (trace-int(first == 1))/h
            penalty += 90*width/h*trace*(jump@M[:, second])
            consistency -= width*((mean*trace+jump*slope)@M[:, second])
            slope_term -= width*slope*(jump@M[:, second])
    area = 2*density*ell**2
    surface = density*hx*hy/9+area*(gradient+penalty+consistency)
    sy, sx = slice(4*i, 4*i+4), slice(8*j, 8*j+8)
    strain = (o.B@state.u).reshape(-1, o.ns)[sy, sx]+(state.shear-state.f[sx])/G

    def shapes(z):
        x = (z.astype(wide)+1)/2
        return np.column_stack(((1-x)**2, 2*x*(1-x), x**2))
    x, y = shapes(o.x.z), shapes(o.y.z)
    phi = y@cell@x.T
    v = np.outer(y[:, a], x[:, b])
    derivative = magnitude*(1-phi)*(1+3*phi)/((1-phi)**2+magnitude*phi*(1+phi))**2
    mechanical = -G/2*np.sum(np.outer(o.dr[sy], o.ds[sx])*strain**2*v*derivative)
    direct = reconstruct(o, state)["phase"][index]
    assembled = Slab.variation(o, state.d)[index]
    trace = o.variation(state.d)[index]
    assert abs(surface+mechanical-direct) < o.tol/10
    return dict(time=state.time, row=index, d=state.d[index], surface=surface,
                penalty=area*penalty, consistency=area*consistency, drive=mechanical,
                exact=surface+mechanical, direct=direct, tolerance=o.tol,
                incremental=direct+(assembled-trace), assembly_shift=assembled-trace,
                moment_error=surface+mechanical-direct, doubled_slope_error=area*slope_term)


def repair(folder, out):
    o = Plane(3)
    old = read(folder/"incoming.npz")[1]
    mid, end = read(folder/"failed.npz")
    index = 170
    assert end.d[index] > mid.d[index]
    rows = [dict(test="rejected", **exact_row(o, end, index))]
    assert abs(rows[0]["incremental"]) < o.tol < rows[0]["direct"]
    assert abs(rows[0]["doubled_slope_error"]) > 1.e-3
    for method in (System, Bordered):
        solver = method(o, 6)
        m, e, _, _ = solver.trial(old, end.time, end.shear)
        checks, energy, _ = audit(o, solver, old, reconstruct(o, old), m, e)
        rows.append(dict(test=method.__name__, **exact_row(o, e, index)))
        print(method.__name__, solver.corrections, peak(e.d-end.d),
              max(r["row"] for r in checks), energy["identity"])
    print(rows[0])
    save(out/"cancellation.csv", rows)


def linear(parents, out):
    records = []
    for n, shift, width, height in [(3, 0, 6, 4), (4, 0, 6, 4), (4, 2, 6, 4), (3, 0, 8, 6)]:
        o = Plane(n, shift, width, height)
        suffix = "" if width == 6 else "-8-6"
        old = restore(o, parents/f"{n}-{shift}-6-82-64{suffix}")
        stages = []
        for method in (System, Bordered):
            solver = method(o, 6)
            start = time.process_time()
            mid, end, _, _ = solver.trial(old, 16.125e-6, old.shear)
            seconds = time.process_time()-start
            checks, energy, _ = audit(o, solver, old, reconstruct(o, old), mid, end)
            stages.append((mid, end))
            diff = {field: max(peak(getattr(x, field)-getattr(y, field))
                               for x, y in zip(stages[0], stages[-1]))
                    for field in ("d", "u", "V", "f", "theta", "slip")}
            assert diff["d"] < 1.e-12 and diff["slip"] < 1.e-15
            records.append(dict(n=n, shift=shift, width=width, method=method.__name__,
                                corrections=solver.corrections, cpu=seconds, **diff,
                                worst=max(row["ratio"] for row in checks)))
    save(out/"linear.csv", records)


def probe(o, folder, event, N, S, side):
    """Use a wider constrained trial if the localized sign is lost to roundoff."""
    j, row = int(event["step"]), int(event["row"])
    old, release, queue = reload(folder/f"step{j-1:04d}.npz")
    assert not release.any()
    delta = (queue[0]-old.time)*1.e-3
    if side == "low":
        time = max(float(event["lo"])-delta, (old.time+float(event["lo"]))/2)
    else:
        time = min(float(event["hi"])+delta, queue[0])
    load = S*1.e6*min(1., time/8.e-6)
    _, state, _, rows = Bordered(o, N).trial(old, time, load, release)
    check = exact_row(o, state, row)
    variation = contributions(o, state, row)
    fd = variation["fd"]*o.scale
    sign = 1 if side == "low" else -1
    assert all(sign*v > o.tol for v in (rows[row], check["direct"], check["exact"], fd))
    return dict(probe=time, raw=rows[row], checked=check["direct"], moment=check["exact"], energy=fd)


def events(folder):
    o, N, S, _, _ = unpack(folder.name)
    results = []
    for event in table(folder/"events.csv"):
        j, row = int(event["step"]), int(event["row"])
        for side, file in (("low", f"step{j:04d}"), ("high", f"high{j}")):
            state = read(folder/(file+".npz"))[1]
            exact = exact_row(o, state, row)
            variation = contributions(o, state, row)
            original = o.local(state.u, state.d, state.shear, state.f)[1][row]
            assert (original < 0) == (side == "high")
            wider = dict.fromkeys(("probe", "raw", "checked", "moment", "energy"), "")
            if min(abs(original), abs(exact["direct"]), abs(exact["exact"])) <= o.tol:
                wider = probe(o, folder, event, N, S, side)
            else:
                assert (exact["direct"] < 0) == (exact["exact"] < 0) == (side == "high")
            results.append(dict(step=j, side=side, **exact, original=original, **wider,
                                fd=variation["fd"]*o.scale, fd_error=variation["error"]*o.scale))
    save(folder/"rows.csv", results)


def local_rows(root):
    """Probe a moving test in the target station's cell on both local clocks."""
    for file in sorted((root/"local").glob("*.csv")):
        history = table(file)
        o = unpack(history[0]["case"])[0]
        for trial in (history[0], history[-1]):
            directory = root/"local"/(file.stem+"_"+trial["split"])
            t = float(trial["right"] or trial["at"])
            endpoint = table(directory/"audit.csv")[1::2]
            j, = [i for i, r in enumerate(endpoint, 1) if abs(float(r["clock"])-t) < 1.e-17]
            mid, state = read(directory/f"step{j:04d}.npz")
            col = int(float(trial["station"])*ell/o.x.h)
            growth = (state.d-mid.d)*o.column_masks[col]
            index = int(np.argmax(growth))
            assert growth[index] > 0
            exact = exact_row(o, state, index)
            variation = contributions(o, state, index)
            yield dict(case=trial["case"], event=trial["event"], split=trial["split"],
                       change=growth[index], **exact, fd=variation["fd"]*o.scale,
                       fd_error=variation["error"]*o.scale)


if __name__ == "__main__":
    root, parents, out = map(Path, sys.argv[1:4])
    repair(root/"original", out)
    linear(parents, out)
    for path in sorted((root/"work").glob("*/axes.csv")):
        if (path.parent/"events.csv").exists():
            events(path.parent)
    if any((root/"local").glob("*.csv")):
        save(out/"local_rows.csv", list(local_rows(root)))
