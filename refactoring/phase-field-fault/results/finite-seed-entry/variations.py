"""Independent trace contributions and feasible energy tests at contact."""
from pathlib import Path
import sys

import numpy as np
from scipy.sparse.linalg import splu
from scipy.optimize import brentq

from verify_history import read, table
from slab import Slab, G, ell, magnitude, density, peak, save, wide, columns, surface_rows
from coupled import State, System


def contributions(o, state, index):
    """Differentiate the volume and each interior face along one original test."""
    y, x = o.y, o.x
    D = state.d.reshape(o.shape)
    i, j, a, b = np.unravel_index(index, o.shape)
    test = np.zeros((3, 3), wide)
    test[a, b] = 1.
    result = dict(mass=o.scale)
    area = np.outer(y.w[:4], x.w[:8])

    def axis(name, m, p, direction, weights, h):
        penalty = flux = symmetric = 0.
        for sign in (-1, 1):
            other = (i+sign if direction == 0 else i, j+sign if direction else j)
            if min(other) < 0 or other[0] >= o.ny or other[1] >= o.nx:
                continue
            this, that, E = D[i, j], D[other], test
            if direction:
                this, that, E = this.T, that.T, E.T
            # Use the current cell's outward normal and its trace first.
            left, right = (2, 0) if sign == 1 else (0, 2)
            jump = m@(this[left]-that[right])
            slope = 2/h*(m@(this[left]-this[1]+that[1]-that[right]))
            v = m@E[left]
            dv = 2/h*(m@(E[left]-E[1]))
            penalty += 180/h*weights@(jump*v)
            flux -= weights@(slope*v)
            symmetric -= weights@(jump*dv)
        factor = density*ell**2
        basis = (m, p) if direction else (p, m)
        grad, derivative = [basis[0]@coeff@basis[1].T for coeff in (D[i, j], test)]
        result.update({name+"_gradient": 2*factor*np.sum(area*grad*derivative),
                       name+"_penalty": factor*penalty, name+"_flux": factor*flux,
                       name+"_test_flux": factor*symmetric})

    axis("s", y.phase, x.gradient, 1, y.w[:4], x.h)
    axis("r", x.phase, y.gradient, 0, x.w[:8], y.h)
    phi = o.N@state.d
    H = magnitude*phi*(1+phi)/(1-phi)**2
    Y = (state.shear-state.f)/G+(o.B@state.u).reshape(-1, o.ns)
    v = o.N[:, [index]].toarray().ravel()
    result["drive"] = -G/2*o.w@(v*magnitude*(1+3*phi)/(1-phi)**3*(Y.ravel()/(1+H))**2)
    raw = sum(result.values())
    rd = o.local(state.u, state.d, state.shear, state.f)[1]
    assert abs(raw-rd[index]) < o.tol

    # Independent energy differences at fixed station multipliers and wall
    # load, re-equilibrating displacement and pressure for each feasible probe.
    # Polarize around the stationary mixed state to avoid losing the tiny work.
    residual = o.K@state.u-o.B.T@(o.w*H/(1+H)*Y.ravel())
    def quotient(step):
        # F = m d(1+d) / [(1-d)^2 + m d(1+d)]. Evaluate the difference
        # only on the touched cell, retaining extra precision there.
        touched = v > 0
        d = phi[touched]+step*v[touched]
        H1 = magnitude*d*(1+d)/(1-d)**2
        delta = np.zeros_like(phi)
        delta[touched] = (H1-H[touched])/((1+H1)*(1+H[touched]))
        F1 = H/(1+H)+delta
        K = o.K-o.B.T@o.B.multiply(np.asarray(o.w*F1, float)[:, None])
        load = o.B.T@(o.w*delta*Y.ravel())-residual
        du = splu(K.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=.001).solve(
            np.asarray(load, float))
        mechanical = -G/2*((o.w*delta)@(Y.ravel()**2)+load@du)
        surface = step*(o.surface0[index]+(o.L[[index]]@state.d)[0]+.5*step*o.L[index, index])
        return (surface+mechanical)/step
    forward = quotient(1.e-6)
    refined = quotient(5.e-7)
    difference = abs(2*refined-forward-raw)/o.scale
    assert difference < 2.e-8, (index, difference)
    return dict(row=index, cell_s=j, cell_r=i, basis_s=b, basis_r=a, assembled=float(rd[index]/o.scale),
                **{k: float(v/o.scale) for k, v in result.items()}, total=float(raw/o.scale),
                fd=float((2*refined-forward)/o.scale), error=float(difference))


def signed_zero(o, state, column):
    """One-sided zero-slip limit at a newborn column for the releasing mode."""
    drive = o.local(state.u, state.d, state.shear, state.f)[1]
    row = int(np.argmin(np.where(o.column_masks[column], drive, np.inf)))
    virgin = o.allowed & ~np.broadcast_to(columns(state.d, o)[None, :, None, None], o.shape).ravel()
    assert drive[row] <= min(drive[virgin])+o.tol
    margins = np.sort(drive[virgin])/o.scale
    mode = o.N[:, [row]].toarray().ravel()
    Z = state.shear/G+o.B@state.u
    section = slice(8*column, 8*column+8)
    f = state.f.copy()
    f[section] = G*o.integral(mode*Z)[section]/o.integral(mode)[section]
    A = magnitude*mode.reshape(-1, o.ns)*(Z.reshape(-1, o.ns)-f/G)
    delta = (G*magnitude/2)*(o.w@(mode*(Z.reshape(-1, o.ns)-f/G).ravel()**2))
    return dict(next_margin=margins[1], ties=sum(margins-margins[0] <= o.tol/o.scale),
                zero_slip_row=float((surface_rows(o, state.d)[row]-delta)/o.scale),
                balanced_Pa=float(np.mean(f[section])), signed_m=float(peak(o.integral(A))),
                absolute_m=float(peak(o.integral(abs(A)))))


def coefficient(o, pressure, folder, step):
    """Clamp existing zero coefficients to locate their first release."""
    parent = read(folder/f"step{step-1:04d}.npz")[1] if step > 1 else State.initial(o)
    end = read(folder/f"step{step:04d}.npz")[1]
    system = System(o, pressure)
    allowed = o.allowed.copy()
    mask = (parent.d == 0) & allowed & np.repeat(columns(parent.d, o)[None, :], o.ny, 0).repeat(9, 1).ravel()
    o.allowed = allowed & (parent.d > 0)
    def trial(fraction):
        if fraction == 0:
            return parent, o.local(parent.u, parent.d, parent.shear, parent.f)[1]
        _, state, _, rows = system.trial(parent, parent.time+fraction*(end.time-parent.time),
                                         parent.shear+fraction*(end.shear-parent.shear))
        return state, rows
    def margin(t):
        return min(trial(t)[1][mask])/o.scale
    try:
        left, right = margin(0.), margin(1.)
        if left <= 0:
            root = 0.
        elif right >= 0:
            raise ArithmeticError(("Unbracketed coefficient", left, right))
        else:
            root = brentq(margin, 0., 1., xtol=1.e-9)
        state, rows = trial(root)
        index = int(np.argmin(np.where(mask, rows, np.inf)))
    finally:
        o.allowed = allowed
    return dict(time=state.time, S=state.shear, lower=left, upper=right,
                **contributions(o, state, index))


def rows(folder):
    n, k, pressure, load, steps, *box = map(int, folder.name.split("-"))
    o = Slab(n, k, *box)
    release = int(table(folder/"summary.csv")[0]["release"])
    if release:
        save(folder/"coefficient.csv", [coefficient(o, pressure, folder, release)])
    if (folder/"crossings.csv").exists():
        tests = []
        system = System(o, pressure)
        for j, row in enumerate(table(folder/"crossings.csv")):
            step = int(row["step"])
            parent = read(folder/f"step{step-1:04d}.npz")[1]
            lo = read(folder/f"step{step:04d}.npz")[1]
            hi = read(folder/f"hi{j}.npz")[1]
            idx = int(row["row"])
            # A tightly bracketed side can be within roundoff of zero.
            # Require a signed test independent of those last bits on both
            # sides, using exactly the incoming parent and original load.
            stop = float(row["discarded"])
            for side, state, sign in (("low", lo, 1), ("high", hi, -1)):
                contact = contributions(o, state, idx)
                assert sign*contact["assembled"] >= 0
                clock = np.clip(state.time-sign*.001*(stop-parent.time), parent.time, stop)
                if clock == parent.time:
                    probe = parent
                else:
                    shear = load*1.e6*min(clock/8.e-6, 1.)
                    probe = system.trial(parent, clock, shear)[1]
                check = contributions(o, probe, idx)
                assert min(sign*check[k] for k in ("assembled", "total", "fd")) > check["error"]
                tests.append(dict(side=side, t=state.time, S=state.shear,
                                  **contact, probe_time=clock, probe_row=check["total"],
                                  probe_fd=check["fd"], probe_error=check["error"],
                                  **signed_zero(o, state, int(row["column"]))))
        save(folder/"directions.csv", tests)


if __name__ == "__main__":
    for folder in sys.argv[1:]:
        rows(Path(folder))
