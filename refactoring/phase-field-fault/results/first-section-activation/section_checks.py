"""Discriminating controls for entry, original physical rows and the obstacle."""
from math import pi, sqrt
from pathlib import Path
import sys

import numpy as np
from numpy.polynomial.legendre import leggauss

from obstacle import Obstacle, Section, G, Kf, ell, m, branch, cohesion, limit, precision, unit
from front import save


def native(s, D, tau):
    """Independent SI rows from physical derivatives, separate traces and 16 points."""
    xi, w = leggauss(16)
    w = w*s.dz/2
    B = np.array([(1-xi)**2/4, (1-xi**2)/2, (1+xi)**2/4])
    gradient = np.array([xi-1, -2*xi, 1+xi])/s.dz
    cells = D[s.ids].reshape(-1, 3)
    d = cells@B
    drive = m*(1+3*d)/(1-d)**3*tau**2/(2*G)
    rows = ((Kf-drive)*w)@B.T + 2*Kf*ell**2*((cells@gradient)*w)@gradient.T
    jump = cells[:-1, 2]-cells[1:, 0]
    left = np.array([0., -2., 2.])/s.dz
    right = np.array([-2., 2., 0.])/s.dz
    flux = cells[:-1]@left+cells[1:]@right
    penalty = 180*jump/s.dz
    face = np.zeros_like(rows)
    face[:-1, 2] += penalty-flux
    face[1:, 0] -= penalty-flux
    face[:-1] -= jump[:, None]*left
    face[1:] -= jump[:, None]*right
    I = np.sum((m*d*(1+d)/(1-d)**2)*w)
    return rows.ravel(), Kf*ell**2*face.ravel(), I


def unsplit():
    ob = Obstacle(64)
    s = ob.mesh
    # Test a smooth trial and a discontinuous direction with off-centre support.
    positive = [.05*limit(s.control_x), .01*(np.arange(s.count) % 7 == 3)]
    for epsilon in (5., 1., .1, .01, .001, 1.e-5, 1.e-7, 1.e-9, 1.e-11):
        start, end = cohesion-3*epsilon, cohesion+epsilon
        mid = .5*(start+end)
        assert ob.intact(start) > 0 and ob.intact(mid) > 0 and ob.intact(end) < 0
        r, face, I = native(s, ob.zero, precision(end)*1.e6)
        assert I == 0 and not face.any() and r[1:-1].max() < 0
        assert abs(r[1]/(Kf*s.mass[1])-ob.intact(end)) < 2.e-15
        contractions = []
        for D in positive:
            volume, faces, I = native(s, D, 0.)
            assert I > 0  # zero prescribed slip therefore forces tau=0
            full = D[s.ids]
            work = full@(volume+faces)
            assert work > 0
            predicted = Kf*full@(s.mass+s.stiffness@full)
            assert abs(work/predicted-1) < 5.e-13
            contractions.append(float(work))
        yield dict(epsilon=epsilon, S0=start, Sm=mid, Se=end, midpoint=ob.intact(mid),
                   endpoint=ob.intact(end), row_J_m2=float(r[1]), Vm=0., Ue=0.,
                   smooth_J_m2=contractions[0], jump_J_m2=contractions[1], admissible=0)


def derivatives():
    ob = Obstacle(64)
    s = ob.mesh
    # Nonuniform, discontinuous field. Stay above the fixed nonzero obstacle.
    y = (.35+.07*np.sin(np.arange(s.count))).astype(precision)
    y[0] = 0
    p = 1.08
    direction = y*np.cos(2*s.control_x)
    change = .23
    for u in (0., 5.e-27, .058/unit, .05):
        r, q, jac = ob.system(u, y, p, True)
        action = jac@np.r_[direction, change]
        frozen = jac@np.r_[direction, 0.]
        if u:
            D = u*y
            volume, faces, I = native(s, D, precision(1-u*p)*cohesion*1.e6)
            scaled = Kf*ell*u*r
            raw_error = max(abs(volume+faces-scaled))
            assert raw_error < 2.e-10 and abs(I*(1-u*p)*cohesion*1.e12/(G*u*unit)-1-q) < 3.e-15
            if u > 1.e-5:
                assert max(abs(volume-scaled)) > .1
        for step in (1.e-2, 1.e-3, 1.e-4, 1.e-5):
            def value(alpha):
                test = y+alpha*direction
                assert (test >= .5*y).all() and u*test.max() < 1.
                row, moment = ob.system(u, test, p+alpha*change)
                return np.r_[s.fold.T@row, moment]
            diff = (value(step)-value(-step))/(2*step)
            error = max(abs(diff-action))
            wrong = max(abs(diff-frozen))
            if step == 1.e-4:
                assert error < 1.e-8 < .001 < wrong
            yield dict(u=u, step=step, action=float(max(abs(action))), error=float(error),
                       constraint=float(abs(diff[-1]-action[-1])), frozen_p=float(wrong),
                       raw_J_m2=float(raw_error) if u else "", omitted_faces_J_m2=float(
                           max(abs(volume-scaled))) if u else "")


def space():
    for n in (32, 64, 128, 256, 512, 1024, 2048):
        ob = Obstacle(n)
        s = ob.mesh
        lower = ob.zero
        for U in (0., 5.79629464255455e-25, .01, .05776639549656):
            u = U/unit
            phase = ob.solve(u, lower)
            full = phase.y[s.ids]
            tau = (1-precision(u)*phase.p)*cohesion*1.e6
            volume, faces, I = native(s, phase.D, tau)
            r, _ = ob.system(u, phase.y, phase.p)
            mismatch = max(abs(volume+faces-Kf*ell*u*r))
            slip = I*tau/G
            assert mismatch < 1.e-10 and abs(slip-U*1.e-6) <= 1.e-13*U*1.e-6
            extent = np.max(abs(s.nodes[:-1][full.reshape(-1, 3).max(axis=1) > 0]))
            target = 2*sqrt(3)/pi if not U else branch.reduction(U)/u
            y_limit = max(abs(s.N@full-limit(s.x)))
            if n == 2048:
                assert abs(phase.p-target) < 5.e-9
                if u < 1.e-10:
                    assert y_limit < 1.e-5 and abs(extent-pi/sqrt(3)) <= s.dx
            row = dict(cells=n, U=U, p=phase.p, p_error=phase.p-target,
                       peak_y=float(phase.y[-1]), limit_error=float(y_limit), edge=extent,
                       raw_difference_J_m2=float(mismatch), slip_m=float(slip),
                       positive=np.count_nonzero(full), min_increment=float(min(phase.D-lower)),
                       overlap_D="", overlap_p="", overlap_T_MPa="", **phase.rows)
            if U >= .01:
                # The original 9B calibration has identical dimensionless phase and rho.
                unscaled, _ = branch.solve(Section(n), u, lower, u*limit(s.control_x))
                assert unscaled is not None
                difference = float(max(abs(phase.D-unscaled["D"])))
                loss_error = float((1-unscaled["t"]/1000)/u-phase.p)
                assert difference < 1.e-12 and abs(loss_error) < 1.e-8
                row.update(overlap_D=difference, overlap_p=loss_error,
                           overlap_T_MPa=loss_error*u*cohesion)
                check = Obstacle(n, 16).solve(u, lower)
                row["quadrature_p"] = abs(check.p-phase.p)
                assert row["quadrature_p"] < 2.e-12
            else:
                row["quadrature_p"] = ""
            yield row
            lower = phase.D


def retained():
    # Enforce a strictly positive lower bound outside the compact branch.
    ob = Obstacle(128)
    s = ob.mesh
    old = ob.zero.copy()
    index = np.argmin(abs(s.control_x+3))
    old[index] = 2.e-8
    old.setflags(write=False)
    u = .01/unit
    phase = ob.solve(u, old)
    assert phase.D[index] == old[index] and ob.solve(u, ob.zero).D[index] == 0
    r, _ = ob.system(u, phase.y, phase.p)
    assert r[index] > 0
    return dict(row=index, previous=float(old[index]), retained=float(phase.D[index]),
                dropped_obstacle=0., reaction=float(r[index]), **phase.rows)


def resolution():
    """Contract the u=0 equations with y. Evaluate SIPG independently of K."""
    exact = 2*sqrt(3)/pi
    for n in (128, 256, 512, 1024, 1536, 2048, 3072, 4096, 8192):
        ob = Obstacle(n)
        s = ob.mesh
        phase = ob.solve(0., ob.zero)
        full = phase.y[s.ids]
        profile = s.N@full
        left, middle, right = full.reshape(-1, 3).T
        a, b = 2*(middle-left)/s.dx, 2*(right-middle)/s.dx
        jump = right[:-1]-left[1:]
        energy = s.dx*np.sum(a*a+a*b+b*b)/3
        energy += np.sum(90*jump*jump/s.dx-jump*(b[:-1]+a[1:]))
        assembled = full@(s.stiffness@full)/(2*ell)
        integral = ob.dx_weights@profile
        direct = (3*(ob.dx_weights@profile**2)-energy)/integral
        difference = abs(phase.p-direct+(assembled-energy)/integral)
        assert difference < 2.e-12
        error = abs(profile-limit(s.x))
        edge = -s.nodes[np.flatnonzero(full.reshape(-1, 3).max(axis=1) > 0)[0]]
        yield dict(cells=n, edge=edge, max_y_error=float(max(error)),
                   location=s.x[np.argmax(error)], p_error=phase.p-exact,
                   direct_error=float(direct-exact), matrix_bias=float(assembled-energy),
                   unexplained=float(difference), free_scaled=phase.rows["free_scaled"],
                   min_bound_scaled=phase.rows["min_bound_scaled"])


if __name__ == "__main__":
    out = Path(sys.argv[1])
    save(out, "unsplit", list(unsplit()))
    save(out, "directions", list(derivatives()))
    save(out, "space", list(space()))
    save(out, "retained", [retained()])
    save(out, "resolution", list(resolution()))
