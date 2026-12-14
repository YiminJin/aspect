"""Separate the signed rigid test from the accepted nonlinear solution."""
from pathlib import Path
import sys

import numpy as np
from numpy.polynomial.legendre import leggauss

from check import write
from check_finite_slip import frame, rigid_trial
from finite_slip import CENTERS, SPACING, BREAKS, bubble, fields, spline
from mobile import advect
from records import Pilot, check, compliance, exact, peak
from run import B, G, H, KNOT, M, START, T
from signed_reference import integrate
from transport import verify_leg


def knot_terms(x, y, area, rate, parent, h, center):
    # Unit Q2 x-velocity bubble, zero trace. Horizontal stress is -parent.
    x0, y0 = np.floor((START+.2*T+[.03, 0])/h)*h
    u, v = (x-x0)/h, (y-y0)/h
    inside = (u > 0) & (u < 1) & (v > 0) & (v < 1)
    gradient = 16*(1-2*u[inside])*v[inside]*(1-v[inside])/h
    slip = G*B*H*((area[inside]*gradient) @ rate[inside])
    maxwell = -B*((area[inside]*gradient) @ parent[inside])
    return dict(slip=slip, maxwell=maxwell, net=slip+maxwell,
                slip_error=slip-center, maxwell_error=maxwell+center)


def split_cell(h, order):
    """Cut the Cartesian cell at the translated spline pieces and each oblique Q1 knot."""
    origin = np.floor((START+.2*T+[.03, 0])/h)*h
    diagonal = sum(START)+.03+np.sqrt(2)*KNOT
    gx, gw = leggauss(order)

    def cuts(axis, extra):
        lo = origin[axis]
        knots = (CENTERS[:, axis, None]+(.03 if axis == 0 else 0.)+SPACING[axis]*BREAKS).ravel()
        return sorted({lo, lo+h, *[x for x in [*knots, *extra] if lo < x < lo+h]})

    xs = cuts(0, [d-y for d in diagonal for y in cuts(1, [])])
    points = []
    for l, r in zip(xs, xs[1:]):
        for x, wx in zip(l+.5*(r-l)*(1+gx), .5*(r-l)*gw):
            ys = cuts(1, diagonal-x)
            for b, t in zip(ys, ys[1:]):
                for y, wy in zip(b+.5*(t-b)*(1+gx), .5*(t-b)*gw):
                    points.append([x, y, wx*wy])
    return np.array(points).T


def split_force(h, order, rows=None):
    x, y, area = split_cell(h, order)
    check(area.sum(), h*h)
    # Only the positive lobe touches this cell. Check the test gradient
    # independently by parts, differentiating the prescribed spline.
    rate = fields(x-.03, y)[1]
    r, s = (np.array([x-.03, y])-CENTERS[0][:, None])/SPACING[:, None]
    slope = np.where(abs(r) <= .5, -8*r/3, -4/3*np.sign(r)*np.maximum(0., 1.5-abs(r)))
    dq = 4*slope*spline(s)/SPACING[0]
    u, v = x/h % 1, y/h % 1
    face_free = -16*G*B*H*(area @ (u*(1-u)*v*(1-v)*dq))
    parent = 2500/B+G*H*rate
    result = knot_terms(x, y, area, rate, parent, h, face_free)
    check(result["slip"], face_free)
    check(result["maxwell"], -face_free)
    check(face_free, bubble(.03, (h, h)))
    if rows is not None:
        rows.append(dict(case="split", order=order, reference=face_free,
                         **{k: result[k] for k in ("slip", "maxwell", "net")}))
    return face_free


def replay(p, out):
    x, y, w = p.x, p.y, p.area
    _, _, N = frame(x, y, .03)
    phi, q, tau, a = exact(x, y, .03)
    d, t, old = (p.trial[k] for k in ("phi", "parent_tau", "parent_a"))
    measured = p.trial["rate"]
    rigid_speed = np.linalg.solve(M, N.T @ (w*measured))
    frozen = N @ integrate(rigid_speed, 8, 4)[0]
    reference = split_force(1/32, 6)
    check(split_force(1/32, 10), reference)
    errors, histories = [], []
    first, worst = 36*472+5, 36*496
    active = phi > 0
    for mask in range(8):
        phase = phi if mask & 1 else d
        parent = tau if mask & 2 else t
        strain = a if mask & 4 else old
        histories.append(("".join(k for i, k in enumerate("PTA") if (1 << i) & mask) or "observed",
                          phase, parent, strain))
    _, r = verify_leg(p, 1)
    C = compliance(phi)
    F = C/(1+C)
    Z = r["projected"]+r["change"]+r["donor"]
    exact_Z = np.divide(a, F, where=active, out=np.zeros_like(a))
    # A compatible phase substitution must also remultiply mobile strain.
    histories.extend([("before_shear_limit", d, t, r["raw"]),
                      ("remultiply_exact_F", phi, t, F*Z),
                      ("exact_Z_known_support", d, t, compliance(d)/(1+compliance(d))*exact_Z)])
    for name, phase, parent, strain in histories:
        c = compliance(phase)
        fixed_rate = (c*(parent-frozen/B)/G-strain)/(H*(1+c))
        solved_rate = rigid_trial(phase, parent, strain, w, N, True)
        for policy, rate in (("fixed_traction", fixed_rate), ("same_law", solved_rate)):
            if name == "observed":
                check(rate, measured)
            error = B*(parent-G*H*rate)-2500
            i = abs(error).argmax()
            force = knot_terms(x, y, w, rate, parent, 1/32, reference)
            errors.append(dict(exact=name, policy=policy, maximum=peak(error), cell=i//36, q=i%36,
                               support_rms=np.sqrt(np.average(error[active]**2, weights=w[active])),
                               at_first=error[first], at_worst=error[worst],
                               loaded_intact=np.sum((phase == 0) & (abs(strain) > 1.e-12)), **force))
            if name == "PTA" and policy == "same_law":
                assert peak(error) < .03
    write(out/"parents.csv", errors)
    # Direct native quadrature with exact continuum q bypasses the line
    # solve, isolating its quadrature error from the gradient trace error.
    direct = knot_terms(x, y, w, q, tau, 1/32, reference)
    force_rows = []
    for order in (4, 6, 10):
        split_force(1/32, order, force_rows)
    force_rows.append(dict(case="native_exact_rate", order=6, reference=reference,
                           **{k: direct[k] for k in ("slip", "maxwell", "net")}))
    for row in errors:
        if row["policy"] == "same_law" and row["exact"] in ("observed", "PTA"):
            force_rows.append(dict(case=row["exact"], order=6, reference=reference,
                                   **{k: row[k] for k in ("slip", "maxwell", "net")}))
    write(out/"forces.csv", force_rows)
    initial, _, initial_t, initial_a = exact(x, y, 0.)
    check(initial, p.start["phi"])
    check(initial_t, p.start["tauyy"])
    check(initial_a, p.start["Ayy"]-p.start["Axx"])
    unbounded = p.flat(advect(p.grid(initial), .96, 10, 0.))
    # A single physical transverse cut through the leading edge of the
    # lobe. Include both offending points and the first mobile limiter peak.
    cut = (np.abs(y-y[worst]) < 1.e-12) & (x > .79) & (x < .94)
    selected = np.unique(np.r_[np.flatnonzero(cut), first, abs(r["correction"]).argmax()])
    write(out/"cut.csv", [dict(cell=i//36, q=i%36, x=x[i], y=y[i], exact=phi[i],
                               unbounded=unbounded[i], bounded=d[i], actual_tau=t[i], exact_tau=tau[i],
                               actual_a=old[i], exact_a=a[i], Z=Z[i], exact_Z=exact_Z[i],
                               correction=r["correction"][i], rigid=B*(t[i]-G*H*measured[i])-2500)
                          for i in selected[np.argsort(x[selected])]])
    rows = []
    for clock, actual, expected in [
        ("phase0", p.start["phi"], initial), ("tau0", p.start["tauyy"], initial_t),
        ("a0", p.start["Ayy"]-p.start["Axx"], initial_a), ("phase_free", unbounded, phi),
        ("phase_bounded", d, phi), ("tau_in", t, tau), ("a_prelimit", r["raw"], a),
        ("a_in", old, a), ("q_rigid", measured, q), ("q_solved", p.raw["signed_shear"]/(2*H), q),
        ("tau_recovered", p.raw["returned_tau"], 5000-tau),
        ("tau_dg", .5*(p.second["dgyy"]-p.second["dgxx"]), 5000-tau),
        ("a_recovered", p.raw["returned_a"], (2*B-1)*a+2*B*H*q)]:
        rows.append(dict(field=clock, peak=peak(actual-expected), first=actual[first]-expected[first],
                         worst=actual[worst]-expected[worst], minimum=actual.min()))
    end, rate, stress, strain = exact(x, y, .06, True)
    for key, target in (("phi", end), ("signed_shear", 2*H*rate), ("absolute_shear", 2*H*abs(rate)),
                        ("tauyy", stress), ("Ayy", .5*strain)):
        actual = p.end[key]
        delta = actual-target
        rows.append(dict(field="published_"+key, peak=peak(delta), first=delta[first],
                         worst=delta[worst], minimum=actual.min()))
    for key, actual, expected in (("published_shear", .5*(p.end["tauyy"]-p.end["tauxx"]), stress),
                                  ("published_a", p.end["Ayy"]-p.end["Axx"], strain)):
        delta = actual-expected
        rows.append(dict(field=key, peak=peak(delta), first=delta[first],
                         worst=delta[worst], minimum=actual.min()))
    write(out/"errors.csv", rows)


if __name__ == "__main__":
    replay(Pilot(Path(sys.argv[1]), 1), Path(sys.argv[2]))
