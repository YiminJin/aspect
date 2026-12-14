"""Compare the two recorded legs separately against continuous rigid motion."""
from pathlib import Path
import sys

import numpy as np
from numpy.polynomial.legendre import leggauss

from check import write
from finite_slip import BREAKS, CENTERS, SPACING, spline
from check_finite_slip import frame, rigid_trial
from incoming import mobile, reconstruct, transport
from inventory import bulk, cohesive, fracture, stress, stress_flux
from mobile import advect, depart, nodes, project, weights
from overlap import check_bounds, range_check, translate
from records import Pilot, check, exact, peak
from run import B, G, H, KNOT, START


def rigid_integrals(order):
    """Split each compact lobe at spline breaks and Q1 foot transitions."""
    z, w = leggauss(order)
    lines = sum(START)+np.sqrt(2)*KNOT
    chunks = []
    for center in CENTERS:
        xs, ys = center[:, None]+SPACING[:, None]*BREAKS
        cuts = sorted({*xs, *(d-y for d in lines for y in ys if xs[0] < d-y < xs[-1])})
        for l, r in zip(cuts, cuts[1:]):
            for x, wx in zip((l+r+(r-l)*z)/2, (r-l)*w/2):
                cuts_y = sorted({*ys, *(d-x for d in lines if ys[0] < d-x < ys[-1])})
                for b, t in zip(cuts_y, cuts_y[1:]):
                    y = (b+t+(t-b)*z)/2
                    u, v = (np.array([y*0+x, y])-center[:, None])/SPACING[:, None]
                    def slope(s):
                        return np.where(abs(s) <= .5, -8*s/3, -4*np.sign(s)*(1.5-abs(s))/3)
                    grad = (.04*slope(u)*spline(v)/SPACING[0])**2+(.04*spline(u)*slope(v)/SPACING[1])**2
                    chunks.append([y*0+x, y, wx*w*(t-b)/2, grad])
    x, y, area, grad = np.concatenate(chunks, axis=1)
    phi, q, tau, a = exact(x, y, 0.)
    gamma = 26.6666666667*3/8*(area @ (phi/.25+.25*grad))
    def energies(t, background, strain):
        eb = ((area @ (t*t))+(2-area.sum())*background**2)/(2*G)
        return [gamma, eb, area @ cohesive(strain, phi)]
    return np.array([energies(tau, 2500/B, a),
                     energies(5000-tau, 5000-2500/B, (2*B-1)*a+2*B*H*q)])


def overlap_flux(p, components):
    # Last .96 of the last cell. Gauss integrates the squared upstream
    # quadratics exactly. The only incoming stress is the known background.
    from numpy.polynomial.legendre import legvander
    from mobile import moments
    outflow = legvander(.04+.96*nodes, 2) @ moments
    outlet = np.array([outflow @ p.grid(c)[-1].reshape(6, -1) for c in components])
    outgoing = .03/32/4*np.sum(bulk(outlet).reshape(6, 32, 6)*weights[:, None, None]*weights)
    return .03*2500.125**2/(2*G), outgoing


def compare(p):
    reference = rigid_integrals(20)
    delta = peak(reference-rigid_integrals(12))
    print("rigid J/m, 12 vs 20", delta, reference)
    assert delta < 1.e-10
    records = []
    for leg, data in enumerate((p.first, p.second), 1):
        start = data["phi0"]
        a = data["Ayy"]-data["Axx"]
        projected = stress(data, "dg")
        z = mobile(p.grid(start), p.grid(a))
        resolved = project(z)
        local = depart(z-resolved, .96)
        target, q, expected, strain = exact(p.x, p.y, .03*leg, leg == 2)

        def record(method, phase, tensor, arrived, incoming=0., outgoing=0., limiter=0.):
            t = .5*(tensor[1]-tensor[0])
            energy = np.array([fracture(p, phase), p.area @ bulk(tensor), p.area @ cohesive(arrived, phase)])
            region = target > 0.
            err = abs(t-expected)
            if method == "projected":
                source[:] = energy
            records.append(dict(leg=leg, method=method, surface=energy[0], bulk=energy[1], cohesive=energy[2],
                                surface_error=energy[0]-reference[leg-1, 0], bulk_error=energy[1]-reference[leg-1, 1],
                                cohesive_error=energy[2]-reference[leg-1, 2], incoming=incoming, outgoing=outgoing, limiter=limiter,
                                net=energy.sum()-source.sum()-incoming+outgoing if method in ("DG", "overlap") else "",
                                maximum_Pa=peak(err) if incoming else "",
                                rms_Pa=np.sqrt(np.average(err[region]**2, weights=p.area[region])) if incoming else "",
                                a_error=peak(arrived-strain) if incoming else "",
                                phi_error=peak(phase-target) if incoming else ""))

        source = np.empty(3)
        record("native", start, stress(data, "stress"), a)
        record("projected", start, projected, a)
        for method in ("DG", "overlap"):
            def move(u, inlet=0., limit=False):
                if method == "DG":
                    return advect(u, .96, 10, inlet, limit)
                return translate(u, .96, inlet, limit)
            phase = p.flat(move(p.grid(start), limit=True))
            bounds = range_check(p.grid(phase))
            check_bounds(bounds)
            check(p.area @ (phase-start), 0.)
            tensor = np.array([p.flat(move(p.grid(c), val))
                               for c, val in zip(projected, (-2500.125, 2500.125, 0., 0.))])
            raw, arriving = reconstruct(phase, p.flat(move(resolved)+local), start, a)
            if method == "DG":
                check(phase, data["phi1"])
                check(arriving, data["arrivedyy"]-data["arrivedxx"])
                check(tensor, stress(data, "transport"))
                flux = stress_flux(p, data)
            else:
                flux = overlap_flux(p, projected)
            limiter = p.area @ (cohesive(arriving, phase)-cohesive(raw, phase))
            record(method, phase, tensor, arriving, *flux, limiter)
        if leg == 2:
            print("signed, absolute errors", peak(data["signed1"]-2*H*q), peak(data["absolute1"]-2*H*abs(q)))
    return records


def prescribed_motion(p):
    """Two successive legs with zero imposed velocity gradient throughout.
    This tests rigid kinematics only. The correction is never solved here.
    """
    N = frame(p.x, p.y, .03)[2]
    reference = rigid_integrals(20)[1]
    rows = []
    for method in ("DG", "overlap"):
        def leg(phi, t, a):
            values = transport(p.grid(phi), p.grid(t), p.grid(a), .96, 10, method)
            return [p.flat(values[i]) for i in (0, 1, 3)]
        d = p.first
        phi, t, a = leg(d["phi0"], .5*(d["stressyy"]-d["stressxx"]), d["Ayy"]-d["Axx"])
        rate = rigid_trial(phi, t, a, p.area, N, True)
        if method == "DG":
            check(rate, p.trial["rate"])
        end = (2*B-1)*t-2*G*B*H*rate
        strain = (2*B-1)*a+2*B*H*rate
        for location, fields in (("reflected", (phi, end, strain)), ("translated", leg(phi, end, strain))):
            phase, tau, arrived = fields
            check_bounds(range_check(p.grid(phase)))
            target, _, expected, _ = exact(p.x, p.y, .03 if location == "reflected" else .06, True)
            region = target > 0.
            err = tau-expected
            energy = np.array([fracture(p, phase), (p.area @ (tau*tau))/(2*G), p.area @ cohesive(arrived, phase)])
            rows.append(dict(method=method, location=location, maximum_Pa=peak(err),
                             rms_Pa=np.sqrt(np.average(err[region]**2, weights=p.area[region])),
                             surface=energy[0], bulk=energy[1], cohesive=energy[2],
                             surface_error=energy[0]-reference[0], bulk_error=energy[1]-reference[1],
                             cohesive_error=energy[2]-reference[2]))
    return rows


if __name__ == "__main__":
    root, out = map(Path, sys.argv[1:])
    p = Pilot(root, 1)
    write(out/"energy.csv", compare(p))
    write(out/"prescribed.csv", prescribed_motion(p))
