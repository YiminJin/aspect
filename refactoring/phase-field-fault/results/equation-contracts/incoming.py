"""One incoming leg on the Stage 3 crop. No coupled velocity update."""
from pathlib import Path
import sys

import numpy as np

from check import write
from check_finite_slip import frame, rigid_trial
from finite_slip import BREAKS, CENTERS, SPACING, spline
from mobile import advect, depart, nodes, project, weights
from overlap import check_bounds, errors, fit, modal, timed, translate
from records import Pilot, check, compliance, exact, peak
from run import B, G, H
from sharp import knot_terms, split_force


def best_phase(edges, shift):
    """The two disjoint lobes are products. Orthogonal projection factorizes."""
    best, loss = 0., 0.
    for center in CENTERS:
        axes = []
        for grid, c, width in zip(edges, center+[shift, 0.], SPACING):
            axes.append(fit(grid, lambda x: spline((x-c)/width), c+width*BREAKS))
        (x, ex, xx), (y, ey, yy) = axes
        best += .04*x[:, :, None, None]*y[None, None, :, :]
        loss += .04**2*(ex*yy+(xx-ex)*ey)
    return best, loss


def mobile(phi, a):
    c = compliance(phi)
    check(a[c == 0], 0.)
    return np.divide(a, c/(1+c), out=np.zeros_like(a), where=c > 0)


def reconstruct(phase, z, source_phase, source_a):
    """Apply only the existing bound on a/H, after remultiplication by F."""
    supported = source_phase > 0.
    ratio = source_a[supported]/compliance(source_phase[supported])
    c = compliance(phase)
    raw = c/(1+c)*z
    result = np.minimum(c*ratio.max(), np.maximum(c*ratio.min(), raw))
    check(result[phase == 0.], 0.)
    return raw, result


def transport(phi, stress, a, motion, steps, method):
    """Same native departure interpolation for the unresolved mobile part."""
    def move(field, inlet=0., limit=False):
        if method == "DG":
            return advect(field, motion, steps, inlet, limit)
        return translate(field, motion, inlet, limit)

    z = mobile(phi, a)
    resolved = project(z)
    phase = move(phi, limit=True)
    tau = move(stress, 2500.125)
    arrived = move(resolved)+depart(z-resolved, motion)
    _, strain = reconstruct(phase, arrived, phi, a)
    return phase, tau, arrived, strain


def replay(pilot, n, steps, phase_errors, trials, receivers, section):
    h = 2/n
    motion = .03/h
    edges = [.5+np.arange(n//2+1)*h, .25+np.arange(n//4+1)*h]
    gx, gy = [e[:-1, None]+h*(1+nodes)/2 for e in edges]
    x, y = np.broadcast_arrays(gx[:, :, None, None], gy[None, None])
    area = np.broadcast_to(.25*h*h*weights[:, None, None]*weights, x.shape)
    phi, _, tau, a = (v.reshape(x.shape) for v in exact(x.ravel(), y.ravel(), 0.))
    target, q, stress, strain = (v.reshape(x.shape) for v in exact(x.ravel(), y.ravel(), .03))
    best, loss = best_phase(edges, .03)
    N = frame(x.ravel(), y.ravel(), .03)[2]
    center = split_force(h, 6)
    check(split_force(h, 10), center)
    base = n == 64 and steps == 10
    if base:
        crop = (slice(16, 48), slice(None), slice(8, 24), slice(None))
        index = {label: np.unravel_index(np.argmin((x-pilot.x[i])**2+(y-pilot.y[i])**2), x.shape)
                 for label, i in (("472_0:5", 36*472+5), ("496_0:0", 36*496))}
        check(x, pilot.grid(pilot.x)[crop])
        check(y, pilot.grid(pilot.y)[crop])
    parents = {}
    for name in ("DG", "overlap"):
        result, ms = timed(lambda: transport(phi, tau, a, motion, steps, name))
        phase, parent, z, limited = result
        parents[name] = (phase, parent, z)
        free = advect(phi, motion, steps, 0.) if name == "DG" else translate(phi, motion)
        if name == "overlap":
            check(free, best, 1.e-13)
            check(modal(free)[:, 0, :, 0], modal(phase)[:, 0, :, 0], 1.e-13)
        if base and name == "DG":
            for k, v in zip(("phi", "parent_tau", "parent_a"), (phase, parent, limited)):
                check(v, pilot.grid(pilot.trial[k])[crop])
        for bounded, field in enumerate((free, phase)):
            row = errors(field, best, target, area, loss, phi, 0.)
            assert abs(row["mass"]) < 1.e-12
            if bounded:
                check_bounds(row)
            phase_errors.append(dict(nx=n, dg_steps=steps, method=name,
                                     bounded=bounded, leg_ms=ms if bounded else "", **row))

    d, t, z = parents["DG"]
    o, s, u = parents["overlap"]
    exact_z = mobile(target, strain)
    # Alternate only a named operand. Every case reconstructs strain at
    # its own receiving phase, including when the phase is analytical.
    cases = [("DG", d, t, z), ("overlap", o, s, u),
             ("bounded_projection", o, stress, exact_z),
             ("exact_parents", target, stress, exact_z)]
    if base:
        cases.extend([("overlap_phase", o, t, z), ("overlap_stress", d, s, z),
                      ("overlap_mobile", d, t, u), ("exact_phase", target, t, z),
                      ("exact_stress", d, stress, z), ("exact_mobile", d, t, exact_z),
                      ("exact_phase_stress", target, stress, z), ("exact_phase_mobile", target, t, exact_z),
                      ("exact_phase_before_limit", target, t, z)])
    for name, phase, parent, history in cases:
        raw, arriving = reconstruct(phase, history, phi, a)
        # The analytic benchmark knows the incoming native strain exactly.
        # It is an independent reference, including where sampled source
        # extrema differ slightly from continuum extrema.
        if name == "exact_parents":
            check(raw, strain)
            arriving = strain
        if name == "exact_phase_before_limit":
            arriving = raw
        rate = rigid_trial(phase.ravel(), parent.ravel(), arriving.ravel(), area.ravel(), N, True).reshape(x.shape)
        error = B*(parent-G*H*rate)-2500
        active = target > 0
        rms = np.sqrt(np.average(error[active]**2, weights=area[active]))
        terms = knot_terms(x, y, area, rate, parent, h, center)
        if base:
            for label, i in index.items():
                receivers.append(dict(case=name, point=label, phi=phase[i], phi_exact=target[i],
                                      F=compliance(phase[i])/(1+compliance(phase[i])), Z=history[i],
                                      a=arriving[i], a_exact=strain[i], parent_Pa=parent[i],
                                      q=rate[i], error_Pa=error[i]))
            if name in ("DG", "overlap"):
                cut = (y == y[index["496_0:0"]]) & (x >= .6875) & (x <= .96875)
                section.extend(dict(case=name, x_m=xi, y_m=yi, error_Pa=ei)
                               for xi, yi, ei in zip(x[cut], y[cut], error[cut]))
            if name == "DG":
                check([peak(error), rms, terms["slip"], terms["maxwell"]],
                      [680.8312682072128, 63.392430511715105, -17.653732820494138, 17.664851765708757])
                check(rate, pilot.grid(pilot.trial["rate"])[crop])
            if name == "exact_parents":
                assert peak(error) < .03
            if name == "exact_phase_before_limit":
                assert 140 < peak(error) < 145
        trials.append(dict(nx=n, dg_steps=steps, case=name, phase=peak(phase-target),
                           parent_Pa=peak(parent-stress), a=peak(arriving-strain), bound=peak(arriving-raw),
                           q=peak(rate-q), maximum_Pa=peak(error), rms_Pa=rms, reference_Pa_m=center,
                           budget_Pa_m=.02*abs(center), **terms,
                           stress_pass=int(peak(error) <= 600.), rms_pass=int(rms <= 200.),
                           slip_pass=int(abs(terms["slip_error"]) <= .02*abs(center)),
                           maxwell_pass=int(abs(terms["maxwell_error"]) <= .02*abs(center))))
    print(n, steps, "maximum Pa", *(f"{r['case']} {r['maximum_Pa']:.6g}" for r in trials[-len(cases):]))


if __name__ == "__main__":
    root, out = map(Path, sys.argv[1:])
    pilot = Pilot(root, 1)
    phase, trials, receivers, section = [], [], [], []
    for n, steps in [(64, 10), (64, 40), (128, 40), (256, 40)]:
        replay(pilot, n, steps, phase, trials, receivers, section)
    write(out/"phase.csv", phase)
    write(out/"trials.csv", trials)
    write(out/"points.csv", receivers)
    write(out/"section.csv", section)
