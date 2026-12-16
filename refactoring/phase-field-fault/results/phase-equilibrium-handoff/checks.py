"""Analytic controls, unloaded obstacle and fixed-slip tangent tests."""
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from phase import (C, G, Gc, Kf, Profile, basis, ell, energy, frozen, higher, initial,
                   maximum, measures, precision, save, solve, target, traces)


def reference(U, order):
    """Invert the active first integral for peak phase. Never used in continuation."""
    nodes, weights = np.polynomial.legendre.leggauss(order)
    angle = (nodes+1)*np.pi/4

    def properties(d):
        p = d*np.cos(angle)**2
        dr = ell*weights*np.pi/2*(1-p)/np.sqrt((3-d)/(1+d)-p)
        H = (2*G*Kf/C**2)*p*(1+p)/(1-p)**2
        T = C*(1-d)/np.sqrt(1+d)
        upper = 2*dr@H/G
        surface = 2*Kf*dr@(2*p-H*T**2/(2*G*Kf))
        return dict(peak=d, T_MPa=T/1.e6, U_um=T*upper*1.e6, support_mm=1000*dr.sum(),
                    c_um_MPa=2.e12*dr@(H/(1+H))/G, upper_um_MPa=1.e12*upper,
                    demand=7.e11*upper, surface=surface, spring=T**2*upper/2)

    d = brentq(lambda peak: properties(peak)["U_um"]-U*1.e6, 0., .6, xtol=1.e-15)
    return properties(d)


def obstacle_value(x):
    return .25*np.maximum(0, 1-x*x)**2


def relaxed(x):
    x = abs(x)
    return np.where(x<=.5, obstacle_value(x), .25*np.maximum(0, 1.25-x)**2)


def bound(s):
    # Convert the midpoint value to a Bernstein coefficient, keeping both end traces.
    d = obstacle_value(s.control_x.astype(precision))
    d[1::3] = 2*d[1::3]-.5*(d[0::3]+d[2::3])
    assert d.min() == 0.
    return frozen(d)


def warm_start(s, U, radius=1.4):
    """Interpolate only the first numerical iterate from an independently solved mesh."""
    from measure import phase
    coarse = Profile(16, s.strain.space, s.order, int(round(s.length/(2*ell))))
    if U:
        lower = frozen(np.zeros(coarse.count, precision))
        guess = initial(coarse, U, radius)
    else:
        lower = guess = bound(coarse)
    state, _ = coarse.advance(lower, U, guess)
    return phase(coarse, state["D"], s.control_x)


def face_readings(s, state):
    """Two traces at each selected face. Include the worst jump and last nonzero cell."""
    left, _, right = traces(s, state["D"]).T
    cut = np.flatnonzero(traces(s, state["D"]).max(axis=1)>0)[-1]+1
    jump = int(np.argmax(abs(right[:-1]-left[1:]))+1)
    for name, i in (("center", s.cells//2), ("contact", np.argmin(abs(s.nodes-.5))),
                    ("largest", jump), ("edge", cut)):
        yield dict(face=name, x=s.nodes[i], minus=right[i-1], plus=left[i],
                   left_row=state["R"][3*i-1], right_row=state["R"][3*i])


def unloaded(folder):
    rows, faces = [], []
    for n, walls in [(8,4), (16,4), (32,4), (64,4), (128,4), (256,4), (64,3), (64,6)]:
        s = Profile(n, walls=walls)
        lower = bound(s)
        first = s.evaluate(lower, 0.)
        j = int(np.argmin(first["R"]))
        assert first["R"][j] < 0 and abs(s.control_x[s.ids[j]]) > .7
        state, test = s.advance(lower, 0., lower if n<=64 else warm_start(s, 0.))
        D = state["D"]
        y = np.linspace(0., 1., 33)
        x = s.nodes[:-1, None]+y*s.dx
        result = traces(s, D)@basis(y).T
        assert np.min(result-traces(s, lower)@basis(y).T) >= -1.e-18
        faces.extend(dict(n=n, walls=walls, **r) for r in face_readings(s, state))
        before = energy(s, lower)[0]
        summary = measures(s, state)
        assert summary["surface"] < before
        rows.append(dict(n=n, walls=walls, initial_row=j, initial_R=first["R"][j],
                         initial_energy=before, release=before-summary["surface"],
                         min_exact_gap=np.min(result-obstacle_value(x)), error=maximum(result-relaxed(x)),
                         **summary, **test))
    save(folder, "unloaded", rows)
    save(folder, "unloaded_faces", faces)
    assert rows[5]["error"] < 1.e-7
    assert abs(rows[5]["release"]-43*Gc/17920) < 1.e-5
    for other in rows[-2:]:
        assert abs(other["surface"]-rows[3]["surface"]) < 1.e-9


def actions(s, D, U, label):
    """Differentiate unreplaced rows. Stabilize the linear part for the smallest steps."""
    state = s.evaluate(D, U, True)
    for mode in ("smooth", "jumps", "intact"):
        direction = D*(1-D)*(1+.25*np.cos(2*s.control_x))
        if mode == "jumps":
            direction[2::3] *= .4
        if mode == "intact":
            direction[:] = 0.
            direction[np.flatnonzero(D>0)[0]-1] = .03
        local = state["fixed"]@direction
        b = state["coupling"]
        exact = local+b*(b@direction)
        scale = maximum(exact)
        rows = []
        for eps in (1.e-3, 1.e-4, 1.e-5, 1.e-6):
            def differences(step):
                test = s.evaluate(D+step*direction, U)
                delta = test["drive"]-state["drive"]
                original = test["R"]-state["R"]
                stable = s.surface_rows(step*direction)-Kf*s.mass-s.N.T@(s.weights*delta)
                return np.array([s.fold.T@original, s.fold.T@stable])
            if mode == "intact":
                fd = (4*differences(eps)-differences(2*eps))/(2*eps)
            else:
                fd = (differences(eps)-differences(-eps))/(2*eps)
            rows.append(dict(label=label, space=s.strain.space, mode=mode, eps=eps, scale=scale,
                             raw=maximum(fd[0]-exact), stable=maximum(fd[1]-exact),
                             fixed_T=maximum(fd[1]-local)))
        limit = 1.e-10+1.e-9*scale
        assert min(r["stable"] for r in rows) < limit, rows
        if mode == "smooth":
            assert min(r["fixed_T"] for r in rows)>limit
        yield from rows


def attempts(folder):
    failures, tests = [], []
    for space in ("uniform", "Q2"):
        s = Profile(32, space)
        tests.extend(actions(s, initial(s, target, 1.9), target, "initial"))
        s = Profile(128, space)
        for U in ([0., target/16] if space=="uniform" else [target/16]):
            lower = frozen(np.zeros(s.count, precision)) if U else bound(s)
            guess = initial(s, U, 1.4) if U else lower
            result, trace = solve(s, U, lower, guess)
            for step in (trace[0], trace[-1]):
                failures.append(dict(space=space, accepted=int(result is not None), **step))
    save(folder, "starts", failures)
    save(folder, "initial_actions", tests)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(exist_ok=True)
    refs = [dict(order=q, **reference(U, q)) for U in (target, higher) for q in (48, 96)]
    for x, y in zip(refs[::2], refs[1::2]):
        assert max(abs(x[k]-y[k]) for k in x if k!="order") < 1.e-9
    save(out, "continuum", refs)
    attempts(out)
    unloaded(out)
