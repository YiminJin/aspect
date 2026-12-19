"""Frozen-input scalar diagnostics, independent of either coupled step driver."""
from pathlib import Path
import sys

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq

from integrate import configuration, full_plane, prior, recover
from chart import a, b, eta, Dc, G

pressure = 6.e6


def friction(v, theta):
    return pressure*a*np.arcsinh(v/2.e-6*np.exp((.75+b*np.log(theta))/a))+eta*v


def advance_clock(initial, v, dt):
    q = abs(v)/Dc
    return initial*np.exp(-dt*q)+(-np.expm1(-dt*q)/q if q else dt)


def inverse(f, theta):
    vmax = abs(f)/eta
    return brentq(lambda v: friction(v, theta)-f, -vmax, vmax, xtol=1.e-22)


def midpoint(U, theta, B, C, h):
    def residual(v):
        return h*v+C*friction(v, advance_clock(theta, v, h))-(B-U)

    vmax = abs(B-U)/(h+C*eta)
    v = brentq(residual, -vmax, vmax, xtol=1.e-22)
    return U+2*h*v, advance_clock(theta, v, 2*h), v


def tangent(v, theta, h):
    """Integrate the derivative of the full aging solution at a fixed rate."""
    q = abs(v)/Dc
    current = advance_clock(theta, v, h)
    moment = h*theta*np.exp(-h*q)+h*h*quad(lambda x: x*np.exp(-q*h*x), 0, 1)[0]
    star = 2.e-6*np.exp(-(.75+b*np.log(current))/a)
    return eta+pressure*(a-b*q*moment/current)/np.hypot(star, v)


def prescribed(solver, path, grant, station):
    prior_step, step = [prior.read(path/f"step{j:04d}.bin", solver.o) for j in (grant, grant+1)]
    samples = prior_step.end, step.mid, step.end
    dt = float(step.end.state.time-prior_step.end.state.time)
    B, C = [], []
    for stage in samples:
        s = stage.state
        fields = recover(solver, s)
        c = stage.C[stage.labels == station].item()
        drive = solver.o.integral(fields["F"]*fields["Z"])[station]
        assert abs(c-solver.o.integral(fields["F"])[station]/G) < 1.e-11*c
        assert abs((drive-s.slip[station])/c-s.f[station]) < 1.e-4
        B.append(float(drive))
        C.append(float(c))
    U = float(prior_step.end.state.slip[station])
    theta = float(prior_step.end.state.theta[station])
    _, _, v = midpoint(U, theta, B[1], C[1], dt/2)
    assert abs(v-step.mid.state.V[station]) < 1.e-10
    response = C[1]*tangent(v, theta, dt/2)
    factor = (response-dt/2)/(response+dt/2)
    derivatives = []
    for delta in (1.e-12, 1.e-13, 1.e-14, 1.e-15):
        plus, minus = [midpoint(U+d, theta, B[1], C[1], dt/2)[0] for d in (delta, -delta)]
        fd = (plus-minus)/(2*delta)
        derivatives.append(dict(grant=grant, station=station, h=dt/2, compliance=C[1],
                                rate=v, response=response, gain=factor, perturbation=delta,
                                central=fd, error=abs(fd-factor)))
    assert min(r["error"] for r in derivatives) < 1.e-8

    def inputs(t):
        return tuple(np.interp(t, [0., .5, 1.], y) for y in (B, C))

    results = []

    def record(n, value, age, tolerance=0.):
        end_f = (B[2]-value)/C[2]
        results.append(dict(grant=grant, station=station, pieces=n, tolerance=tolerance,
                            f=end_f, rate=inverse(end_f, age), slip=value, age=age))

    for n in (1, 2, 4, 8, 16, 32, 64):
        inventory, age = U, theta
        for k in range(n):
            inventory, age, _ = midpoint(inventory, age, *inputs((k+.5)/n), dt/(2*n))
        record(n, inventory, age)
    assert abs(results[0]["f"]-step.end.state.f[station]) < 1.e-4

    # Use dimensionless time and inventory increments in nm. End each
    # collocation solve exactly at a knot of the prescribed input.
    def equation(t, state):
        drive, c = inputs(t)
        v = inverse((drive-U-state[0]*1.e-9)/c, state[1])
        return [dt*1.e9*v, dt*(1-abs(v)*state[1]/Dc)]

    for tolerance in (1.e-8, 1.e-10):
        state = [0., theta]
        for span in ((0., .5), (.5, 1.)):
            solution = solve_ivp(equation, span, state, method="Radau",
                                 rtol=tolerance, atol=tolerance*1.e-3)
            assert solution.success
            state = solution.y[:, -1]
        record("Radau", U+state[0]*1.e-9, state[1], tolerance)
    return derivatives, results


if __name__ == "__main__":
    history, out = map(Path, sys.argv[1:])
    solver = full_plane(configuration("A"))
    slopes, reduced = [], []
    for j, station in ((351, 231), (399, 64)):
        rows, states = prescribed(solver, history/"A", j, station)
        slopes.extend(rows)
        reduced.extend(states)
        print(j, rows[-1], [r["f"] for r in states])
    prior.save(out/"inventory.csv", slopes)
    prior.save(out/"prescribed.csv", reduced)
