"""Discriminating fixed-parent tangent and cell-average projection checks."""
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np
from scipy.sparse.linalg import splu
from mechanics import Band, Square, k, c, fraction, gauss, orders, peak, table
from transient import D, Law, Operator, beta, integrate
from profiles import phase
from reduced import age


def tangent(band, state, a):
    law = Law(a)
    h = state.h
    T = state.age
    center = state.f
    y = h*state.v+c*center
    coordinate = np.arcsinh(state.v/law.scale)
    f, v, df, dv = law.midpoint(coordinate, T, h)
    assert peak(f-center) < 1.e-10
    slope = df/(h*dv+c*df)
    _, _, fixed_df, _ = law.midpoint(coordinate, age(v, T, h), 0.)
    frozen = fixed_df/(h*dv+c*fixed_df)
    direction = band.B.T@np.cos(band.s*37)
    direction /= peak(band.B@direction)
    base = band.K@direction
    exact = band.P@(slope*(band.B@direction))
    wrong = band.P@(frozen*(band.B@direction))
    parent = SimpleNamespace(theta=T, traction=np.zeros_like(f))

    def assembled(epsilon):
        trial = law.solve(parent, h, y+epsilon*(band.B@direction), f)[0]
        return band.K@(epsilon*direction)+band.P@trial

    norm = np.linalg.norm
    checks = []
    for eps in 10.**np.arange(-2., -7., -1):
        sample = (assembled(eps)-assembled(-eps))/(2*eps)
        checks.append(dict(profile=band.profile, epsilon=eps,
            full_relative=norm(sample-base-exact)/norm(base+exact),
            cut_relative=norm(sample-base-exact)/norm(exact),
            frozen_relative=norm(sample-base-wrong)/norm(exact)))
    assert min(r["full_relative"] for r in checks) < 1.e-8
    assert min(r["cut_relative"] for r in checks) < 1.e-8 < min(r["frozen_relative"] for r in checks)
    return checks


def project(mesh, band, fine, state):
    """Recover oriented stress from the intact cell mean and shear correction.

    Compare to direct averaging of local physical stresses at high radial
    order. Keep the same collocated s points for the nonpolynomial reaction.
    """
    n = mesh.n
    x = splu(band.K).solve(beta(8*D)*mesh.load[:, 0]-band.P@state.parent)

    def mean(rule, field):
        weighted = (rule.area*field).reshape(3*n//4, 4, n//8, rule.radial)
        return weighted.sum(axis=(1, 3))*n*n

    g = (band.grad@x).reshape(band.area.shape)
    delta = band.F*(g-k*state.parent[:, None])
    recovered = 95+mean(band, g)/k-mean(band, delta)/k
    refined = (fine.grad@x).reshape(fine.area.shape)
    physical = 95+(1-fine.F)*refined/k+fine.F*state.parent[:, None]
    stress = peak(recovered-mean(fine, physical))
    # Inverting the phase law is nonpolynomial, even for polynomial F.
    # Retain the raw mechanics-order error and check a separate projection.
    def cell_phase(order):
        x, weights = gauss(order)
        r = (np.arange(n//8)[:, None]+x)/n
        return phase(fraction(band.profile, 16*r-1))@weights

    phi = cell_phase(24)
    error = peak(phi-cell_phase(48))
    raw = peak(mean(band, phase(band.F))-phi)
    wrong = peak(phi-phase(mean(band, band.F)))
    assert stress < 1.e-9 and error < 1.e-6 and peak(phi-cell_phase(16)) < 1.e-6
    if band.profile != "flat":
        assert wrong > 1.e-4
    return dict(profile=band.profile, stress_MPa=stress, raw_phase=raw,
                phase16=peak(phi-cell_phase(16)), phase24=error, map_after_average=wrong)


def intact(mesh, band):
    # At F=0 the native shear is identically zero. Remove inactive rows.
    X = splu(mesh.A).solve(beta(8*D)*mesh.load[:, 0])
    gamma = (band.grad@X).reshape(band.area.shape)
    F = np.zeros_like(band.F)
    H = F/(1-F)
    initial = k*95*H
    increment = F*(k*95+initial+gamma)-initial
    shear = initial+increment
    cohesive = np.divide(shear**2, 2*k*H, out=np.zeros_like(shear), where=H>0)
    stress = 95+(gamma-increment)/k
    assert peak(cohesive) == peak(increment) == peak(stress-(95+gamma/k)) == 0.
    assert peak((gamma*F)@band.dr) == 0
    assert peak(mesh.A@X-beta(8*D)*mesh.load[:, 0]) < 1.e-8


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    mesh = Square(32)
    checks, projection = [], []
    for name, radial in orders.items():
        band = Band(mesh, name, radial, panel=4)
        count = len(band.s)
        state = SimpleNamespace()

        def capture(step, dt, parent, midpoint, endpoint, rate, theta):
            if step == 8*64+1:
                state.h = dt/2
                state.parent, state.f, state.v, state.age = [x[:count] for x in (parent, midpoint, rate, theta)]

        integrate(Operator(folder, 32, name, name, 4, "base", .08), .009, 64, capture)
        checks.extend(tangent(band, state, .009))
        projection.append(project(mesh, band, Band(mesh, name, 24, panel=4), state))
        print(projection[-1], flush=True)
    intact(mesh, band)
    table(folder/"tangent.csv", checks)
    table(folder/"projection.csv", projection)
