"""Event split and two-stage uniform-stress M. Scalar units are MPa, µm and s."""
from dataclasses import dataclass, replace
from math import asinh, exp, log, pi, sqrt

import numpy as np
from scipy.optimize import brentq

from obstacle import Phase, cohesion, G, m, unit
from continuous import ramp
from experiments import K, a, b, radiation
from midpoint import age_after


@dataclass(frozen=True)
class State:
    S: float = 70.
    time: float = 0.
    U: float = 0.
    travel: float = 0.
    age: float | None = None
    V: float = 0.
    f: float = 0.
    phase: Phase | None = None
    birth: float | None = None
    starts: int = 0
    updates: int = 0
    wall: float = 0.
    elastic: float = 0.
    slip_work: float = 0.
    friction: float = 0.
    damping: float = 0.
    defect: float = 0.
    local_travel: float = 0.

    @property
    def T(self):
        return self.S-K*self.U

    @property
    def surface(self):
        return self.phase.surface if self.phase else 0.

    @property
    def spring(self):
        return .5*(self.T-self.f)*self.U


def pre_event(ob, incoming, target, dwell=0.):
    """Accept only up to loss of intact admissibility on a linear segment."""
    assert incoming.age is None and incoming.phase is None and not incoming.U
    assert ob.intact(incoming.S) >= 0
    S = target
    if ob.intact(target) < 0:
        S = brentq(ob.intact, incoming.S, target, xtol=1.e-40)
        assert ob.intact(S) == 0.
    work = .5*(incoming.S+S)*(S-incoming.S)/K
    duration = abs(S-incoming.S)/ramp+dwell
    return replace(incoming, S=S, time=incoming.time+duration,
                   wall=incoming.wall+work, elastic=incoming.elastic+work)


def resistance(N, V, age):
    star = 2*exp(-.75/a)*age**(-b/a)
    return N*a*asinh(V/star)+radiation*V


def aged_slope(N, parent, h, V):
    """dR/dV on the forward branch, including trial age (Dc = 1 µm)."""
    age = age_after(parent, h, V, True)
    z = h*V
    if z < .001:
        derivative = -.5+z*(1/3+z*(-1/8+z/30))
    else:
        derivative = ((1+z)*exp(-z)-1)/z**2
    age_slope = -h*parent.age*exp(-z)+h*h*derivative
    star = 2*exp(-.75/a)*age**(-b/a)
    return N*(a+b*V*age_slope/age)/np.hypot(V, star)+radiation


def demand(S, U, p):
    return (S-cohesion)-K*U+cohesion*(U/unit)*p


def rate(N, parent, S, h, p):
    """Aged half-step root at fixed p. h=0 gives instantaneous endpoint speed."""
    def residual(log_rate):
        V = exp(log_rate)
        return resistance(N, V, age_after(parent, h, V, True))-demand(S, parent.U+h*V, p)

    # Bracket in log rate on the positive branch. Both bounds must be inactive.
    high = log(.25/h) if h else 30.
    assert residual(-130.) < 0 < residual(high)
    return exp(brentq(residual, -130., high, xtol=1.e-14))


def fields(ob, state):
    """Reconstruct the native recoverable shear from the physical endpoint."""
    s = ob.mesh
    if state.phase is None:
        H = np.zeros_like(s.weights)
    else:
        d = s.P@state.phase.D
        H = m*d*(1+d)/(1-d)**2
    return H, H*((state.T-state.f)*1.e6/G)


def inventory(ob, N, old, stage, increment):
    """Check each Stage 16 inventory against equilibrium, always relative to n."""
    s = ob.mesh
    H, A = fields(ob, stage)
    _, An = fields(ob, old)
    F = H/(1+H)
    Z = stage.T*1.e6/G+A
    C = s.weights@F/G
    I = s.weights@H
    g = s.weights@(F*Z-An)
    recovered = F*(Z-stage.f*1.e6/G)
    assert (recovered[H == 0] == 0).all() and (H == 0).any()
    assert 0 < C <= I/G*(1+1.e-14)
    weakening = N*b*1.e12*I/G
    assert weakening < 1.
    errors = [abs(g-C*stage.f*1.e6-increment*1.e-6),
              abs(s.weights@(recovered-An)-increment*1.e-6),
              abs(s.weights@A-stage.U*1.e-6)]
    assert max(errors) < 1.e-15 and max(errors)/(increment*1.e-6) < 2.e-10
    return dict(C_m_Pa=float(C), I_G_m_Pa=float(I/G), g_m=float(g),
                residual_m=float(max(errors)), relative=float(max(errors)/(increment*1.e-6)),
                wrong_C_m=float(abs(g-I/G*stage.f*1.e6-increment*1.e-6)),
                weakening=float(weakening), intact_points=int(np.count_nonzero(H == 0)))


def trial(ob, N, incoming, S):
    """Return a private candidate and the two unreplaced stage diagnostics."""
    first = incoming.age is None
    if first:
        assert ob.intact(incoming.S) == 0 and ob.intact(S) < 0
        parent = replace(incoming, age=1., starts=incoming.starts+1, birth=incoming.time)
        lower, p = ob.zero, 2*sqrt(3)/pi
    else:
        parent = incoming
        lower, p = parent.phase.D, parent.phase.p
    assert S > parent.S and not lower.flags.writeable
    h = .5*(S-parent.S)/ramp
    Sm = .5*(parent.S+S)

    # Alternate a scalar aged solve and the complete fixed-slip obstacle.
    # The stopping test uses the new loss, never its predictor.
    guess = parent.phase
    corrections = 0
    for iteration in range(8):
        V = rate(N, parent, Sm, h, p)
        increment = h*V
        Um = parent.U+increment
        age = age_after(parent, h, V, True)
        phase = ob.solve(Um/unit, lower, guess)
        corrections += phase.rows["iterations"]
        fm = demand(Sm, Um, phase.p)
        residual = abs(resistance(N, V, age)-fm)
        if residual <= 5.e-14*abs(fm):
            break
        guess, p = phase, phase.p
    else:
        raise ArithmeticError((N, parent.S, S, p, residual))

    mid = State(Sm, parent.time+h, Um, parent.travel+increment, age, V, fm, phase)
    U = parent.U+2*increment
    end_phase = ob.solve(U/unit, mid.phase.D, mid.phase)
    fe = demand(S, U, end_phase.p)
    end = replace(parent, S=S, time=parent.time+2*h, U=U, travel=parent.travel+2*h*abs(V),
                  age=age_after(parent, 2*h, V, True), phase=end_phase, f=fe,
                  updates=parent.updates+1)
    end = replace(end, V=rate(N, end, S, 0., end_phase.p))
    end_residual = abs(resistance(N, end.V, end.age)-fe)
    assert max(residual, end_residual) < 1.e-10 and end.age > 0
    assert end.travel == end.U and end.starts == 1
    diagnostics = []
    for name, state, slip, error, count, solves in (
            ("mid", mid, increment, residual, corrections, iteration+1),
            ("end", end, 2*increment, end_residual, end_phase.rows["iterations"], 1)):
        row = inventory(ob, N, parent, state, slip)
        diagnostics.append(dict(stage=name, S=state.S, time=state.time, U=state.U, V=state.V,
                                increment=slip, T=state.T, f=state.f, age=state.age,
                                p=state.phase.p, peak=float(state.phase.D[-1]), rate_error=error,
                                solves=solves, corrections=count, **row, **state.phase.rows))
    slope = aged_slope(N, parent, h, V)
    denominator = 1+diagnostics[0]["C_m_Pa"]*1.e12*slope/h
    assert denominator > 0
    end, identity, device = work(ob, N, parent, mid, end, 2*increment)
    for row in diagnostics:
        row.update(denominator=denominator, identity=identity, device=device)
    return end, diagnostics


def work(ob, N, parent, mid, end, slip):
    s = ob.mesh
    Hn, An = fields(ob, parent)
    _, Am = fields(ob, mid)
    He, Ae = fields(ob, end)
    distance = float(s.weights@(abs(Am-An)+abs(Ae-Am)))*1.e6
    assert distance >= slip*(1-2.e-10)
    mean = .5*(parent.T+end.T)
    wall = mean*(end.S-parent.S)/K
    reduced = mean*slip
    device = mean*(end.T-parent.T)/K
    device_error = abs(wall-device-reduced)
    assert device_error < 3.e-12
    damping = radiation*mid.V*slip
    friction = (resistance(N, mid.V, mid.age)-radiation*mid.V)*slip
    assert damping >= 0 and friction >= 0
    surface = end.surface-parent.surface
    defect = reduced-(end.spring-parent.spring)-surface-friction-damping
    change = float(s.weights@(He-Hn))
    expected = (.5*(parent.f+end.f)-mid.f)*slip + (
        (parent.T-parent.f)*(end.T-end.f)*1.e12*change/(2*G)-surface)
    error = abs(defect-expected)
    assert error < 1.e-9 and error < 2.e-10*reduced
    updated = replace(end, wall=parent.wall+wall, slip_work=parent.slip_work+reduced,
                      friction=parent.friction+friction, damping=parent.damping+damping,
                      defect=parent.defect+defect, local_travel=parent.local_travel+distance)
    return updated, error, device_error
