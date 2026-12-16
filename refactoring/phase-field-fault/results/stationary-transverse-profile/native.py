"""Independent checks of the original mixed, native and condensed equations.

Reconstruct every N=32 weakening step at D/64. MPFR avoids losing a
tiny signed normal integral in the cancellation of finite local slips.
The velocity supplied by the reduced trajectory is only the initial guess.
"""
from pathlib import Path
import sys
import time
import gmpy2 as mp
import numpy as np
from scipy.sparse import bmat, eye
from scipy.sparse.linalg import splu
from mechanics import Square, Band, beta4, c, k, fitted, peak, orders, table, memory, F0
from transient import Operator, integrate, beta

mp.get_context().precision = 128
real = mp.mpfr
Ginv = real(k)
prestress = real(95)
eta = real("4.2031734e-6")
b = real(".010")


def aging(v, theta, h):
    x = abs(v)*h
    return theta*mp.exp(-x)+h*(-mp.expm1(-x)/x if x else 1)


def return_rate(v, target, compliance, theta, a, h):
    """Independent signed velocity Newton, one complete cut at fixed parent."""
    for _ in range(12):
        T = aging(v, theta, h)
        coefficient = mp.exp((real(".75")+b*mp.log(T))/a)/2
        force = 70*a*mp.asinh(v*coefficient)+eta*v
        error = h*v+compliance*force-target
        if abs(error) < real("1e-32"):
            return v, force
        x = h*abs(v)
        change = ((theta*(1-x)+h)*mp.exp(-x)-T)/T
        slope = eta+70*(a+b*change)*coefficient/mp.sqrt(1+(v*coefficient)**2)
        assert h+compliance*slope > 0
        v -= error/(h+compliance*slope)
    raise ArithmeticError("MPFR scalar balance")


def wide(array):
    return np.array([real(x) for x in array.ravel()], dtype=object).reshape(array.shape)


def compare_operators(mesh, band, op):
    # Original mixed elastic equations with a reaction unknown on every Q4 cut.
    m = len(band.s)
    rhs = beta4*mesh.load[:, 0]
    block = bmat([[band.K, band.P], [-band.B, band.c*eye(m)]], format="csc")
    physical = np.r_[rhs, np.zeros(m)]
    answer = splu(block).solve(physical)
    mixed = peak(block@answer-physical)
    drive = peak(answer[-m:]-beta4*op.J[:m])
    factor = splu(band.K)
    S = band.c*np.eye(m)+band.B@factor.solve(band.P.toarray())
    elastic = peak(S@op.J[:m]-band.B@factor.solve(mesh.load[:, 0]))
    inverse = (np.eye(m)-op.Q[:m])/c
    feedback = peak(S@inverse-np.eye(m))
    scaled = np.sqrt(band.ds)
    spectrum = np.linalg.eigvalsh(scaled[:, None]*S/scaled)
    assert spectrum[0] >= c-1.e-12 and spectrum[-1] <= band.bound
    assert mixed < 1.e-8 and drive < 1.e-7 and max(elastic, feedback) < 1.e-11
    # A uniform sharp subtraction with a variable projection is incompatible.
    wrong = (band.grad.T@((band.area*(band.F-F0)).ravel()*(band.grad@answer[:-m])))
    wrong_initial = band.F*(k*95/(1-F0))-F0*k*95/(1-F0)
    if band.profile != "flat":
        assert peak(wrong) > 1.e-3 and peak(wrong_initial) > 1
    return dict(profile=band.profile, mixed_um=mixed, locked_MPa=drive, drive=elastic,
                inverse=feedback, eigen_min=spectrum[0], eigen_max=spectrum[-1], bound=band.bound,
                wrong_weight_um=peak(wrong), wrong_local_microstrain=peak(wrong_initial),
                wrong_integral_um=abs(wrong_initial@band.dr)), factor


class Ledger:
    def __init__(self, mesh, band, factor, a):
        self.mesh, self.band, self.factor = mesh, band, factor
        self.a = real(str(a))
        self.x = np.zeros(mesh.rows)
        self.F = wide(band.F)
        self.H = self.F/(1-self.F)
        self.dr = wide(band.dr)
        self.ds = wide(band.ds)
        self.area = self.ds[:, None]*self.dr
        self.c = Ginv*(self.F@self.dr)
        self.tau = np.full(band.area.shape, prestress, dtype=object)
        self.initial = self.H*prestress*Ginv
        self.shear = np.tile(self.initial, (len(self.ds), 1))
        self.strain = self.tau*0
        self.absolute = self.tau*0
        self.initial_error = peak(self.F*(Ginv*self.tau+self.shear)-self.shear)
        assert self.initial_error < 1.e-30
        self.theta = wide(1+.4*np.sin(10*np.pi*(band.s+.375)/.75))
        self.slip = self.theta*0
        self.energy = 0.
        self.worst = {}

    def record(self, **values):
        for key, value in values.items():
            self.worst[key] = max(self.worst.get(key, 0.), abs(float(value)))

    def step(self, step, dt, parent, midpoint, endpoint, rate, theta):
        m, band = self.mesh, self.band
        count = len(band.s)
        end = step*dt
        h = real(dt/2)
        rhs = beta(end)*m.load[:, 0]
        load = beta(end-dt/2)*m.load[:, 0]
        x = self.factor.solve(rhs-band.P@endpoint[:count])
        z = .5*(x-self.x)
        mid = .5*(x+self.x)
        strain = wide((band.grad@x).reshape(band.area.shape))
        increment = (strain-self.strain)/2
        free = self.F*(Ginv*self.tau+self.shear+increment)-self.shear
        target = free@self.dr
        v, f = np.array([return_rate(real(guess), value, self.c, old, self.a, h)
                         for guess, value, old in zip(rate[:count], target, self.theta)], dtype=object).T
        next_age = np.array([aging(speed, old, 2*h) for speed, old in zip(v, self.theta)], dtype=object)
        hq = free-Ginv*f[:, None]*self.F
        tau = self.tau+2*(increment-hq)/Ginv
        shear = self.shear+2*hq
        self.slip += 2*h*v
        self.absolute += 2*abs(hq)
        inventory = (self.F*(Ginv*tau+shear)-shear)@self.dr
        # Momentum uses absolute midpoint, continuity uses the displacement increment.
        rows = m.A@mid-load-band.grad.T@(band.area*(self.shear-self.initial+hq).astype(float)).ravel()
        rows[m.nv:] = (m.A@z)[m.nv:]
        end_rows = m.A@x-rhs-band.grad.T@(band.area*(shear-self.initial).astype(float)).ravel()
        local = self.H*Ginv*((tau+self.tau)/2-f[:, None])-self.shear-hq
        line = 2*h*(self.ds@(v*f))
        area = 2*np.sum(self.area*hq*f[:, None])
        gate = 1.e-11*max(1.e-12, abs(float(line)))
        # Native bulk shear replaces the intact shear component. Include
        # the full change of cohesive energy from this profile's own parent.
        intact = prestress+strain/Ginv
        bulk = Ginv*(tau-intact)*(tau+intact)/2
        storage = (shear-self.initial)*(shear+self.initial)/(2*Ginv*self.H)
        disp = x.copy()
        disp[m.nv:] = 0.
        energy = .5*(disp@(m.A@disp))/k+float(np.sum(self.area*(bulk+storage)))
        condensed = .5*((disp@(band.K@disp))/k+band.c*(band.ds@endpoint[:count]**2))
        external = 2*(z@load)/k
        self.record(mid_m=1.e-6*np.linalg.norm(rows), end_m=1.e-6*np.linalg.norm(end_rows),
                    age_s=peak(self.theta.astype(float)-theta[:count]),
                    rate_um_s=peak(v.astype(float)-rate[:count]),
                    resistance_MPa=peak(f.astype(float)-midpoint[:count]),
                    normal_m_s=1.e-6*peak(hq@self.dr/h-v),
                    local_per_s=1.e-6*peak(local)/h, inventory_um=peak(inventory/self.c-endpoint[:count])*self.c,
                    slip_um=peak((shear-self.initial)@self.dr-self.slip),
                    line_area=area-line, gate_fraction=abs(area-line)/gate,
                    storage=energy-condensed, energy=external-(energy-self.energy)-float(line))
        self.strain, self.shear, self.tau = strain, shear, tau
        self.theta, self.x, self.energy = next_age, x, energy

    def finish(self):
        result = dict(profile=self.band.profile, initial_microstrain=float(self.initial_error), **self.worst)
        print(result, flush=True)
        limits = dict(mid_m=1.e-13, end_m=2.e-12, local_per_s=1.e-14, normal_m_s=1.e-14,
                      inventory_um=1.e-6, slip_um=1.e-6, gate_fraction=1., storage=1.e-6,
                      energy=1.e-5, resistance_MPa=1.e-6, rate_um_s=1., age_s=1.e-7)
        for key, limit in limits.items():
            assert result[key] < limit, (key, result[key], limit)
        return result


def verify(folder):
    mesh = Square(32)
    old, load4, ids, free, _ = fitted.bulk(32, 8)
    assert np.array_equal(free, mesh.free)
    delta = peak((mesh.A-old).data)
    load_error = peak(mesh.load[:, 0]-load4/beta4)
    assert delta < 1.e-11 and load_error < 1.e-15
    checks, native = [], []
    for name, radial in orders.items():
        start = time.monotonic()
        band = Band(mesh, name, radial, panel=4)
        if name == "flat":
            previous, _ = fitted.sections(32, ids, free, band.s, 1)
            diff = band.grad-previous
            assert diff.nnz == 0 or peak(diff.data) < 1.e-11
        op = Operator(folder, 32, name, name, 4, "base", .08)
        result, factor = compare_operators(mesh, band, op)
        print(result, flush=True)
        checks.append(dict(**result, intact=delta, load=load_error))
        table(folder/"original.csv", checks)
        ledger = Ledger(mesh, band, factor, .009)
        run, _, _, _ = integrate(op, .009, 64, ledger.step)
        native.append(dict(**ledger.finish(), work=run["work"], seconds=time.monotonic()-start, MiB=memory()))
        table(folder/"native.csv", native)


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
