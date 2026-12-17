"""Periodic conservative transport on fixed normal cuts, independent of characteristics."""
from dataclasses import dataclass

import numpy as np

from characteristics import (Layer, age0, amplitude, clocks, distance, k, length, modulus,
                             period, source_rate, tilt)


def difference(right):
    return right-np.roll(right, 1, axis=0)


def face(y, u, dt_dx):
    """Lax–Wendroff face value for the actual shift of this layer."""
    courant = u*dt_dx
    right = np.roll(y, -1, axis=0)
    return .5*((1+courant)*y+(1-courant)*right)


def discrepancy(a, energy, u, dt_dx, H):
    """Independently predict the advected energy minus storage from shear."""
    nu = u*dt_dx
    left, center, right = .5*nu*(nu+1), 1-nu**2, .5*nu*(nu-1)

    def stencil(field):
        return left*np.roll(field, 1, axis=0)+center*field+right*np.roll(field, -1, axis=0)

    factor = modulus/(2*H)
    return stencil(energy-factor*a*a)+factor*(stencil(a*a)-stencil(a)**2)


def inject(a, energy, half_increment, H):
    work = (modulus/H)*(a+.5*half_increment)*half_increment
    return a+half_increment, energy+work, work


@dataclass
class Station:
    slip: np.ndarray
    travel: np.ndarray
    age: np.ndarray

    def advance(self, increment, dt):
        exposure = abs(increment)/distance
        mean = np.divide(-np.expm1(-exposure), exposure, out=np.ones_like(exposure), where=exposure != 0.)
        self.age = self.age*np.exp(-exposure)+dt*mean
        self.slip += increment
        self.travel += abs(increment)
        assert np.min(self.age) > 0


def solve(reference, shape, cells, steps, order=12):
    """Keep separate a, conservative energy, and actual and diagnostic clocks."""
    assert steps % clocks == 0
    d = Layer(shape, order)
    ds = length/cells
    dt = period/steps
    s = np.arange(cells)*ds
    initial = reference.sign*amplitude*d.J*d.xi*d.h*np.sin(k*s[:, None])
    a = initial.copy()
    energy = modulus*a*a/(2*d.H)
    station = Station(np.zeros(cells), np.zeros(cells), age0(s))
    diagnostic = Station(np.zeros(cells), np.zeros(cells), age0(s))
    source_work = 0.
    measurements = []
    maximum = {}
    minimum_energy = np.min(energy)
    first_negative = None

    def bound(key, values):
        maximum[key] = max(maximum.get(key, 0.), np.max(abs(values)))

    def sample(t):
        M, E, _, _ = reference.cut(s, t)
        signed, physical, total_energy, work = reference.totals(t)
        stored = modulus*a*a/(2*d.H)
        slip, travel, age = reference.station(t, s)
        bound("shear", a-reference.shear(s, t, d))
        bound("M_m", a @ d.line-M)
        bound("E_J_m2", energy @ d.area-E)
        bound("stored_J_m2", stored @ d.area-E)
        bound("signed_m2", d.span*np.mean(a @ d.line)-signed)
        bound("physical_m2", d.span*np.mean(a @ d.area)-physical)
        bound("total_J_m", d.span*np.mean(energy @ d.area)-total_energy)
        bound("work_J_m", source_work-work)
        bound("slip_m", station.slip-slip)
        bound("travel_m", station.travel-travel)
        bound("age_s", station.age-age)
        measurements.append(dict(t_s=t, tilt=tilt(t), M_m=M[0], numerical_M_m=a[0] @ d.line,
                                 E_J_m2=E[0], numerical_E_J_m2=energy[0] @ d.area,
                                 V_m_s=reference.K*source_rate(t, reference.strength),
                                 slip_m=slip, travel_m=travel, age_s=age[0],
                                 numerical_slip_m=station.slip[0], numerical_travel_m=station.travel[0],
                                 numerical_age_s=station.age[0], wrong_travel_m=diagnostic.travel[0],
                                 wrong_age_s=diagnostic.age[0], signed_m2=d.span*np.mean(a @ d.line),
                                 physical_m2=d.span*np.mean(a @ d.area), exact_total_J_m=total_energy,
                                 transported_J_m=d.span*np.mean(energy @ d.area),
                                 stored_J_m=d.span*np.mean(stored @ d.area),
                                 work_J_m=source_work, exact_work_J_m=work))

    sample(0.)
    initial_energy = measurements[0]["transported_J_m"]
    for i in range(steps):
        t, end = i*dt, (i+1)*dt
        mid = .5*(t+end)
        u = (tilt(end)-tilt(t))/dt*d.z
        bound("courant", u*dt/ds)
        assert maximum["courant"] < 1.
        old_M, old_E = a @ d.line, energy @ d.area
        old_stored = (modulus*a*a/(2*d.H)) @ d.area
        half = .5*dt*source_rate(mid, reference.strength)*d.h
        a, energy, first = inject(a, energy, half, d.H)
        predicted_gap = discrepancy(a, energy, u, dt/ds, d.H)
        face_shear = face(a, u, dt/ds)
        flux = u*face_shear
        energy_flux = u*face(energy, u, dt/ds)
        stored_flux = (u*modulus*face_shear**2/(2*d.H)) @ d.area
        a -= dt/ds*difference(flux)
        energy -= dt/ds*difference(energy_flux)
        a, energy, second = inject(a, energy, half, d.H)
        minimum_energy = min(minimum_energy, np.min(energy))
        recovered = modulus*a*a/(2*d.H)
        bound("gap_residual_J_m3", energy-recovered-predicted_gap)
        if minimum_energy < 0 and first_negative is None:
            j, l = np.unravel_index(energy.argmin(), energy.shape)
            exact = reference.shear(s[j], end, d)[l]
            first_negative = dict(t_s=end, section=j, z_m=d.z[l], shear=a[j, l],
                                  transported_J_m3=energy[j, l], recovered_J_m3=recovered[j, l],
                                  exact_J_m3=modulus*exact**2/(2*d.H[l]), gap_J_m3=predicted_gap[j, l])
        FM = flux @ d.line
        FE = energy_flux @ d.area
        work = (first+second) @ d.area
        source_work += d.span*np.mean(work)
        stored = recovered @ d.area

        # Count the local material change after accounting for both cut faces.
        apparent = a @ d.line-old_M
        increment = apparent+dt/ds*difference(FM)
        station.advance(increment, dt)
        diagnostic.advance(apparent, dt)
        bound("V_m_s", increment/dt-reference.K*source_rate(mid, reference.strength))
        bound("M_balance_m", increment-2*(half @ d.line))
        bound("E_balance_J_m2", energy @ d.area-old_E+dt/ds*difference(FE)-work)
        bound("stored_balance_W_m2", (stored-old_stored-work)/dt+difference(stored_flux)/ds)
        bound("global_balance_J_m", d.span*np.mean(energy @ d.area)-initial_energy-source_work)
        bound("storage_balance_J_m", d.span*np.mean(stored)-initial_energy-source_work)
        # Compare against the physical flux at the face, without differencing M or E.
        _, _, exact_FM, exact_FE = reference.cut(s+.5*ds, mid)
        bound("flux_m2_s", FM-exact_FM)
        bound("energy_flux_W_m", FE-exact_FE)
        bound("stored_flux_W_m", stored_flux-exact_FE)
        if (i+1) % (steps//clocks) == 0:
            sample(end)

    maximum.update(return_shear=np.max(abs(a-initial)), min_energy_J_m3=minimum_energy,
                   final_storage_J_m=d.span*np.mean(stored)-initial_energy, final_work_J_m=source_work,
                   final_slip_m=np.max(abs(station.slip)), final_travel_m=station.travel[0],
                   final_age_s=station.age[0], wrong_travel_m=diagnostic.travel[0],
                   wrong_age_s=diagnostic.age[0])
    return maximum, measurements, first_negative
