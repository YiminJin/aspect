"""Passive charts, rigid carriage, and the rate right at zero tilt."""
import numpy as np

from characteristics import Layer, Reference, age0, amplitude, k, length, modulus, period, width


def carriage(passive):
    """Physical station IDs and parcel IDs persist through chart reordering."""
    elapsed = 0. if passive else .4
    displacement = 0. if passive else .173*length
    layer = Layer("flat", 16)

    def chart(x):
        return x+.27*np.sin(k*x)/k+.23*length if passive else x

    def metric(x):
        return 1+.27*np.cos(k*x) if passive else np.ones_like(x)

    def invert(u):
        s = u.copy()
        for _ in range(6):
            s -= (chart(s)-u)/metric(s)
        return s

    def inventory(S):
        return np.array([age0(S), 1.e-6*(.3+.2*np.sin(k*S)), 1.e-6*(3+.2*np.cos(k*S))])

    # Reorder the station table in the reporting chart, then compare by ID.
    stations = (np.arange(31)+.37)*length/31
    reported = chart(stations+displacement) % length
    ids = np.argsort(reported)
    recovered = invert(reported[ids])-displacement
    station_values = inventory(stations)
    station_values[0] += elapsed
    expected = inventory(recovered)
    expected[0] += elapsed
    difference = station_values[:, ids]-expected

    # Current mechanical sample IDs belong to a separate fixed grid.
    grid = length*np.arange(64)/64
    particles = grid+displacement
    locations = invert(chart(particles) % length)
    parcel_z = layer.z
    origin = .37*width if passive else 0.
    z = (parcel_z-origin)+origin

    def shear(S, z):
        return amplitude*(1+.4*np.sin(k*S[:, None]))*(1-(z/width)**2)**2*(1+.3*z/width)

    old = shear(grid, parcel_z)
    new = shear(locations-displacement, z)
    at_fixed_id = shear(grid-displacement, z)
    # d(chart)/dS multiplies the reference rule. ds/d(chart) undoes it.
    ds = length/len(grid)
    line = ds*metric(particles)/metric(locations)
    area = line[:, None]*layer.area
    assert abs(line.sum()-length) < 1.e-15 and abs(area.sum()-2*width*length) < 1.e-16
    assert np.max(abs(new-old)) < 1.e-16 and np.max(abs(difference)) < 1.e-13
    total_error = abs(np.sum(area*new)-ds*np.sum(old*layer.area))
    energy_error = abs(np.sum((area*new**2-ds*layer.area*old**2)*modulus/(2*layer.H)))
    mismatch = np.max(abs(at_fixed_id-old))
    assert total_error < 1.e-18 and energy_error < 1.e-11
    if not passive:
        assert mismatch > 1.e-4
    return dict(case="passive" if passive else "carriage", elapsed_s=elapsed, shift_m=displacement,
                changed_ids=np.sum(ids != np.arange(len(ids))), age_s=np.max(abs(difference[0])),
                slip_m=np.max(abs(difference[1])), travel_m=np.max(abs(difference[2])),
                parcel=np.max(abs(new-old)), fixed_sample=mismatch, integral_m2=total_error,
                energy_J_m=energy_error)


def zero_tilt(shape):
    """Centered derivatives from both independent parcel distributions."""
    plus, minus = [Reference(shape, sign, 0.) for sign in (1, -1)]
    s = length*np.arange(64)/64
    start = plus.cut(s, 0.)
    opposite = minus.cut(s, 0.)
    assert np.max(abs(start[0])) < 1.e-19 and np.array_equal(start[1], opposite[1])
    assert np.max(abs(plus.shear(s, 0.)-minus.shear(s, 0.))) > .0005
    rows = []
    for ref in (plus, minus):
        for t in (0., period/2):
            predicted = -ref.sign*16/105*amplitude*k*width**2*np.cos(4*t)*np.cos(k*s)
            for n in (16, 32, 64, 128, 256, 512):
                dt = period/n
                rate = (ref.cut(s, t+dt)[0]-ref.cut(s, t-dt)[0])/(2*dt)
                # Flux sampled at neighbouring spatial points at this same time.
                ds = length/n
                divergence = (ref.cut(s+ds, t)[2]-ref.cut(s-ds, t)[2])/(2*ds)
                rows.append(dict(shape=shape, sign=ref.sign, t_s=t, n=n, predicted_m_s=predicted[0],
                                 direct_m_s=rate[0], flux_m_s=-divergence[0],
                                 time_error_m_s=np.max(abs(rate-predicted)),
                                 space_error_m_s=np.max(abs(divergence+predicted))))
            assert max(rows[-1]["time_error_m_s"], rows[-1]["space_error_m_s"]) < 5.e-11
    return rows
