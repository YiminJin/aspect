"""B2. Normal speed across prescribed compliance. SI, no applied slip."""
from pathlib import Path
import sys

import numpy as np

from balance import density, surface
from checks import close, maximum, save
from mechanics import G, eta, gauss
from mobile import nodes, weights, reconstruct

speed, duration = .4, .5
decay = G/eta


def profile(z, compact):
    if compact:
        b = np.maximum(0., 1-z*z)
        return 3.75*b*b, -15*z*b
    return 2+np.cos(np.pi*z), -np.pi*np.sin(np.pi*z)


def state(z, time, case, compact):
    source, _ = profile(z-speed*time, compact)
    H, gradient = profile(z, compact)
    if case == "carried":
        H, gradient = source, 0.*source
    amplitude = .005*np.exp(-decay*time)
    if case in ("a", "carried"):
        a = amplitude*source
        source_rate = 0.*source
    elif case == "Z":
        a = amplitude*(1+source)*H/(1+H)
        source_rate = speed*gradient*amplitude*(1+source)/(1+H)**2
    else:
        a = amplitude*H
        source_rate = speed*gradient*amplitude
    # An initially intact parcel has zero supplied mobile content. The
    # traction continuation is only defined for a supported donor.
    a = np.where(source > 0, a, 0.)
    source_rate = np.where(source > 0, source_rate, 0.)
    e = density(a, H)
    ratio = np.divide(a, H, where=H > 0, out=np.zeros_like(H))
    return dict(storage=e, relaxation=2*decay*e, XH=.5*G*ratio**2*speed*gradient,
                exchange=-G*ratio*source_rate, slip=a)


def ledger(compact, case, left, right, order):
    # Integrate spatial powers on the portion with a loaded donor. The
    # independent boundary quadrature samples fixed faces along time.
    def section(t):
        low = max(left, -1+speed*t) if compact else left
        z, w = gauss(np.linspace(low, right, 5), order)
        return {k: w @ v for k, v in state(z, t, case, compact).items()}

    times, dt = gauss(np.linspace(0., duration, 3), order)
    start, end = section(0.), section(duration)
    samples = [section(t) for t in times]
    work = {k: dt @ np.array([s[k] for s in samples]) for k in ("relaxation", "XH", "exchange")}

    def flux(z):
        return speed*dt @ state(np.full_like(times, z), times, case, compact)["storage"]

    incoming, outgoing = flux(left), flux(right)
    defect = incoming-outgoing+start["storage"]-end["storage"]-sum(work.values())
    close("open section", defect, 0.)
    z, w = gauss(np.linspace(left, right, 9), 24)
    H, derivative = profile(z, compact)
    surface0 = w @ surface(H, derivative)
    shift = speed*duration if case == "carried" else 0.
    surface1 = w @ surface(*profile(z-shift, compact))
    return dict(compact=int(compact), case=case, left=left, right=right, order=order,
                I=w @ H, start=start["storage"], end=end["storage"], U=end["slip"],
                incoming=incoming, outgoing=outgoing, **work, defect=defect,
                omitted_flux=defect-incoming+outgoing, surface0=surface0, surface1=surface1)


def boundary():
    # Follow the parcel initially at z=.8 m. The edge itself is intact.
    rows = []
    for case in ("a", "Z", "traction"):
        for z in (.8, .98, .998, .9998, 1., 1.002):
            t = (z-.8)/speed
            H, _ = profile(z, True)
            old, _ = profile(.8, True)
            incoming = .005*old*np.exp(-decay*t)
            raw = dict(a=incoming, Z=incoming*(1+old)/old*H/(1+H),
                       traction=incoming*H/old)[case]
            ok = H > 0 or raw == 0.
            try:
                energy = float(density(raw, H))
                assert ok
            except ValueError:
                assert not ok
                energy = "inadmissible"
            rows.append(dict(case=case, time=t, z=z, H=H, a=raw, energy=energy,
                             spring=G*raw/H if H > 0 else "undefined",
                             flux=speed*energy if ok else "inadmissible"))
    return rows


def discrete(cells, compact):
    # Compact support has a specified zero exterior on [-2,2]. The
    # empty buffer exceeds the shift, so periodic wrap carries no load.
    length = 4 if compact else 2
    width = length/cells
    z = (np.arange(cells)[:, None]+(1+nodes)/2)*width-length/2
    H, _ = profile(z, compact)
    a = .005*H
    motion = speed*duration/width
    result = reconstruct(a, H, H, motion, int(np.ceil(10*motion)), periodic=True)
    expected = state(z, duration, "Z", compact)["slip"]
    entrant = (z < -1+speed*duration) & (H > 0) if compact else np.zeros_like(H, bool)
    integral = lambda x: np.sum(width*weights*x/2)
    exact_energy = integral(density(expected, H))
    # Charge the actual endpoint correction separately at frozen H.
    unbounded = result["raw"]*np.exp(-decay*duration)
    before_limit = density(unbounded, H)
    rows = []
    for key in ("raw", "final"):
        arrived = result[key]*np.exp(-decay*duration)
        energy = integral(density(arrived, H))
        correction = arrived-unbounded
        midpoint = .5*(arrived+unbounded)
        impulse = -G*np.divide(correction*midpoint, H, where=H > 0, out=np.zeros_like(a))
        close("limiter impulse", before_limit-density(arrived, H), impulse)
        if key == "final":
            close("collapsed conjugate bounds", arrived, a*np.exp(-decay*duration))
        rows.append(dict(compact=int(compact), cells=cells, width=width, measure=key,
                         peak=maximum(arrived-expected), L1=integral(abs(arrived-expected)),
                         U=integral(arrived), energy=energy, exact_energy=exact_energy,
                         excess=energy-G*integral(arrived)**2/8,
                         entrant=integral(arrived*entrant), impulse=integral(impulse),
                         gross=integral(abs(impulse)), limiter=maximum(result["correction"])))
    return rows


def run(out):
    rows = []
    for compact in (False, True):
        cases = ("Z", "traction") if compact else ("carried", "a", "Z", "traction")
        for case in cases:
            for order in (8, 12, 20):
                full, *pieces = [ledger(compact, case, l, r, order) for l, r in
                                 [(-1, 1), (-1, -.5), (-.5, .5), (.5, 1)]]
                close("full normalization", full["I"], 4.)
                for k in ("I", "start", "end", "U", "relaxation", "XH", "exchange"):
                    close("known continuation", sum(p[k] for p in pieces), full[k])
                rows.extend([full, *pieces])
    assert maximum([row["omitted_flux"] for row in rows]) > 1.e-5
    save(out/"crossing.csv", rows)
    save(out/"edge.csv", boundary())
    save(out/"mobile.csv", [row for compact in (False, True) for cells in (16, 32, 64)
                           for row in discrete(cells, compact)])


if __name__ == "__main__":
    run(Path(sys.argv[1]))
