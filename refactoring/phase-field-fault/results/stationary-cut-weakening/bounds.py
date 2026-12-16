"""Independent controls for the stationary admissibility and return checks."""
from pathlib import Path
import sys

import mpmath as mp
import numpy as np
from history import Law, b, compression
from space import Square, c, F, ref, peak


def scalar(a, age, displacement):
    """SI. Bisection in speed, differentiated separately with mpmath."""
    a, age, d = map(mp.mpf, (a, age, displacement))
    h = mp.mpf(".0005")
    pressure = mp.mpf(70000000)
    dc = mp.mpf("1e-6")
    compliance = mp.mpf("1e-12")

    def theta(v):
        x = h*abs(v)/dc
        return age*mp.exp(-x)+h*(-mp.expm1(-x)/x if x else 1)

    def resistance(v):
        arg = v/(2*dc)*mp.exp((mp.mpf(".75")+mp.mpf(".010")*mp.log(theta(v)))/a)
        return pressure*a*mp.asinh(arg)+mp.mpf("4203173.4")*v

    lo, hi = mp.mpf(0), abs(d)/h
    for _ in range(470):
        mid = (lo+hi)/2
        if h*mid+compliance*resistance(mid) < abs(d):
            lo = mid
        else:
            hi = mid
    v = mp.sign(d)*(lo+hi)/2
    rho = mp.diff(resistance, v)
    assert h+compliance*rho > 0 and rho >= -h*pressure*mp.mpf(".01")/dc
    assert abs(h*v+compliance*resistance(v)-d) <= mp.mpf("1e-60")*abs(d)
    return dict(a=float(a), age_s=float(age), displacement_m=float(d), rate_m_s=float(v),
                force_Pa=float(resistance(v)), mid_s=float(theta(v)), tangent_Pa_m=float(rho/(h+compliance*rho)),
                travel_fraction=float(2*h*abs(v)/dc))


def bounds(out):
    assert c*compression*b < 1-F
    records = []
    for n in (16, 32):
        m = Square(n, 8)
        root = np.sqrt(m.ds)
        scaled = root[:, None]*m.S/root
        assert peak(scaled-scaled.T) < 1.e-12
        eigen = np.linalg.eigvalsh(scaled)
        assert eigen.min() >= c-1.e-12 and eigen.max() < c/(1-F)
        # Check exact integration of the shear quadratic on the actual grid
        # against the intact strain energy and higher-order embedded quadrature.
        rays = ref.Band(n, 30)
        s, ds = ref.panels(ref.events(rays), 10)
        ray, cell, xy, dr = ref.normal(rays, s, 6)
        x = np.zeros(len(m.free))
        x[m.free] = np.random.default_rng(475).normal(size=m.free.sum())
        x[2*len(ref.nodes(rays)):] = 0
        u = x[m.free]
        energy = u@(m.K0@u)
        shear = u@(m.shear@u)/F
        higher = (dr*ds[ray])@np.sum(ref.gamma(rays, cell, xy)*x[m.ids[cell]], axis=1)**2
        assert 0 < shear < energy and abs(shear-higher) < 1.e-12*shear
        records.append(dict(n=n, F=F, compliance=c, demand=c*compression*b, limit=1-F,
                            minimum=eigen.min(), maximum=eigen.max(), bound=c/(1-F),
                            shear_fraction=shear/energy, relative=abs(shear-higher)/shear))
    ref.table(out/"bounds.csv", records)


def controls(out):
    mp.mp.dps = 100
    rows = []
    for a in (".0137", ".010", ".009"):
        for age, d in [("1", "0"), ("1", "1e-30"), ("1", "5e-5"), ("1e8", "6.7e-5"), ("1", "6e-5")]:
            pos = scalar(a, age, d)
            rows.append(pos)
            if pos["rate_m_s"] != 0:
                neg = scalar(a, age, "-"+d)
                assert pos["rate_m_s"] == -neg["rate_m_s"] and pos["force_Pa"] == -neg["force_Pa"]
                assert pos["tangent_Pa_m"] == neg["tangent_Pa_m"]
    assert min(r["tangent_Pa_m"] for r in rows) < 0
    ref.table(out/"scalar.csv", rows)
    # A fixed cutoff at 100 would reject representable trial coordinates.
    assert np.isfinite(Law(.009).midpoint(np.array([-105., 105.]), np.ones(2), .0005)).all()
    for check in (lambda: Law(.0001), lambda: Law(.009).midpoint(np.array([800.]), np.ones(1), .0005)):
        try:
            check()
        except ArithmeticError:
            continue
        raise AssertionError("Missing range guard")


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    controls(directory)
    bounds(directory)
