"""Compare the coupled FE state to new evaluations by the production operators."""
from pathlib import Path
import sys

import numpy as np

from mechanics import G, beta, Mesh, Strip
from checks import save, maximum


def owned(directory, stem, ranks, count):
    parts = []
    for rank in range(ranks):
        data = np.loadtxt(directory/f"{stem}-{rank}.txt")
        assert len(data) and np.all(data[:, 0] % ranks == rank)
        parts.append(data)
    rows = np.vstack(parts)
    rows = rows[rows[:, 0].argsort()]
    np.testing.assert_array_equal(rows[:, 0], np.arange(count))
    return rows[:, 1:]


def compare(root, ranks, serial):
    path = root/f"production-{ranks}"
    s = Strip(Mesh())
    records = {}
    errors = []
    for law in ("L", "R0"):
        with (root/"runs"/f"{law}.txt").open() as stream:
            n, length, h, scale, I, count = map(float, stream.readline().split())
            if law == "R0":
                supplied = np.fromstring(stream.readline(), sep=" ")
            data = np.loadtxt(stream)
        assert n == s.mesh.line and h == s.h and count == len(s.area)
        x, z, area, phi, ux, wz, uz, wx, xx, zz, yy, shear, strain = data.T
        np.testing.assert_array_equal(area, s.area)
        target = np.load(root/"runs"/f"{law}-reference.npz")
        speed = target["V"]
        # Rebuild the periodic basis directly from physical coordinates.
        segment = np.floor(x*n/length).astype(int)
        xi = x*n/length-segment
        N = np.zeros((len(x), len(speed)))
        N[np.arange(len(x)), segment] = 1-xi
        N[np.arange(len(x)), (segment+1) % len(speed)] = xi
        H = s.mesh.compliance(z)
        T = s.B*shear+s.k*(uz+wx)
        assert np.ptp(ux) > 1e-4 and np.ptp(shear) > 1e-3

        def check(key, observed, reference):
            np.testing.assert_allclose(observed, reference, atol=1e-12, rtol=1e-11, err_msg=key)
            records[law, key] = observed
            gap = 0.
            if serial:
                ref = serial[law, key]
                np.testing.assert_allclose(observed, ref, atol=1e-12, rtol=1e-11, err_msg=key)
                gap = maximum(observed-ref)
            errors.append(dict(ranks=ranks, law=law, quantity=key, reference_max=maximum(reference),
                               absolute=maximum(observed-reference), rank_gap=gap))

        if law == "L":
            nodes = np.loadtxt(path/"curve.txt")
            element, coordinate, q, a, *stress, power = owned(path, "local", ranks, len(x)).T
            F = H/(1+H)
            free = F*T/s.k-(1-F)*strain/h
            check("segment", element, segment)
            check("coordinate", coordinate, xi)
            check("free", nodes[:, 0], N.T @ (area*free))
            check("mass", nodes[:, 3::2], s.mass.toarray())
            check("mobility", nodes[:, 4::2], N.T @ ((area*F/s.k)[:, None]*N))
            check("speed", nodes[:, 1], speed)
            check("q", q, target["q"].ravel())
            check("a", a, target["a"].ravel())
            check("tensor", np.array(stress), target["stress"].reshape(4, -1))
            check("moment", N.T @ (area*q), s.mass @ speed)
            line_power = beta*speed @ (s.mass @ speed)
            check("bulk_power", power.sum(), line_power)
            check("line_power", nodes[:, 2].sum(), line_power)
        else:
            assert min(supplied) > 1e-20
            np.testing.assert_array_equal(supplied, speed)
            chi, v, t = owned(path, "mature", ranks, len(x)).T
            rows = np.loadtxt(path/"balance.txt")
            K = rows[:, 1:].T
            weight = H/I

            def residual(V):
                return N.T @ (area*weight*(T-(s.k*weight+beta)*(N @ V)))

            check("chi", chi, weight)
            check("speed", v, N @ speed)
            check("t", t, target["stress"][3].ravel())
            check("physical", rows[:, 0], residual(speed))
            check("equilibrium", rows[:, 0], np.zeros_like(speed))
            check("negative_derivative", K, N.T @ ((area*weight*(s.k*weight+beta))[:, None]*N))
            direction = np.cos(2*np.pi*np.arange(len(speed))/len(speed))
            for step in (1/64, 1/256, 1/1024):
                delta = (residual(speed+step*direction)-residual(speed-step*direction))/(2*step)
                check(f"derivative_{int(1/step)}", -K @ direction, delta)
            check("power", area @ (t*chi*v), beta*speed @ (s.mass @ speed))
            assert maximum(N.T @ (area*(t-beta*v))) > 1e-4
    return errors, records


if __name__ == "__main__":
    root = Path(sys.argv[1])
    one, data = compare(root, 1, None)
    two, _ = compare(root, 2, data)
    save(root/"production.csv", one+two)
    print("max absolute errors", max(row["absolute"] for row in one+two),
          "rank difference", max(row["rank_gap"] for row in two))
