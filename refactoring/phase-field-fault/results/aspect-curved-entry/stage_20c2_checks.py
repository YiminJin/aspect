"""Two manufactured checks for the Stage 20C.2 ASPECT experiment.

Run with Python 3 and NumPy. No ASPECT output or project modules are needed.
All positions below are in units of ell. Indices count from the lower left.
These are tests of integration and support, without propagation or a time step.
"""

import numpy as np
from numpy.polynomial.legendre import leggauss

NX, NY = 36, 24
X = np.linspace(-6.0, 6.0, NX + 1)
Y = np.linspace(-4.0, 4.0, NY + 1)
H = X[1] - X[0]
I, J = 28, 11
X0, X1 = X[I:I + 2]
Y0, Y1 = Y[J:J + 2]


def graph(xi, alpha):
    """Return height, slope, and second derivative in scaled coordinates."""
    b = np.clip((np.abs(xi) - 1.5) / 2.5, 0, 1)
    y = 40 * alpha * np.sign(xi) * b**3 * (1/3 - b/2 + b*b/5)
    p = 16 * alpha * b**2 * (1-b)**2
    dd = 32 * alpha * np.sign(xi) * b * (1-b) * (1-2*b) / 2.5
    return y, p, dd


def inverse(x, y, alpha):
    """Find the foot by monotonicity at fixed physical y."""
    lo, hi = np.full_like(x, -6.0), np.full_like(x, 6.0)
    for _ in range(60):
        mid = (lo + hi) / 2
        height, p, _ = graph(mid, alpha)
        left = mid - p * (y-height) < x
        lo, hi = np.where(left, mid, lo), np.where(left, hi, mid)
    return (lo + hi) / 2


def strikes(alpha, order):
    x, y = np.meshgrid(X, Y)
    roots = inverse(x, y, alpha).ravel()
    raw = np.sort(np.r_[X, -4, -1.5, 1.5, 4, roots])
    edges = raw[np.r_[True, np.diff(raw) > 1.e-12]]
    rules = {n: leggauss(n) for n in {order, 8}}
    xi, w = [], []
    for left, right in zip(edges[:-1], edges[1:]):
        center, radius = (left+right)/2, (right-left)/2
        bend = graph(center, alpha)[1] != 0
        q, weight = rules[order if bend else 8]
        xi.extend(center + radius*q)
        w.extend(radius*weight)
    return np.array(xi), np.array(w)


def cell_rays(alpha, order):
    """Clip directly to one cell. No need for a global cell search."""
    xi, w = strikes(alpha, order)
    height, p, dd = graph(xi, alpha)
    own = (xi > X0) & (xi < X1)
    lo, hi = np.full_like(xi, Y0), np.full_like(xi, Y1)
    oblique = p != 0
    a = height[oblique] + (xi[oblique]-X0)/p[oblique]
    b = height[oblique] + (xi[oblique]-X1)/p[oblique]
    lo[oblique] = np.maximum(Y0, np.minimum(a, b))
    hi[oblique] = np.minimum(Y1, np.maximum(a, b))
    hit = (hi > lo) & (oblique | own)
    counts = tuple(map(int, (xi.size, own.sum(), hit.sum(),
                             (hit & ~own).sum(), (own & ~hit).sum())))
    print(f"alpha={alpha:.2f} bend Q{order}  total, column, intersecting, missed, extra = {counts}")
    return counts, [v[hit, None] for v in (xi, w, height, p, dd, lo, hi)]


def margins(u, v, p, weight):
    """Local Bernstein rows for ux = (S/G) h 4u(1-u)v(1-v), uy = 0.

    The field is zero outside this cell. S=82 MPa, cohesion=85 MPa.
    Damage, resistance, and obstacle vanish. Weight is physical area / h^2.
    """
    cos2, sin2 = (1-p*p)/(1+p*p), 2*p/(1+p*p)
    z = 4 * (cos2*u*(1-u)*(1-2*v) - sin2*v*(1-v)*(1-2*u))
    bx = [(1-u)**2, 2*u*(1-u), u*u]
    by = [(1-v)**2, 2*v*(1-v), v*v]
    integrals = [np.sum(weight*a*b*z**2) for b in by for a in bx]
    return 1 - 9*(82/85)**2 * np.array(integrals)


def clipped(data, n):
    xi, w, height, p, dd, lo, hi = data
    q, wn = leggauss(n)
    y = (lo + hi + (hi-lo)*q)/2
    x = xi - p*(y-height)
    # At fixed y the determinant from (xi,y) is g^2 J.
    area = w * wn * (hi-lo)/2 * (1 + p*p - dd*(y-height))
    np.testing.assert_allclose(area.sum()/H**2, 1, rtol=0, atol=5.e-12)
    return margins((x-X0)/H, (y-Y0)/H, p, area/H**2)


def cartesian(n):
    q, w = leggauss(n)
    u, v = np.meshgrid((q+1)/2, (q+1)/2)
    xi = inverse(X0+u*H, Y0+v*H, .08)
    p = graph(xi, .08)[1]
    return margins(u, v, p, np.outer(w, w)/4)


def main():
    print(f"Cell ({I},{J}), global Bernstein rows {9*(J*NX+I)} through {9*(J*NX+I)+8}")
    np.testing.assert_equal(cell_rays(0., 6)[0], (304, 8, 8, 0, 0))
    reference = cartesian(24)
    np.testing.assert_allclose(cartesian(16), reference, rtol=0, atol=1.e-12)
    for order, expected in [(6, (2372, 156, 162, 12, 6)), (8, (3104, 208, 216, 16, 8))]:
        counts, data = cell_rays(.08, order)
        np.testing.assert_equal(counts, expected)
        for n in (4, 5, 6, 8, 12):
            m = clipped(data, n)
            err = np.abs(m-reference)
            print(f"  normal Q{n:<2}  max absolute margin difference {err.max():.5e}  local row 3 = {m[3]:.12f}")
            if n == 4:
                np.testing.assert_allclose(err.max(), 8.71391667e-7, rtol=1.e-6, atol=0)
                np.testing.assert_equal(err.argmax(), 3)
            if n >= 6:
                np.testing.assert_allclose(m, reference, rtol=0, atol=1.e-12)
    print("Checks passed. The bubble is a prescribed FE field. All nine margins stay positive.")


if __name__ == "__main__":
    main()
