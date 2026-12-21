"""Locate sign differences at the zero-load obstacle with 60-digit quadrature."""
import numpy as np
from mpmath import mp

from cases import ActivationPlane, parent, native, base, write, root, wide
from plane import read
from fe_stream import restore


def exact_rows(d, ids):
    # Gauss 3 integrates every Bernstein volume and face product exactly
    # in real arithmetic. Construct the reference matrices by quadrature
    # and apply each trace separately to the actual incoming binary data.
    mp.dps = 60
    nodes, weights = mp.gauss_quadrature(3, "legendre")
    def basis(x):
        return [mp.matrix([(1-x)**2, 2*x*(1-x), x**2]),
                mp.matrix([2*x-2, 2-4*x, 2*x])]
    M, K = mp.zeros(3), mp.zeros(3)
    for u, w in zip(nodes, weights):
        v, g = basis((1+u)/2)
        M += w/2*v*v.T
        K += w/2*g*g.T
    rows = {}
    for i in ids:
        c, j = divmod(int(i), 9)
        X, Y = c%36, c//36
        value = mp.mpf(1)
        for axis, stride in enumerate([1, 36]):
            a, b = (j%3, j//3) if axis == 0 else (j//3, j%3)
            def traces(offset, t):
                def coefficient(m):
                    k = 3*t+m if axis==0 else 3*m+t
                    n, den = d[(c+stride*offset)*9+k].as_integer_ratio()
                    return mp.mpf(int(n))/int(den)
                return mp.matrix([coefficient(m) for m in range(3)])
            for t in range(3):
                term = (K*traces(0,t))[a]
                for side in (0, 1):
                    sign = 2*side-1
                    if not (0 <= (X, Y)[axis]+sign < (36, 24)[axis]):
                        continue
                    v, g = basis(side)
                    z, h = basis(1-side)
                    own, other = traces(0,t), traces(sign,t)
                    jump = sign*((v.T*own)[0]-(z.T*other)[0])
                    mean = ((g.T*own)[0]+(h.T*other)[0])/2
                    term += sign*v[a]*(90*jump-mean)-g[a]*jump/2
                # 2 ell² / (cell area / 9) for ell = 3 cell widths.
                value += 162*M[b,t]*term
        rows[i] = wide(mp.nstr(value, 35))
    return rows


if __name__ == "__main__":
    o = ActivationPlane()
    (_, s, _, r), _ = parent(o, "quiet")
    start = read(native/"quiet/start.bin", o).end
    first = read(native/"quiet/pair1.bin", o)
    trial = restore(base/"quiet/pair1.npz",o)[0]
    assert not s.u.any() and not s.shear and not s.V.any() and not s.f.any()
    assert np.array_equal(s.d, start.s.d)
    assert all(np.array_equal(s.d, a.d) for a in [first.mid.s, first.end.s, *trial[:2]])
    a, b = start.rows/o.mass, r/o.mass
    ids = np.flatnonzero(o.allowed & (np.minimum(a,b)<1.e-9))
    exact = exact_rows(s.d, ids)
    records = [dict(row=i, native=a[i], python=b[i], exact=exact[i],
                    native_g=first.mid.rows[i]/o.mass[i], python_g=trial[2][i]/o.mass[i],
                    native_e=first.end.rows[i]/o.mass[i], python_e=trial[3][i]/o.mass[i])
               for i in ids]
    write(root/"seed.csv", records)
    for stage in ("", "_g", "_e"):
        flipped = [x for x in records if (x["native"+stage]<0) != (x["python"+stage]<0)]
        print(stage, len(flipped), flipped[0])
    print("rows", len(ids), "defects", max(abs(exact[i]-a[i]) for i in ids),
          max(abs(exact[i]-b[i]) for i in ids))
