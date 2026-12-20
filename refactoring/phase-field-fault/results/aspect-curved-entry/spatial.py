"""Reconstruct all support identities and normalized reactions in Cartesian coordinates."""
from pathlib import Path
import numpy as np
import stage_20c2_checks as independent


def reference(alpha):
    q, w = np.polynomial.legendre.leggauss(24)
    u, v = np.meshgrid((q+1)/2, (q+1)/2)
    area = np.outer(w, w)/4
    foot = independent.inverse(independent.X0+independent.H*u, independent.Y0+independent.H*v, alpha)
    slope = independent.graph(foot, alpha)[1]
    projected = (1-slope**2)/(1+slope**2)
    def quadratic(t):
        return [(1-t)**2, 2*t*(1-t), t*t]
    affine = [1-9*(82/85)**2*np.sum(area*i*j*projected**2)
              for j in quadratic(v) for i in quadratic(u)]
    return independent.margins(u, v, slope, area), affine


def verify():
    seen = set()
    source = Path(__file__).with_name("data")/"support.txt"
    for line in source.read_text().splitlines():
        data = np.fromstring(line, sep=" ")
        alpha = data[0]
        strike, normal, n, samples, prefix = data[1:6].astype(int)
        seen.add((alpha, strike, normal))
        x, _ = independent.strikes(alpha, strike)
        y, p, _ = independent.graph(x, alpha)
        left = x-p*(independent.Y0-y)
        right = x-p*(independent.Y1-y)
        hits = (np.maximum(left, right)>independent.X0) & (np.minimum(left, right)<independent.X1)
        column = (x>independent.X0) & (x<independent.X1)
        assert n == len(x) and np.array_equal(np.flatnonzero(hits), data[24:])
        if alpha > 0:
            expected = {6: (2372, 156, 162, 12, 6), 8: (3104, 208, 216, 16, 8)}
            assert (n, sum(column), sum(hits), sum(hits & ~column), sum(column & ~hits)) == expected[strike]
            assert np.all((x[hits & ~column] > independent.X[27]) & (x[hits & ~column]<independent.X0))
            assert prefix == sum(x<1.5)
        if not alpha:
            assert (n, samples, sum(hits), sum(column ^ hits)) == (304, 29184, 8, 0)
        bubble, affine = reference(alpha)
        error = abs(data[6:15]-bubble)
        linear = max(abs(data[15:24]-affine))
        assert linear < 1.e-12 and min(data[6:24]) > 0
        if normal >= 6 or not alpha:
            assert max(error) < 1.e-12
        elif alpha>0:
            assert np.argmax(error)==3 and abs(max(error)-8.71391667e-7)<1.e-13
        print(alpha, strike, normal, n, samples, prefix, sum(hits), f"{max(error):.6g}", f"{linear:.6g}")
    assert seen == {(0., 6, 4)} | {(a, s, t) for a in (.08, -.08) for s in (6,8) for t in (4,6,8)}


if __name__ == "__main__":
    verify()
