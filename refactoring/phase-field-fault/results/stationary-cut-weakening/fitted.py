"""Independent FE reference with actual faces on all four band interfaces.

Rotate the Cartesian core as a rigid body. Interpolate the vertex rotation
back to zero outside the core, keeping the physical boundary square. Use
bilinear cells with Q2/Q1 fields and a separate shear-variance assembly.
"""
from pathlib import Path
import sys
import time

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
from space import ref, F, k, D, probes, center, peak, memory


def vertices(n):
    assert n % 16 == 0
    x, y = np.meshgrid(np.arange(n+1)/n-.5, np.arange(n+1)/n-.5)
    radius = np.hypot(x, y)
    blend = np.clip((.5-radius)/.119, 0, 1)
    angle = np.pi/6*blend**2*(3-2*blend)
    assert np.all(blend[(abs(x) <= .375) & (abs(y) <= .0625)] == 1)
    z = (x+1j*y)*np.exp(1j*angle)
    return np.stack((z.real, z.imag), axis=2)


def bulk(n, order):
    grid = vertices(n)
    y, x = np.indices((n, n)).reshape(2, -1)
    corners = grid[y[:, None]+[0, 0, 1, 1], x[:, None]+[0, 1, 0, 1]]
    total = 2*(2*n+1)**2+(n+1)**2
    ux = 2*(x+y*(2*n+1))
    ux = ux[:, None]+[i+j*(2*n+1) for j in range(3) for i in range(3)]
    pressure = 2*(2*n+1)**2+x+y*(n+1)
    ids = np.c_[2*ux, 2*ux+1, pressure[:, None]+[0, 1, n+1, n+2]]
    matrix = np.zeros((n*n, 22, 22))
    force = np.zeros(total)
    t = np.array([np.sqrt(.75), .5])
    normal = np.array([-t[1], t[0]])
    minimum = np.inf
    volume = 0.
    a, weights = ref.gauss(order)
    values, derivs = ref.basis(a)
    # A bilinear map has affine determinant. Check its minimum at corners.
    for r in (0., 1.):
        for s in (0., 1.):
            jac = np.array([[s-1, 1-s, -s, s], [r-1, -r, 1-r, r]])@corners
            minimum = min(minimum, np.linalg.det(jac).min()*n*n)
    assert minimum > 0
    for i, r in enumerate(a):
        for j, s in enumerate(a):
            shape = np.array([(1-r)*(1-s), r*(1-s), (1-r)*s, r*s])
            jac = np.array([[s-1, 1-s, -s, s], [r-1, -r, 1-r, r]])@corners
            area = weights[i]*weights[j]*np.linalg.det(jac)
            volume += area.sum()
            grad = np.array([np.kron(values[j], derivs[i]), np.kron(derivs[j], values[i])])
            dx, dy = np.moveaxis(np.linalg.inv(jac)@grad, 1, 0)
            zeros = np.zeros_like(dx)
            xx, yy = np.c_[dx, zeros], np.c_[zeros, dy]
            div = xx+yy
            shear = np.c_[dy, dx]
            # 3-D plane-strain deviator, component-wise pressure coupling.
            strain = np.stack((xx-div/3, yy-div/3, -div/3, shear/np.sqrt(2)), axis=1)
            matrix[:, :18, :18] += (2*area[:, None, None])*(strain.transpose(0, 2, 1)@strain)
            matrix[:, 18:, :18] -= shape[None, :, None]*(area[:, None]*div)[:, None, :]
            xy = shape@corners
            f = (xy@normal)*np.exp(-.5*((xy@normal/.08)**2+(xy@t/.24)**2))
            vector = np.kron(t, np.kron(values[j], values[i]))
            np.add.at(force, ids[:, :18], (k*ref.beta(4*D)*area*f)[:, None]*vector)
    assert abs(volume-1) < 1.e-12
    matrix[:, :18, 18:] = matrix[:, 18:, :18].transpose(0, 2, 1)
    A = coo_matrix((matrix.ravel(), (ids.repeat(22, axis=1).ravel(), np.tile(ids, (1, 22)).ravel())),
                   shape=(total, total)).tocsc()
    free = np.ones(total, bool)
    walls = np.arange((2*n+1)**2).reshape((2*n+1,)*2)
    boundary = np.r_[walls[0], walls[-1], walls[:, 0], walls[:, -1]]
    free[2*boundary] = free[2*boundary+1] = free[2*(2*n+1)**2] = False
    return A[free][:, free], force[free], ids[:, :18], free, minimum


def sections(n, ids, free, s, side):
    """Integrate engineering shear in the rigidly rotated affine core."""
    r, w = ref.gauss(4)
    count = n//8
    col = np.floor(n*(s+.5)+side*1.e-11).astype(int)
    xi = n*(s+.5)-col
    row = 7*n//16+np.arange(count)
    cells = (col[:, None]+n*row).ravel()
    X, dX = ref.basis(xi)
    Y, dY = ref.basis(r)
    gs = n*(Y[None, :, :, None]*dX[:, None, None, :]).reshape(len(s), 4, 9)
    gr = n*(dY[None, :, :, None]*X[:, None, None, :]).reshape(len(s), 4, 9)
    gamma = np.concatenate((np.sqrt(.75)*gr-.5*gs, .5*gr+np.sqrt(.75)*gs), axis=2)
    g = np.repeat(gamma, count, axis=0)
    grad = coo_matrix((g.ravel(), (np.arange(len(g)*4).repeat(18), ids[cells].repeat(4, axis=0).ravel())),
                      shape=(len(g)*4, len(free))).tocsr()[:, free]
    return grad, np.tile(w/n, count)


def solve(n, order):
    start = time.monotonic()
    A, rhs, ids, free, determinant = bulk(n, order)
    s, ds = ref.panels(np.linspace(-.375, .375, 3*n//4+1), 4)
    grad, dr = sections(n, ids, free, s, 1)
    weight = F*ds[:, None]*dr
    factor = splu(A)
    intact = u = factor.solve(rhs)
    for _ in range(30):
        gamma = (grad@u).reshape(len(s), -1)
        variance = gamma-(gamma@dr)[:, None]/.125
        defect = rhs-A@u+grad.T@(weight*variance).ravel()
        if peak(defect) < 1.e-11:
            break
        u = u+factor.solve(defect)
    assert peak(defect) < 1.e-11
    readings = []
    for side in (-1, 1):
        g, dr = sections(n, ids, free, probes[center], side)
        readings.append(((g@np.c_[intact, u]).reshape(center.sum(), -1, 2).transpose(0, 2, 1)@dr)/(.125*k))
    average = np.mean(readings, axis=0)
    jump = abs(readings[0]-readings[1])
    rows = [dict(n=n, order=order, s=x, intact_MPa=a, locked_MPa=b, jump_MPa=j)
            for x, (a, b), j in zip(probes[center], average, jump[:, 1])]
    cost = dict(n=n, order=order, rows=len(u), det_min_scaled=determinant, residual_um=peak(defect),
                mean_MPa=average[:, 1].mean(), max_jump_MPa=peak(jump[:, 1]),
                elapsed_s=time.monotonic()-start, MiB=memory())
    print(cost, flush=True)
    return rows, cost


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    readings, costs = [], []
    for n, order in [(32, 8), (48, 8), (64, 8), (64, 10), (96, 8)]:
        values, cost = solve(n, order)
        readings += values
        costs.append(cost)
        ref.table(folder/"fitted.csv", readings)
        ref.table(folder/"fitted_cost.csv", costs)
