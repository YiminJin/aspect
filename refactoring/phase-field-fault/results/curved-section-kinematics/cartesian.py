"""Two independent evaluations of a continuous tensor-product Q2 velocity."""
import numpy as np
from numpy.polynomial.legendre import leggauss

from geometry import dot, width


shift = np.array([.347, .219])


def panels(tube, angles, dx, order, split=True):
    """Clip each actual ray against the vertical and horizontal cell lines."""
    nodes, weights = leggauss(order)
    X, _, normals, _ = tube.frame(angles)
    owners, positions, lengths = [], [], []
    for i, (foot, direction) in enumerate(zip(X, normals)):
        cuts = [-width, width]
        if split:
            for x, d, origin in zip(foot, direction, shift):
                if abs(d) < 1.e-14:
                    continue
                lower = (x-width*abs(d))/dx+origin
                upper = (x+width*abs(d))/dx+origin
                for j in range(int(np.floor(lower))+1, int(np.ceil(upper))):
                    cuts.append(((j-origin)*dx-x)/d)
        cuts = np.unique(cuts)
        half = np.diff(cuts)/2
        owners.append(np.full(len(half)*order, i))
        positions.append((cuts[:-1, None]+half[:, None]*(1+nodes)).ravel())
        lengths.append((half[:, None]*weights).ravel())
    ids, z, dz = map(np.concatenate, (owners, positions, lengths))
    assert np.max(abs(np.bincount(ids, dz)-2*width)) < 1.e-15
    return ids, z, dz


def nodal_values(tube, xy, dx, case):
    cells = np.floor(xy/dx+shift).astype(int)
    local = xy/dx+shift-cells
    stencil = np.stack(np.meshgrid(np.arange(3), np.arange(3), indexing="ij"), axis=-1)
    indices = 2*cells[:, None, None, :]+stencil
    nodes, index = np.unique(indices.reshape(-1, 2), axis=0, return_inverse=True)
    sites = (nodes/2-shift)*dx
    u, z = tube.inverse(sites)
    projection = np.max(abs(tube.points(u, z)-sites))
    values = tube.velocity(u, z, case)
    return local, values[index].reshape(-1, 3, 3, 2), projection


def shape(t):
    return np.column_stack(((1-t)*(1-2*t), 4*t*(1-t), t*(2*t-1)))


def derivative(t):
    return np.column_stack((4*t-3, 4-8*t, 4*t-1))


def evaluate(x, y, values):
    return np.einsum("pi,pj,pijd->pd", x, y, values)


def normal_derivative(tube, u, z, local, values, dx):
    """Differentiate n(u)·v_h(X(u)+z n(u)) at fixed z by complex step.

    Use power coefficients, independent of the real shape gradients.
    Each quadrature point is interior to a ray segment in one cell.
    """
    step = 1.e-20
    base = tube.points(u, z)
    X, _, n, _ = tube.frame(u+1j*step)
    point = X+z[:, None]*n
    xi = local+(point-base)/dx
    transform = np.array([[1., 0., 0.], [-3., 4., -1.], [2., -4., 2.]])

    def powers(x):
        return np.column_stack((np.ones_like(x), x, x*x)) @ transform

    v = evaluate(powers(xi[:, 0]), powers(xi[:, 1]), values)
    return np.imag(dot(n, v))/(step*tube.frame(u)[3])


def measure(tube, angles, cells, order, case="combined", split=True):
    dx = width/cells
    ids, z, dz = panels(tube, angles, dx, order, split)
    u = angles[ids]
    _, m, n, _ = tube.frame(u)
    J = 1-tube.curvature(u)[0]*z
    local, values, projection = nodal_values(tube, tube.points(u, z), dx, case)
    x, y = local.T
    dv_dx = evaluate(derivative(x), shape(y), values)/dx
    dv_dy = evaluate(shape(x), derivative(y), values)/dx
    shear = (2*m[:, 0]*n[:, 0]*dv_dx[:, 0]+2*m[:, 1]*n[:, 1]*dv_dy[:, 1]
             +(m[:, 0]*n[:, 1]+m[:, 1]*n[:, 0])*(dv_dy[:, 0]+dv_dx[:, 1]))
    normal = normal_derivative(tube, u, z, local, values, dx)
    total = np.bincount(ids, dz*shear/J)
    correction = np.bincount(ids, dz*normal/J**2)

    def trace(distance):
        foot = tube.points(angles, distance)
        coord, nodes, _ = nodal_values(tube, foot, dx, case)
        face = evaluate(shape(coord[:, 0]), shape(coord[:, 1]), nodes)
        return dot(face, tube.frame(angles)[1])/(1-tube.curvature(angles)[0]*distance)

    wall = trace(width)-trace(-width)
    return wall, total, correction, projection
