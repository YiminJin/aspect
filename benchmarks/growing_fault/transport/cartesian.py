"""Independent nodal P2 material advection on a uniform Cartesian grid in metres."""
import math
import numpy as np


def basis(x, y):
    """Shape values and local derivatives. The last nodal index varies along y."""
    def shape(z):
        return np.array([(1-z)*(1-2*z), 4*z*(1-z), z*(2*z-1)]).T

    def gradient(z):
        return np.array([4*z-3, 4-8*z, 4*z-1]).T

    def product(f, g):
        return np.einsum('qi,qj->qij', f, g).reshape(len(x), 9)

    return (product(shape(x), shape(y)),
            product(gradient(x), shape(y)),
            product(shape(x), gradient(y)))


def advance(parents, velocities, exterior, dx, start, duration, *, observe_stage=None):
    """Transport each array column with the same old Q2 velocity. Keys are logical cell coordinates."""
    z, w = np.polynomial.legendre.leggauss(8)
    z, w = (1+z)/2, w/2
    x, y = np.meshgrid(z, z, indexing='ij')
    q, dxi, deta = basis(x.ravel(), y.ravel())
    area = np.outer(w, w).ravel()
    mass = q.T @ (area[:, None]*q)
    faces = []
    for axis in range(2):
        for side in range(2):
            coords = [z, z]
            coords[axis] = np.full_like(z, side)
            faces.append((axis, side, basis(*coords)[0], np.column_stack(coords)))

    def action(fields, time):
        derivative = {}
        for cell, values in fields.items():
            velocity = velocities[cell]
            u = q @ velocity
            volume = q.T @ (-area[:, None] * (u[:, 0, None]*(dxi @ values) + u[:, 1, None]*(deta @ values)))
            for axis, side, shape, coordinates in faces:
                inward = np.maximum(0., (1-2*side)*(shape @ velocity)[:, axis])
                neighbor = list(cell)
                neighbor[axis] += 2*side-1
                if tuple(neighbor) in fields:
                    opposite = faces[2*axis+1-side][2]
                    upstream = opposite @ fields[tuple(neighbor)]
                else:
                    upstream = exterior(time, dx*(coordinates + cell))
                volume += shape.T @ ((w*inward)[:, None]*(upstream-shape @ values))
            derivative[cell] = np.linalg.solve(mass, volume/dx)
        return derivative

    # The interior and face quadratures both constrain the accepted-velocity CFL.
    # In the mixed-wall experiment the extrema occur on the horizontal faces.
    sample = np.vstack([q, *(shape for _, _, shape, _ in faces)])
    inverse_dt = max(sum(np.max(abs(sample @ v), axis=0)) for v in velocities.values())/(dx*.1)
    count = math.ceil(duration*inverse_dt)
    fields = parents
    for k in range(count):
        h = duration/count
        time = start+k*h
        def euler(state, t, weight):
            if observe_stage is not None:
                observe_stage(state, t, h*weight)
            rhs = action(state, t)
            return {key: state[key]+h*rhs[key] for key in state}
        first = euler(fields, time, 1/6)
        second = {key: .75*fields[key]+.25*v for key,v in euler(first,time+h, 1/6).items()}
        fields = {key: (fields[key]+2*v)/3 for key,v in euler(second,time+h/2, 2/3).items()}
    return fields
