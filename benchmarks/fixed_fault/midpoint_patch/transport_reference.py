"""Independent DGQ2 calculation for the translating hanging-node patch (SI)."""
from itertools import product

import numpy as np


def cells():
    """Return lower left corners and widths, indexed by the prescribed refinement tree."""
    for root in range(4):
        depth = 2 if root == 0 else 1
        for path in product(range(4), repeat=depth):
            x = y = 0.
            width = 1.
            for quadrant in (root, *path):
                width /= 2
                x += width * (quadrant % 2)
                y += width * (quadrant // 2)
            yield f"{root}_{depth}:" + "".join(map(str, path)), (x, y, width)


def basis(x):
    return np.column_stack(((1-x)*(1-2*x), 4*x*(1-x), x*(2*x-1)))


# Exact mass and volume derivative on [0,1]^2, x index fastest.
points, weights = (v/2 for v in np.polynomial.legendre.leggauss(4))
points += .5
shape = np.kron(basis(points), basis(points))
weighted_tests = shape.T * np.kron(weights, weights)
mass = weighted_tests @ shape
derivative = np.kron(np.eye(3), [[-3, 4, -1], [-1, 0, 1], [1, -4, 3]])
mesh = dict(cells())
half_step = .05
velocity = .125  # accepted velocity at t=0, distinct from the midpoint wall speed
beta = 1/(1 + half_step*10/1)
viscosity = half_step*10*beta
rate = 1/(4 + viscosity)  # dashpot balance with 1 Pa background shear


def recovery(y, width, rotate):
    parent = .3 + .5*(y + width*np.repeat(points, len(points)))
    normal = (2*beta-1)*parent
    shear = 2*viscosity*rate
    # The negative x normal gives L_slip,yx = -V. Rotate by half
    # the relative vorticity times the remaining physical half-step.
    angle = .5*rate*half_step if rotate else 0.
    change = shear*np.sin(2*angle)
    values = np.column_stack((normal-change, normal+change, np.full_like(normal, shear*np.cos(2*angle))))
    return np.linalg.solve(mass, weighted_tests @ values)


def inlet(y, time):
    # The prescribed inflow is constant in time throughout the outgoing leg.
    return (.3 + .5*y)[:, None] * np.array([1., 1., 0.])


def euler(field, time, include_inlet):
    result = {}
    for cell, (x, y, h) in mesh.items():
        local = field[cell]
        # Strong form. Only the left face needs the upwind jump. Intersect
        # physical intervals across all owners to integrate each subface once.
        jump = np.zeros_like(local)
        neighbors = [(key, bottom, width) for key, (left, bottom, width) in mesh.items()
                     if left + width == x and bottom < y+h and bottom+width > y]
        covered = 0.
        for key, bottom, width in neighbors or [(None, y, h)]:
            start = max(y, bottom)
            length = min(y+h, bottom+width) - start
            covered += length
            z = start + points*length
            tests = basis((z-y)/h)
            if x == 0:
                upwind = inlet(z, time) if include_inlet else 0.
            else:
                upwind = basis((z-bottom)/width) @ field[key][2::3]
            jump[::3] += length * (tests.T*weights) @ (upwind - tests @ local[::3])
        if covered != h:
            raise ValueError(f"Incomplete upwind face on {cell}")
        result[cell] = local + half_step*velocity*(np.linalg.solve(mass, jump)/h**2 - derivative @ local/h)
    return result


def advance(start, include_inlet=True):
    field = start
    for fraction, time in ((1., .05), (.25, .10), (2/3, .075)):
        trial = euler(field, time, include_inlet)
        field = {key: (1-fraction)*start[key] + fraction*trial[key] for key in mesh}
    return field


def predictions(published, recovery_rows):
    def index(rows):
        entries = {(r["cell"], int(r["component"]), int(r["basis"])): r for r in rows}
        expected = set(product(mesh, range(3), range(9)))
        if len(entries) != len(rows) or entries.keys() != expected:
            raise ValueError(f"Duplicate or missing DG identities: {expected ^ entries.keys()}")
        return entries

    measured = index(recovery_rows)
    endpoint = {key: recovery(y, h, False) for key, (_, y, h) in mesh.items()}
    rotated = {key: recovery(y, h, True) for key, (_, y, h) in mesh.items()}
    transported = advance(rotated)
    no_spin = advance(endpoint)
    no_inlet = advance(rotated, False)
    for (key, c, i), row in index(published).items():
        point = measured[key, c, i]
        x, y, h = mesh[key]
        np.testing.assert_allclose([float(row["x"]), float(row["y"]), float(point["ux"]), float(point["uy"])],
                                   [x+h*(i%3)/2, y+h*(i//3)/2, velocity, 0.], rtol=0, atol=2.e-10,
                                   err_msg=f"{key} component {c} basis {i} at 0.1 s")
        row.update(maxwell_Pa=point["maxwell_Pa"], rotated_Pa=point["rotated_Pa"],
                   expected_endpoint=endpoint[key][i, c], expected_rotation=rotated[key][i, c],
                   expected_final=transported[key][i, c], expected_moment=h*h*mass[i] @ transported[key][:, c],
                   no_spin=no_spin[key][i, c], no_inlet=no_inlet[key][i, c])
    first = published[0]
    print(f"  0.1 s, {first['cell']} xx[0] in Pa, Maxwell {first['expected_endpoint']:.12f}, "
          f"rotated {first['expected_rotation']:.12f}, transported {first['expected_final']:.12f}")
