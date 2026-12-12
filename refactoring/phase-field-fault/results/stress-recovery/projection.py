"""Check the two affine DGQ2 projections against independently assembled moments (SI)."""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

# Exact integrals of the Lobatto cardinal polynomials on [0,1].
line_mass = np.array([[4, 2, -1], [2, 16, 2], [-1, 2, 4]])/30
mass = np.kron(line_mass, line_mass)
# Mature patch budget and roundoff for two projections at 2500 Pa on
# the cohesive patch (cond_2(M) < 48, 4096 eps includes scatter and RK).
MATURE = 2.e-10
COHESIVE = 4096*np.finfo(float).eps*2500
ENERGY = 1.e-11  # J/m, below the pilot work budget
components = ("xx", "yy", "xy", "zz")


def read(file):
    with file.open() as stream:
        return list(csv.DictReader(stream))


def compare(where, actual, expected, tol, unit):
    delta = abs(actual-expected)
    if not np.all(np.isfinite(delta) & (delta <= tol)):
        i, c = np.argwhere(~np.isfinite(delta) | (delta > tol))[0]
        raise ValueError(f"{where}, {components[c]} basis/sample {i}: expected {expected[i,c]:.16g}, "
                         f"measured {actual[i,c]:.16g}, allowance {tol:g} {unit}")
    return np.max(delta)


def basis(x):
    return np.column_stack(((1-x)*(1-2*x), 4*x*(1-x), x*(2*x-1)))


def rule(order, split=()):
    """Tensor Gauss on each vertical strip. Material point order is x outer, y inner."""
    z, w = np.polynomial.legendre.leggauss(order)
    z, w = (1+z)/2, w/2
    edges = [0., *split, 1.]
    x = np.concatenate([a+(b-a)*z for a,b in zip(edges, edges[1:])])
    wx = np.kron(np.diff(edges), w)
    return np.repeat(x, order), np.kron(basis(x), basis(z))[:, np.arange(9).reshape(3,3).T.ravel()], np.kron(wx,w)


def projection(shape, weights, samples, offset):
    rhs = (shape.T * weights) @ (samples-offset)
    return np.linalg.solve(mass, rhs)+offset, rhs


def check_cell(where, actual, result, rhs, offset, width, tol):
    error = compare(where, actual, result, tol, "Pa")
    moment = compare(where, width**2 * (mass @ (actual-offset)), width**2 * rhs, tol*width**2/2, "Pa m²")
    return error, moment


def mature(folder, interior):
    # Zero parent stress. Normal weight is 1/m throughout each horizontal
    # section (uniform phase, full width); it vanishes beyond the endpoints.
    parent, trial = [np.array([[float(r["x"]), float(r["rate"])] for r in read(folder/f"rates-{k}-0.csv")])
                     for k in (0, 1)]
    width, half = .25, .0125
    viscosity = half*100/(1+half*100/20)
    knot = 1/3
    if not interior:
        np.testing.assert_allclose(trial[:,0], [0., knot, 1.], atol=1.e-15, rtol=0)
    cells = defaultdict(list)
    for rank in (0, 1):
        for row in read(folder/f"projection-{rank}.csv"):
            cells[float(row["x"]), float(row["y"])].append(row)
    assert set(cells) == {(i/4, j/4) for i in range(4) for j in range(4)}
    worst = np.zeros(2)
    sensitivity = 0.
    for key, rows in sorted(cells.items()):
        assert [int(r["basis"]) for r in rows] == list(range(9))
        data = np.array([[float(r[k]) for k in ("Lxx","Lxy","Lyx","Lyy","old_spin","xx","yy","xy")] for r in rows])
        x0 = key[0]

        def slip(x, rates):
            return np.interp(x0+width*x, rates[:,0], rates[:,1], left=0., right=0.)

        def endpoint(order, cut):
            x, shape, weights = rule(order, cut)
            xx, xy, yx, yy = (shape @ data[:,:4]).T
            mean = (xx+yy)/3
            samples = 4*viscosity*np.column_stack((xx-mean, yy-mean, .5*(xy+yx-slip(x,trial))))
            return projection(shape, weights, samples, 0.)[0]

        # A vertical knot splits the cell into two rectangles. On each piece
        # N_i times the Q2 gradients and linear slip are polynomial-exact with
        # either product Gauss or the production order-five simplex rule.
        cut = [(knot-x0)/width] if x0 < knot < x0+width else []
        coefficients = endpoint(8, [] if interior else cut)
        if cut or interior:
            breaks = [(k-x0)/width for k in trial[:,0] if x0 < k < x0+width]
            other = endpoint(16, breaks) if interior else endpoint(8, [])
            sensitivity = max(sensitivity, np.max(abs(coefficients-other)))
        x, shape, weights = rule(8)
        a, b, shear = (shape @ coefficients).T
        twice_angle = half*(shape @ data[:,4]+slip(x,parent))
        c, s = np.cos(twice_angle), np.sin(twice_angle)
        diff = .5*(a-b)*c-shear*s
        samples = np.column_stack((.5*(a+b)+diff, .5*(a+b)-diff, .5*(a-b)*s+shear*c))
        rotated, rhs = projection(shape, weights, samples, 0.)
        worst = np.maximum(worst, check_cell(f"{folder.name} cell {key} at .025 s", data[:,5:], rotated,
                                              rhs, 0., width, MATURE))
    if not interior and sensitivity <= MATURE:
        raise ValueError("Uncut Q8 failed to distinguish the trace knot")
    detail = "Q8 vs split integration" if interior else "wrong uncut Q8"
    print(f"{folder.name} max Pa and Pa m² {worst}, {detail} {sensitivity:.6g} Pa")


def advect(coefficients):
    """One outgoing step at 0.125 m/s. The mesh is uniform with 16 cells across."""
    start = coefficients.reshape(8,16,3,3,3)  # cell y,x, then nodal y,x, then component
    lift = np.linalg.inv(line_mass)[:,0,None]
    derivative = np.array([[-3,4,-1],[-1,0,1],[1,-4,3]])
    courant = .125*.005/.125
    field = start
    for fraction in (1., .25, 2/3):
        upstream = np.roll(field[:,:,:,-1], 1, axis=1)
        upstream[:,0] = 2500*(1+.005*1.e6/1.e8)*np.array([-1.,1.,0.])
        jump = upstream-field[:,:,:,0]
        euler = field+courant*(lift*jump[...,None,:]-derivative @ field)
        field = (1-fraction)*start + fraction*euler
    return field.reshape(coefficients.shape)


def cohesive(folder, order):
    width = .125
    _, shape, weights = rule(order)
    source, published, history, positions = {}, {}, {}, {}
    for rank in (0, 1):
        records = read(folder/f"projection-1-{rank}.csv")
        assert any(abs(float(r["xy"])) > COHESIVE for r in records) or folder.parent.name == "rigid"
        for rows, dest, index, columns in (
                (records, source, "q", components),
                (read(folder/f"points-0001-r{rank}.csv"), history, "q", ["tau"+c for c in components])):
            for r in rows:
                key = (r["cell"], int(r[index]))
                assert key not in dest
                dest[key] = [float(r[k]) for k in columns]
                if dest is history and key[1] == 0:
                    positions[int(float(r["y"])/width), int(float(r["x"])/width)] = key[0]
        for r in read(folder/f"fields-0001-r{rank}.csv"):
            c = int(r["component"])-4
            if 0 <= c < 3:
                key = (r["cell"], int(r["local"]), c)
                assert key not in published
                published[key] = float(r["value"])
    cells = [positions[y,x] for y in range(8) for x in range(16)]
    assert len(source) == len(history) == len(cells)*order**2 and len(published) == len(cells)*27
    native = np.array([[source[cell,q] for q in range(order**2)] for cell in cells])
    origin = native[:,0:1,:3]
    rhs = (shape.T*weights) @ (native[:,:,:3]-origin)
    projected = np.linalg.solve(mass,rhs)+origin
    if folder.parent.name == "rigid":
        np.testing.assert_allclose(native, np.broadcast_to(native[0,0],native.shape), atol=COHESIVE, rtol=0)
    elif np.max(abs(projected[:,:,0]-projected[:,:,1])) <= COHESIVE:
        raise ValueError("Swapped xx and yy undetected")
    moving = folder.parent.name == "moving"
    final = advect(projected) if moving else projected
    if moving:
        assert np.max(abs(final-projected)) > COHESIVE
    worst = np.zeros(3)
    energy = 0.
    for j, cell in enumerate(cells):
        actual = np.array([[published[cell,i,c] for c in range(3)] for i in range(9)])
        where = f"{folder.parent.name} cell {cell} at .01 s"
        moments = mass @ (final[j]-origin[j]) if moving else rhs[j]
        errors = check_cell(where, actual, final[j], moments, origin[j], width, COHESIVE)
        values = shape @ final[j]
        full = np.column_stack((values, -values[:,0]-values[:,1]))
        point_error = compare(where, np.array([history[cell,q] for q in range(order**2)]), full, 2*COHESIVE, "Pa")
        worst = np.maximum(worst, (*errors, point_error))
        values = shape @ projected[j]
        stress = np.column_stack((values, -values[:,0]-values[:,1]))
        energy += width**2 * weights @ ((stress-native[j])*(stress+native[j])) @ [1.,1.,2.,1.]/4.e6
    measured = float(read(folder/"balance-0001.csv")[0]["projection_energy"])
    np.testing.assert_allclose(measured, energy, atol=ENERGY, rtol=0)
    print(f"{folder.parent.name} max Pa, Pa m², native Pa {worst}, projection {energy:.12g} J/m, "
          f"defect {measured-energy:+.3g} J/m")


if __name__ == "__main__":
    root = Path(sys.argv[1])
    for route in ("boundary", "interior"):
        mature(root/route, route == "interior")
    for case in ("q2", "q6", "rigid", "moving"):
        cohesive(root/case/"output", 2 if case == "q2" else 6)
