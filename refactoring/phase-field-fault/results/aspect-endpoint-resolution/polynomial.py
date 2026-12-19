"""Exact polynomial check of the four unformed rows at the last permission.

The geometry here is the uniform straight 36 x 24 case. Before permission
the whole column is intact. There is no non-polynomial section return in
its driving term. Use rational moments and the saved displacements and
phase, without re-solving either equilibrium.
"""
from fractions import Fraction
from pathlib import Path
import sys

import numpy as np

from brackets import native_log
from integrate import configuration, full_plane, prior, recover, wide
from chart import G


def rational(value):
    return Fraction(*value.as_integer_ratio())


def moment(i, power):
    """Integral of the quadratic Bernstein test i times x**power on [0,1]."""
    return sum(Fraction(c, power+k+1) for k, c in enumerate(bernstein[i]))


bernstein = ((1, -2, 1), (0, 2, -2), (0, 0, 1))
lagrange = ((1, -3, 2), (0, 4, -4), (0, -1, 2))


def mechanical_load(state, x, y, i, j, modulus):
    # Nodes of this interior element in the array of free Q2 nodes.
    disp = state.u[:2*71*47].reshape(2, 47, 71)
    # Expand the engineering shear stress in powers of the two unit coordinates.
    tau = [[Fraction(0) for _ in range(3)] for _ in range(3)]
    tau[0][0] = rational(state.shear)
    for a, X in enumerate(lagrange):
        for b, Y in enumerate(lagrange):
            u, v = map(rational, disp[:, 2*y+b-1, 2*x+a-1])
            for r in range(3):
                for s in range(3):
                    factor = modulus*48*X[r]*Y[s]
                    if s:
                        tau[r][s-1] += u*factor*s
                    if r:
                        tau[r-1][s] += v*factor*r
    # At d=0, H'(0)/(2 G) = fracture density / cohesion^2.
    terms = [(r, s, value) for r, row in enumerate(tau) for s, value in enumerate(row) if value]
    return 9*sum(v*w*moment(i, r+a)*moment(j, s+b)
                 for r, s, v in terms for a, b, w in terms)/85_000_000**2


def exact_terms(state, row):
    y, x, j, i = map(int, np.unravel_index(row, (24, 36, 3, 3)))
    assert (x, i) in ((7, 2), (28, 0)) and y in (11, 12)
    phase = state.d.reshape(24, 36, 3, 3)
    step = i-1
    assert not phase[:, x].any() and not phase[:, x-step].any()
    # Only the interior neighbor contributes. The trace penalty is -90.
    # The two flux terms add 2 times its trace minus its next coefficient.
    neighbor = phase[y, x+step]
    face = Fraction(0)
    for k in range(3):
        trace, inner = map(rational, neighbor[k, [2-i, 1]])
        overlap = sum(c*moment(j, p) for p, c in enumerate(bernstein[k]))
        face += 162*overlap*(-88*trace-inner)  # 2 ell^2 / (h_cell^2/9)
    load = mechanical_load(state, x, y, i, j, Fraction(80_000_000_000, 3))
    rounded = mechanical_load(state, x, y, i, j, rational(G))
    return 1+face, load, 1+face-load, 1+face-rounded


def sampled_row(state, row, geometry, surface):
    """Replace the rational moments by the exported ASPECT cut quadrature.

    Keep the displacement correction fixed. Reconstruct the Q2 gradient
    on the uniform square, without accessing deal.II shape tables.
    """
    y, x, j, i = map(int, np.unravel_index(row, (24, 36, 3, 3)))
    _, _, _, position, xi, eta, ds, dr = geometry.T
    select = (np.floor((position+.375)*48) == x) & (geometry[:, 2] == y)
    assert sum(select) == 32
    X, Y = xi[select], eta[select]
    disp = state.u[:2*71*47].reshape(2, 47, 71)
    def q(t):
        return (1-t)*(1-2*t), 4*t*(1-t), t*(2*t-1)
    def dq(t):
        return 48*(4*t-3), 48*(4-8*t), 48*(4*t-1)
    def test(t):
        return (1-t)**2, 2*t*(1-t), t**2
    strain = np.full_like(X, state.shear/G, dtype=wide)
    for a in range(3):
        for b in range(3):
            u, v = disp[:, 2*y+b-1, 2*x+a-1]
            strain += u*(q(X)[a]*dq(Y)[b])+v*(dq(X)[a]*q(Y)[b])
    # Use binary64 for the exported weights, Bernstein products and
    # input calibration, extended precision for row accumulation.
    area = ds[select]*dr[select]
    weight = area*(test(X)[i]*test(Y)[j])
    density = wide(10000)/(wide(8/3)*.0625)
    mass = density*wide(1/48)**2/9
    factor = (10000/((8/3)*.0625))*2*G/85.e6**2
    load = np.sum(weight*wide(factor)*strain**2*G/2)
    elastic = wide(surface.numerator)/wide(surface.denominator)
    elastic = 1+(elastic-1)*(wide(1)/48/wide(1/48))**2
    return elastic-load/mass, float(np.sum(weight.astype(wide))/(wide(1)/48)**2*9-1)


def evaluate(root, solver, name, file, geometry):
    o = solver.o
    step = int(file.stem[4:])
    search = native_log(root/"logs"/name, step)
    pair = prior.read(file, o)
    state = pair.end.state
    fields = recover(solver, state)
    assert np.array_equal(pair.ties, [3635, 3822, 3953, 4140])
    delta_t = np.spacing(float(state.time))
    for i in pair.ties:
        surface, load, exact, rounded = exact_terms(state, i)
        measured = pair.end.rows[i]/o.mass[i]
        sampled, mass_error = sampled_row(state, i, geometry, surface)
        recovered = fields["phase"][i]/o.mass[i]
        def difference(value, ref):
            return float(rational(value)-ref)
        surface_error = difference(fields["surface"][i]/o.mass[i], surface)
        load_error = difference((fields["surface"][i]-fields["phase"][i])/o.mass[i], load)
        error = difference(recovered, exact)
        assert abs(error-surface_error+load_error) < 5.e-19
        assert abs(error) < 1.e-12 and abs(difference(measured, exact)) < 1.e-12
        yield dict(run=name, step=step, time=state.time, row=i, native=measured, recovered=recovered,
                   exact=float(exact), rounded_G=float(rounded), sampled=sampled,
                   mass_error=mass_error, sampled_error=sampled-measured, surface_error=surface_error,
                   load_error=load_error, native_error=difference(measured, exact),
                   recovered_error=error, ulp=delta_t, search_width=search["width"],
                   low=search["a"], high=search["b"], repeat=search["repeat"],
                   reissued=search["reissued"], reissued_margin=search["reissued_b"])


def compare(root):
    solver = full_plane(configuration("A"))
    records = []
    geometry = np.loadtxt(root/"A"/"geometry0.txt")
    for name in ["A", "D"]+sorted(p.name for p in root.glob("w399-*-*") if (p/"log.txt").exists()):
        for high in sorted((root/name).glob("high*.bin")):
            file = high.with_name(high.name.replace("high", "step"))
            if name in ("A", "D") and not np.array_equal(prior.read(file, solver.o).pending, [7, 28]):
                continue
            rows = list(evaluate(root, solver, name, file, geometry))
            print(name, "minima", *(float(min(r[k] for r in rows)) for k in ("native", "recovered", "exact")))
            records.extend(rows)
    prior.save(root/"checks/polynomial.csv", records)


if __name__ == "__main__":
    compare(Path(sys.argv[1]))
