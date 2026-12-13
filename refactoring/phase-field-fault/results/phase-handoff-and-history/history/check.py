"""Discrete checks of Z = A/F, native history and stored energy on an 8 by 4 box."""
import argparse
import csv
from pathlib import Path
import subprocess

import numpy as np

width = .25
scale = 1.e-5
modulus = 1.e6
m = 2*modulus*26.6666666667 / ((8/3)*width*1000**2)
columns = "x y before after source projected local donor delta offplane lower upper strain xy energy stress signed absolute"


def fraction(d):
    return m*d*(1+d) / (m*d*(1+d) + (1-d)**2)


def run(sdk, name, motion, order, ranks):
    case = sdk/"native"/name
    case.mkdir(parents=True)
    inlet = scale*fraction(.2)
    deck = case/"case.prm"
    deck.write_text(f"""include $ASPECT_SOURCE_DIR/benchmarks/growing_fault/nodal_friction/base.prm
set Additional shared libraries = {sdk}/pilot/libnodal_pilot.release.so
set Output directory = {case}/output
set End time = .01
set Maximum time step = .01
set Maximum first time step = .01
subsection Nodal pilot
  set Translation velocity = {motion*width/.005}
  set Slip amplitude = 0
  set Write projection samples = true
  set Initial conjugate = 2500,2500,2500,2500
end
subsection Material model
  subsection Phase field fault
    set Dashpot impedance = 30000
    set Cell quadrature order = {order}
    subsection Inflow cohesive strain
      set Function expression = -{inlet};{inlet};{inlet/2}
    end
  end
end
subsection Initial composition model
  subsection Function
    set Function expression = 0;0;1.25;.2
  end
end
subsection Boundary composition model
  subsection Function
    set Function expression = 0;0;1.25;.2
  end
end
subsection Boundary velocity model
  subsection Function
    set Function expression = {motion*width/.005};0
  end
end
""")
    with (case/"log").open("w") as log:
        subprocess.run(["mpirun", "-np", str(ranks), sdk/"probe/aspect-release", deck],
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    return case


def dg_change(c, inlet, motion):
    """Exact Q2 mass inverse times upwind weak form, one SSPRK3 substep."""
    def update(a):
        upwind = np.r_[inlet, a[:-1, 2]]
        dc = a @ np.array([[-7., -2., 0.], [10., 0., -1.], [-3., 2., -2.]]).T
        return a + motion*(dc + upwind[:, None]*[9., -9., 3.])

    return (2/3)*(update(.75*c + .25*update(update(c))) - c)


def p3(x):
    return (5*x**3-3*x)/2


def read(case, kind, ranks, baseline):
    rows, owners = [], []
    for rank in range(ranks):
        file = case/"output"/f"{kind}-{rank}.txt"
        if baseline:
            assert file.read_bytes() == (baseline/file.relative_to(case.parent)).read_bytes(), file
        data = np.loadtxt(file)
        rows.append(data)
        owners.extend([rank]*len(data))
    points = np.rec.fromarrays(np.vstack(rows).T, names=columns.split())
    return points, np.array(owners)


def crossing(points, owners, low, high):
    # Select physical coordinates across the vertical partition, independently
    # of the cell ids, local quadrature order and the ordering of the ranks.
    y = width*(1+np.polynomial.legendre.leggauss(6)[0][0])/2
    index, = np.flatnonzero((abs(points.x-1-y)<1.e-13) & (abs(points.y-y)<1.e-13))
    donor = (points.x < 1) & (points.x > 1-width) & (points.y < width)
    assert np.sum(donor) == 36 and np.all(owners[donor] != owners[index])
    xi = 2*y/width-1
    local, carried = p3(xi), p3(xi-2*.08+2)
    value = points.strain[index]/(scale*fraction(.2))
    expected = 2+carried
    assert low < expected < high
    wrong = np.array([2+local, 2+local+carried, expected+2])
    np.testing.assert_allclose(value, 2.507335820582, atol=1.e-12, rtol=0.)
    # Even limiting the mistaken full value to the sampled range must fail.
    assert np.all(abs(value-np.clip(wrong, low, high)) > .1)
    print("departure, receiver x and y (m)", points.x[index]-.08*width, points.x[index], y,
          "ranks", owners[donor][0], owners[index])
    print("normalized strain, bounds, wrong values, clipped", value, low, high, wrong, np.clip(wrong, low, high))


def check(case, kind, motion, order, ranks, baseline):
    a, owners = read(case, kind, ranks, baseline)
    gauss = (1+np.polynomial.legendre.leggauss(order)[0])/2
    axes = [width*(np.arange(n)[:, None]+gauss).ravel() for n in [8, 4]]
    np.testing.assert_allclose(np.sort(a.x), np.repeat(axes[0], 4*order), atol=1.e-14, rtol=0.)
    np.testing.assert_allclose(np.sort(a.y), np.repeat(axes[1], 8*order), atol=1.e-14, rtol=0.)
    i = (a.x/width).astype(int)
    u = a.x/width-i
    departure = a.x-width*motion
    exterior = departure < 0
    shape = np.array([(1-u)**2, 2*u*(1-u), u**2]).T

    def sample(c):
        return (shape*c[i]).sum(axis=1)

    # P3 is orthogonal to Q2. The linear ramp projects exactly even
    # with Gauss(2) sampling of the RHS, since x times Q2 is cubic.
    cubic = kind == "cubic"
    if cubic:
        c = np.full((8, 3), 2.)
        local = p3(2*u-1)
        donor = np.where(exterior, 0., p3(2*((u-motion) % 1)-1))
        before = after = np.full_like(u, .2)
    else:
        c = width*(np.arange(8)[:, None]+[0., .5, 1.])-1
        c[4] = 0.
        local = donor = np.zeros_like(u)
        before = np.where(i == 4, 0., .2)
        after = np.array([.2, 0., 1.e-12, .25, .2, 1-1.e-9, 1., .15])[i]

    z = sample(c)+local
    change = sample(dg_change(c, 2., motion))
    xy = sample(dg_change(np.zeros_like(c), .5, motion))
    # Work in units of the strain scale. The source conjugate a/C is
    # Z/(1+C). Exterior points supply zero remainder and no shear inventory.
    source = z*fraction(before)
    damaged = z[before > 0]
    low, high = damaged.min(), max(damaged.max(), 2. if motion else -np.inf)
    lower, upper = np.array([low, high])*(1-fraction(.2))
    unlimited = (z + change + donor-local)*fraction(after)
    inverse = np.divide((1-after)**2, m*after*(1+after), out=np.zeros_like(u), where=after>0)
    strain = unlimited.copy()
    active = (inverse > 0) & ((strain*inverse < lower) | (strain*inverse > upper))
    strain[active] = np.clip(strain[active]*inverse[active], lower, upper)/inverse[active]
    energy = modulus/2*(scale*strain)**2*inverse
    expected = dict(before=before, after=after, source=scale*source, projected=scale*sample(c),
                    local=scale*local, donor=scale*donor, delta=scale*change, offplane=scale*xy,
                    lower=scale*lower, upper=scale*upper, strain=scale*strain, xy=0., energy=energy,
                    stress=1.25, signed=np.where(exterior, 0., 1.e-4*(departure-1)),
                    absolute=np.where(exterior, 0., 1.e-4*(2+departure)))
    errors = {}
    for name, ref in expected.items():
        error = abs(a[name]-ref)
        errors[name] = error.max()
        tolerance = 3.e-14 if name in ("stress", "before", "after") else 2.e-17
        if np.any(error > tolerance):
            j = error.argmax()
            raise AssertionError((case, kind, name, a.x[j], a.y[j], a[name][j], np.broadcast_to(ref,u.shape)[j]))
    print(case.name, kind, "limited beyond roundoff", np.count_nonzero(abs(strain-unlimited)>1.e-12), "maximum errors",
          " ".join(f"{name}={err:.4g}" for name, err in errors.items()))
    if cubic and motion == 0:
        assert np.array_equal(a.strain, a.source)
        assert np.all(a.delta == 0) and np.array_equal(a.donor, a.local)
    if cubic and motion and ranks == 2:
        crossing(a, owners, low, high)
    if not cubic and motion and order == 6:
        assert active.any() and np.max(abs(xy)) > .2
        # Dropping the inlet would clip valid strain on the far rank.
        needs_inlet = (i == 7) & (strain*inverse > damaged.max()*(1-fraction(.2)))
        assert needs_inlet.any()
        assert np.all(a.strain[i == 1] == 0.) and np.all(a.energy[i == 1] == 0.)
        for col in (2, 5):
            np.testing.assert_allclose(a.energy[i == col], energy[i == col], atol=0., rtol=2.e-11)
        assert np.all(a.energy[i == 6] == 0.) and np.all(a.strain[i == 6] > 0.)
        print("needs inlet", needs_inlet.sum(), "ignored xy", np.max(abs(a.offplane)),
              "limiter correction", np.max(abs(strain-unlimited))*scale)


def ledger(case, order, ranks):
    """Reintegrate the ordinary pilot's outgoing leg, excluding both probe calls."""
    folder = case/"output"
    def read_points(pattern, components):
        rows = {}
        for rank in range(ranks):
            with (folder/pattern.format(rank)).open() as stream:
                for r in csv.DictReader(stream):
                    rows[r["cell"], int(r["q"])] = [float(r[c]) for c in components.split()]
        assert len(rows) == 32*order**2
        return np.array([rows[k] for k in sorted(rows)]).reshape(32, order**2, -1)

    points = "points-0001-r{}.csv"
    x, y, w, d = read_points(points, "x y weight phi").transpose(2, 0, 1)
    np.testing.assert_allclose(d, .2, atol=1.e-14, rtol=0.)
    stress = read_points("projection-1-{}.csv", "xx yy xy zz")
    final = read_points(points, "tauxx tauyy tauxy tauzz")
    a = read_points("returned-1-{}.csv", "returned_a")[:, :, 0]
    strain = read_points(points, "Axx Ayy Axy Azz")

    # Orthonormal Legendre basis on the reference square. Exact Q2 mass
    # even for the under-sampled RHS. Preserve the first sample as offset.
    def basis(coord):
        xi = 2*((coord/width) % 1)-1
        return np.polynomial.legendre.legvander(xi, 2)*np.sqrt([1., 3., 5.])
    shape = (basis(x)[:, :, :, None]*basis(y)[:, :, None, :]).reshape(32, order**2, 9)
    origin = stress[:, :1]
    coeff = shape.transpose(0, 2, 1) @ ((stress-origin)*w[:, :, None]/width**2)
    projected = origin + shape @ coeff

    def squared(tensor):
        return tensor**2 @ [1., 1., 2., 1.]

    inverse = (1-.2)**2/(m*.2*1.2)
    projection = np.sum(w*(squared(projected)-squared(stress)))/(4*modulus)
    bulk = np.sum(w*squared(final))/(4*modulus)
    cohesive = np.sum(w*squared(strain))*modulus*inverse
    # Uniform phase has zero fracture change analytically. Its discrete
    # subtraction at 16 J/m sets the roundoff floor of the outgoing ledger.
    outgoing = np.sum(w*((squared(final)-squared(projected))/(4*modulus)
                         + modulus*inverse*(squared(strain)-a*a/2)))
    with (folder/"balance-0001.csv").open() as stream:
        row, = csv.DictReader(stream)
    for key, ref in (("bulk", bulk), ("cohesive", cohesive), ("projection_energy", projection),
                     ("outgoing_transport_energy", outgoing)):
        defect = abs(float(row[key])-ref)
        print(case.name, key, ref, "J/m, error", defect)
        assert defect < (2.e-13 if key == "outgoing_transport_energy" else 1.e-18)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("sdk", type=Path)
    parser.add_argument("--baseline", type=Path, help="original native directory")
    parser.add_argument("--read", action="store_true", help="check existing runs")
    args = parser.parse_args()
    sdk = args.sdk.resolve()
    for name, motion, order, ranks in (("cross", .08, 6, 2), ("still", 0., 6, 1),
                                        ("sparse", .08, 2, 2), ("serial", .08, 6, 1)):
        case = sdk/"native"/name if args.read else run(sdk, name, motion, order, ranks)
        ledger(case, order, ranks)
        for kind in (["cubic", "ramp"] if order == 6 else ["ramp"]):
            check(case, kind, motion, order, ranks, args.baseline)
