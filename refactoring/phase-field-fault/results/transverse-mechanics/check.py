"""Drive the private ASPECT test and compare its raw output to exact sections."""
import argparse
import csv
from fractions import Fraction as F
from pathlib import Path
import subprocess

import numpy as np

from section import B, G, beta, cases, dt, initial_t, kappa, section, shape

mass = np.array([[2., 1.], [1., 2.]])/6
direction = np.array([-1., 1.])
slope = F(1, 50)
steps = (64, 256, 1024)


def loads():
    """A pair of exact sections specifies the fields at s = 0, 1 m."""
    local, mature = {}, {}
    for name, row in cases():
        if row["model"] == "L" and row["epsilon"]:
            local[name] = (row, row)
        elif row["model"] == "R" and (not row["epsilon"] or name == "held_1_R"):
            mature[name] = (row, row)
    reverse = section("L", "held", F(1), held_rate=F(-3, 10))
    assert reverse["V"] < 0
    local["reverse"] = (reverse, reverse)
    for tag, amplitude in perturbations():
        local[tag] = tuple(section("L", "held", F(1), held_rate=F(3, 20)+sign*amplitude)
                           for sign in (-1, 1))
        # Mature bulk gradients stay fixed while the vertex speeds vary.
        mature[tag] = tuple(dict(row, V=row["V"]+sign*amplitude)
                            for row, sign in zip(mature["held_zero_R"], (-1, 1)))
    return local, mature


def perturbations():
    yield "affine", slope
    for n in steps:
        yield f"plus_{n}", slope+F(1, n)
        yield f"minus_{n}", slope-F(1, n)


def run(probe, root, ranks, local, mature):
    path = root/f"r{ranks}"
    path.mkdir(parents=True)
    with (path/"loads.txt").open("w") as stream:
        for route, tests in (("L", local), ("M", mature)):
            for name, (left, right) in tests.items():
                g = [(left[k]+right[k])/2 for k in ("g1", "g2")]
                gradient_slope = (right["g1"]-left["g1"])/2
                # Use a bounded profile with m=1 for the storage-free test.
                # Mature χ is independent of the finite scale m here.
                m = 1/left["epsilon"] if route == "L" else 1
                a = [left["a1_n"], left["a2_n"]] if route == "L" else [0, 0]
                v = [left["V"], right["V"]] if route == "M" else [0, 0]
                print(route, name, *map(float, [m, *a, *g, gradient_slope, *v]), file=stream)
    with (path/"test.log").open("w") as log:
        subprocess.run(["mpirun", "-np", str(ranks), probe, "--test", "Transverse mechanics*"],
                       cwd=path, stdout=log, stderr=subprocess.STDOUT, check=True)
    return path


def records(path, ranks, kind, tests):
    """Restore the physical order (layer, arclength), never the MPI ordering."""
    bulk = kind in ("local", "mature")
    groups = {name: [] for name in tests}
    for rank in range(ranks if bulk else 1):
        file = path/(f"{kind}-{rank}.csv" if bulk else f"{kind}.csv")
        with file.open() as stream:
            for row in csv.DictReader(stream):
                name = row.pop("case")
                if bulk:
                    assert int(row["layer"]) % ranks == rank
                groups[name].append({k: float(v) for k, v in row.items()})
    for name, rows in groups.items():
        assert len(rows) == (4 if bulk else 2)
        rows.sort(key=lambda r: (r["layer"], r["s"]) if bulk else r["node"])
        groups[name] = np.rec.fromarrays(np.array([list(r.values()) for r in rows]).T, names=list(rows[0]))
    return groups


def values(pair, key):
    return np.array([float(row[key]) for row in pair])


def basis(s):
    return np.column_stack((1-s, s))


def check_samples(points, nodes, check):
    check("layer", points.layer, [0., 0., 1., 1.])
    check("arclength", points.s, np.tile(.5*(1+direction/np.sqrt(3)), 2))
    check("projected coordinate", points.xi, points.s)
    check("area", points.area, .5)
    check("node", nodes.node, [0., 1.])


def check_local(pair, p, nodes, check):
    check_samples(p, nodes, check)
    velocity = values(pair, "V")
    forces = values(pair, "f")
    # Derive mobility from the two primitive equations at fixed g_i, and
    # recover the free load from the exact solution. No sampled ASPECT weights.
    e = pair[0]["epsilon"]
    mobile = (1/(1+e), 3/(3+e))
    mobility = sum(mobile)/kappa
    check("line mass", np.column_stack((nodes.M0, nodes.M1)), mass)
    check("mobility", np.column_stack((nodes.K0, nodes.K1)), float(mobility)*mass)
    check("free moment", nodes.b, mass @ (velocity+float(mobility)*forces))
    check("line speed", nodes.V, velocity)
    check("line resistance", nodes.f, forces)
    check("line moment", nodes.MV, mass @ velocity)
    check("bulk moment", basis(p.s).T @ (p.area*p.q), mass @ velocity)

    # A common affine perturbation of both gradients at fixed history.
    speed_derivative = sum(mobile)/(1+beta*mobility)
    check("speed tangent", nodes.dV, float(speed_derivative)*direction)
    for i in range(2):
        layer = p[p.layer == i]
        N = basis(layer.s)
        j = i+1
        for field, key in (("f", "f"), ("q", f"q{j}"), ("t", f"t{j}"), ("a", f"a{j}_m"),
                           ("t_end", f"t{j}_end"), ("a_end", f"a{j}_end")):
            check(field, layer[field], N @ values(pair, key))
        dq = mobile[i]*(1-beta*speed_derivative/kappa)
        check("rate tangent", layer.dq, float(dq)*(2*layer.s-1))
        check("stress tangent", layer.dtau, float(kappa*(1-dq))*(2*layer.s-1))
        check("bulk endpoint", layer.Eb, layer.t_end**2/(2*float(G)))
        check("cohesive endpoint", layer.Ec, float(G*e/(2*(1+2*i)))*layer.a_end**2)

    # Affine fields and quadratic energies. Integrate products from the
    # exact section endpoints, using the analytic Q1 Gram matrix.
    def product(x, y):
        return values(pair, x) @ mass @ values(pair, y)

    work = float(dt)*(product("t1", "g1")+product("t2", "g2"))
    bulk = p.area @ p.Eb - float(initial_t**2/G)
    cohesive = p.area @ p.Ec - float(pair[0]["Ec_n"])
    friction = float(dt)*(forces @ mass @ velocity)
    check("paired work", p.area @ p.friction, nodes.work.sum())
    check("friction", nodes.work.sum(), friction)
    check("first law", bulk+cohesive+p.area @ (p.viscous+p.relaxation)+nodes.work.sum(), work)
    if pair[0] == pair[1]:
        for name, value in (("bulk", bulk), ("cohesive", cohesive), ("viscous", p.area @ p.viscous),
                            ("relaxation", p.area @ p.relaxation), ("external", work)):
            check(name, value, float(pair[0]["work" if name == "external" else name]))


def check_mature(pair, p, rows, check):
    check_samples(p, rows, check)
    speeds = values(pair, "V")
    gradient = np.array([float(pair[0][k]) for k in ("g1", "g2")])
    relaxed = float(B*initial_t)
    drive = relaxed+float(kappa)*gradient
    # Each layer contributes integral chi*N*(D - (kappa*chi+beta)*V).
    # All products are integrated analytically on the unit element.
    chi = np.array(shape, float)
    stiffness = float(beta+kappa*sum(c*c for c in shape))
    tangent = stiffness*mass
    expected = (chi @ drive)/2 - tangent @ speeds
    K = np.column_stack((rows.K0, rows.K1))
    check("physical residual", rows.R, expected)
    check("negative derivative", K, tangent)
    root = speeds + np.linalg.solve(K, rows.R)
    check("root at supplied gradients", root, (chi @ drive)/stiffness)
    if pair[0]["load"] == "held":
        check("held root", root, .24)
    layer = p.layer.astype(int)
    interpolated = basis(p.s) @ speeds
    check("profile", p.chi, chi[layer])
    check("speed", p.V, interpolated)
    check("resistance", p.f, float(beta)*interpolated)
    check("shear rate", p.q, chi[layer]*interpolated)
    check("slip stress", p.slip_stress, -float(kappa)*chi[layer]*interpolated)
    check("mechanical shear", p.t, drive[layer]-float(kappa)*chi[layer]*interpolated)

    # Forward momentum stress against g, then reverse against the same
    # speed. Virtual work of the full section row includes resistance.
    g = gradient[layer]
    check("slip power", -p.area @ (g*p.slip_stress), speeds @ (rows.R + K @ speeds - relaxed/2))
    check("paired power", p.area @ (p.t*p.q), speeds @ (rows.R + float(beta)*mass @ speeds))
    check("friction", p.area @ (p.f*p.q), float(beta)*speeds @ mass @ speeds)


def verify(path, ranks, local, mature, reference=None):
    samples = records(path, ranks, "local", local)
    nodes = records(path, ranks, "curve", local)
    points = records(path, ranks, "mature", mature)
    rows = records(path, ranks, "balance", mature)
    errors = {}

    def check(quantity, value, expected):
        actual, target = np.broadcast_arrays(value, expected)
        error = abs(actual-target)
        label = f"{route} {quantity}"
        errors[label] = max(errors.get(label, 0.), float(error.max()))
        if not np.all(error <= 1.e-12+1.e-11*abs(target)):
            raise AssertionError((ranks, name, label, actual, target, error))

    for name, pair in local.items():
        route = "L"
        check_local(pair, samples[name], nodes[name], check)
    for name, pair in mature.items():
        route = "M"
        check_mature(pair, points[name], rows[name], check)

    route = "FD"
    for n in steps:
        name = f"1/{n}"
        for group, field, tangent in ((samples, "q", samples["affine"].dq),
                                      (samples, "t", samples["affine"].dtau),
                                      (nodes, "V", nodes["affine"].dV),
                                      (rows, "R", rows["affine"].K0-rows["affine"].K1)):
            difference = (group[f"plus_{n}"][field]-group[f"minus_{n}"][field])*(n/2)
            check(f"{field} at {name}", difference, tangent)

    # Deliberately change one operation at a time. Each must violate its
    # original comparison budget, including when the correct row is zero.
    p = points["held_zero_R"]
    unweighted = basis(p.s).T @ (p.area*(p.t-p.f))
    v = nodes["affine"].V
    forced = local["jump_1_L"][0]
    wrong = {
        "unweighted row": (unweighted, rows["held_zero_R"].R),
        "lumped moment": (.5*v, nodes["affine"].MV),
        "wall work only": (float(dt*forced["t2"]*(forced["g1"]+forced["g2"])), float(forced["work"])),
    }
    for label, (bad, correct) in wrong.items():
        gap = abs(bad-correct)
        assert np.all(gap > 1.e-12+1.e-11*np.abs(correct))
        errors["negative "+label] = float(np.max(gap))

    result = (samples, nodes, points, rows)
    if reference:
        route = "MPI"
        for group, serial in zip(result, reference):
            for name, data in group.items():
                for key in data.dtype.names:
                    check("physical records", data[key], serial[name][key])
    return result, errors


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Verification needs Python assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--probe", type=Path, help="omit to recheck saved raw CSVs")
    args = parser.parse_args()
    local, mature = loads()
    reference = None
    for ranks in (1, 2):
        path = args.root/f"r{ranks}"
        if args.probe:
            run(args.probe.resolve(), args.root, ranks, local, mature)
        reference, errors = verify(path, ranks, local, mature, reference)
        print(f"{ranks} rank(s), {len(local)} local and {len(mature)} mature inputs")
        for name, value in errors.items():
            print(f"{name:32} {value:.9g}")
