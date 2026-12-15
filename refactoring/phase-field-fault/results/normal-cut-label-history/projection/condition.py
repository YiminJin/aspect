"""Independently assemble the N=16 continuity projection and inspect saved parents.

Pass an absent directory for new CSV outputs. By default both archived parents
are used. Optional --runs points at the Stage 12B candidate run directory to
include all thirteen states. Times and coordinates are SI.
"""
import argparse
import csv
from fractions import Fraction
import gzip
import hashlib
from io import BytesIO
from pathlib import Path

import numpy as np
from scipy import linalg

archive = Path(__file__).resolve().parents[2] / "normal-cut-signed-work"
n = 16
velocity_points = (2*n+1)*(n+1)
pressure_points = (n+1)*(n//2+1)


def rows(degree):
    """Number tensor product nodes in physical coordinates, x fastest."""
    i, j = np.meshgrid(np.arange(n), np.arange(n//2))
    x, y = np.meshgrid(np.arange(degree+1), np.arange(degree+1))
    return ((j.reshape(-1,1)*degree + y.ravel()) * (degree*n+1)
            + i.reshape(-1,1)*degree + x.ravel())


u = rows(2)
vel = np.c_[u, velocity_points+u]
pres = rows(1)
wall = np.ones((n+1,2*n+1),dtype=bool)
wall[1:-1,1:-1] = False
free = ~np.tile(wall.ravel(),2)


def basis(order):
    x, weights = np.polynomial.legendre.leggauss(order)
    t = (x+1)/2
    return (weights/2, np.c_[1-t,t], np.c_[2*t*t-3*t+1,4*t*(1-t),2*t*t-t],
            np.c_[4*t-3,4-8*t,4*t-1])


def shapes(qx, qy):
    wx, px, X, dX = basis(qx)
    wy, py, Y, dY = basis(qy)
    dx, dy = n*np.kron(Y,dX), n*np.kron(dY,X)
    return np.kron(wy,wx)/n**2, np.kron(py,px), dx, dy


def assemble():
    # T and L are the 1-D Q1 test integrals against Q2 values and
    # reference derivatives, each multiplied by six.
    T = np.array([[1,2,0],[0,2,1]])
    L = np.array([[-5,4,1],[-1,-4,5]])
    mixed = -np.c_[np.kron(T,L),np.kron(L,T)]
    weights, Q, dx, dy = shapes(5,5)
    np.testing.assert_allclose(-Q.T @ (weights[:,None]*np.c_[dx,dy]),
                               mixed/(36*n), atol=1.e-16, rtol=0.)
    ex = np.c_[dx, np.zeros_like(dx)]
    ey = np.c_[np.zeros_like(dy),dy]
    shear = np.c_[dy,dx]
    # Full symmetric-gradient metric, independent of phase and stress.
    product = lambda shape: shape.T @ (weights[:,None]*shape)
    metric = 2*product(ex) + 2*product(ey) + product(shear)
    K = np.zeros((len(free),len(free)))
    numerator = np.zeros((pressure_points,len(free)),dtype=np.int64)
    for v,p in zip(vel,pres):
        K[np.ix_(v,v)] += metric
        numerator[np.ix_(p,v)] += mixed
    assert np.all(numerator[:,free].sum(axis=0)==0)
    return K[np.ix_(free,free)], numerator


def pressure_rhs(numerator,z):
    """Exactly integrate the binary64 Q2 field, round each finished row once."""
    numbers = [Fraction.from_float(float(v)) for v in z]
    return np.array([float(sum(int(row[k])*numbers[k] for k in np.flatnonzero(row))/(36*n))
                     for row in numerator])


def unsigned_scale(z, order):
    weights, Q, dx, dy = shapes(order,4)
    absolute = np.abs(z[vel]) @ np.abs(np.c_[dx,dy]).T
    scale = np.zeros(pressure_points)
    np.add.at(scale,pres,absolute @ (weights[:,None]*Q))
    return np.linalg.norm(scale)


def state(row,runs):
    """Load and hash every part of the final accepted state before reading z."""
    name = row["case"]
    recorded = archive / (name+".txt.gz")
    if recorded.exists():
        data = gzip.decompress(recorded.read_bytes())
        order = 4
    elif runs:
        data = None
    else:
        return
    if runs:
        case = runs/name
        log = (case/"run.log").read_text(errors="replace").rsplit("*** Timestep ",1)[1]
        assert "restore_continuity" in log and "Midpoint iteration" not in log
        assert "residual polishes 3" in log
        assert float(log.split("final condensed free residual ")[1].split(",")[0]) == float(row["relative"])
        history = np.loadtxt(case/"accepted.txt",ndmin=2)
        step, t, dt = history[-1,:3]
        assert t==float(row["last_accepted"]) and t+dt==float(row["failed_time"])
        parts = sorted(case.glob(f"*-{int(step)}-*.txt"))
        saved = b"".join(("# "+p.name+"\n").encode()+p.read_bytes() for p in parts)
        if data is not None:
            assert saved==data
        data = saved
        order = int((case/"case.txt").read_text().split()[2])
    assert hashlib.sha256(data).hexdigest()==row["state_sha256"]
    records = [np.loadtxt(BytesIO(part.split(b"\n",1)[1]),ndmin=2)
               for part in data.split(b"# ") if part.startswith(b"fields-")]
    values = np.vstack(records)
    index = np.argsort(values[:,0]+n*values[:,1])
    np.testing.assert_array_equal(values[index,0]+n*values[index,1],np.arange(len(vel)))
    z = np.zeros(len(free))
    p = np.zeros(pressure_points)
    z[vel] = values[index,2:20]
    p[pres] = values[index,20:24]
    np.testing.assert_array_equal(z[vel],values[index,2:20])
    np.testing.assert_array_equal(p[pres],values[index,20:24])
    assert np.all(z[~free]==0)
    # Unique zero in each recovered pressure field verifies the physical datum.
    np.testing.assert_array_equal(np.flatnonzero(p==0),[0])
    return z, order


def conditioning(K,D):
    S = D @ linalg.solve(K,D.T,assume_a="pos")
    eig = linalg.eigvalsh(S)
    assert abs(eig[0]) < 1.e-15 and eig[1]>0
    rows = []
    for gauge, index in (("corner",0),("center",pressure_points//2),("orthogonal",None)):
        # Orthogonal columns span the coefficient-space complement of constants.
        if index is None:
            P = linalg.null_space(np.ones((1,pressure_points)))
        else:
            P = np.delete(np.eye(pressure_points),index,axis=1)
        projected = P.T @ D
        M = np.block([[K,projected.T],[projected,np.zeros((len(projected),len(projected)))]])
        singular = np.abs(linalg.eigvalsh(M))
        schur = linalg.eigvalsh(P.T @ S @ P)
        rows.append(dict(gauge=gauge,min_sigma=singular.min(),max_sigma=singular.max(),
                         kappa=singular.max()/singular.min(),schur_min=schur[0],
                         schur_max=schur[-1],schur_kappa=schur[-1]/schur[0]))
    return rows


def flux_test(K,numerator):
    """An incompatible trace can be hidden by omitting one continuity row."""
    x = np.tile(np.linspace(0,1,2*n+1),n+1)
    z = np.r_[1.e-6*x,np.zeros_like(x)]
    D = numerator/(36*n)
    pinned = D[1:,free]
    schur_map = linalg.solve(K,pinned.T,assume_a="pos")
    z[free] -= schur_map @ linalg.solve(pinned @ schur_map,D[1:]@z,assume_a="pos")
    residual = pressure_rhs(numerator,z)
    np.testing.assert_allclose(residual[0],-5.e-7,rtol=1.e-10,atol=0.)
    assert np.linalg.norm(residual[1:])<1.e-17
    return dict(free_m2=np.linalg.norm(residual[1:]),gauge_m2=residual[0],
                all_m2=np.linalg.norm(residual),scale_m2=unsigned_scale(z,4))


def write(out, name, records):
    with (out/(name+".csv")).open("w") as stream:
        writer = csv.DictWriter(stream,fieldnames=records[0].keys(),lineterminator="\n")
        writer.writeheader()
        for record in records:
            writer.writerow({key:format(v,".12g") if isinstance(v,float) else v for key,v in record.items()})


def main(out,runs):
    out.mkdir()
    K, numerator = assemble()
    write(out,"conditioning",conditioning(K,numerator[:,free]/(36*n)))
    write(out,"incompatible",[flux_test(K,numerator)])
    with (archive/"projection.csv").open() as source:
        failed = list(csv.DictReader(source))
    parents = []
    for row in failed:
        data = state(row,runs)
        if data is None:
            continue
        z, order = data
        full, scale, relative = map(float,(row["residual_m2"],row["scale_m2"],row["relative"]))
        terms = unsigned_scale(z,order)
        assert abs(terms/scale-1)<6.e-6
        exact = pressure_rhs(numerator,z)
        assert np.linalg.norm(exact)<64*np.finfo(float).eps*terms
        assert full<64*np.finfo(float).eps*scale and relative>8.e-13
        # Log precision is six significant digits. Bound each factor above
        # with 5.1e-6 relative slack. The missing datum can only reduce scale.
        parents.append(dict(case=row["case"],q=order,all_logged_m2=full,unsigned_m2=terms,
                            all_over_unsigned=full/terms,linear_relative=relative,
                            free_norm_upper_m2=full*1.000006,
                            linear_error_upper=full*relative*1.000012,
                            exact_full_m2=np.linalg.norm(exact),exact_free_m2=np.linalg.norm(exact[1:]),
                            exact_gauge_m2=exact[0]))
    assert len(parents)==(13 if runs else 2)
    write(out,"parents",parents)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--runs",type=Path)
    args = parser.parse_args()
    main(args.out,args.runs)
