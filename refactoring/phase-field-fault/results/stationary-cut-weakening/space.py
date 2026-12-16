"""Conforming local refinement on a common Cartesian integration grid.

Use the 15A discrete forms, labels and strengthening time step. This file
constructs the subspaces and independently checks the locked operator.
"""
import csv
from collections import defaultdict
from pathlib import Path
import resource
import sys
import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse import block_diag, coo_matrix, diags, eye, kron
from scipy.sparse.linalg import splu

here = Path(__file__).resolve().parent
archive = here.parent/"stationary-cut-qualification"
sys.path.insert(0, str(archive))
from model import Square, ref, normals, mixed_problem, F, c, k, peak
from study import D, probes, run

center = abs(probes) <= .1


def masks(n):
    """Same parent count and longitudinal window as locked_edge_check.py."""
    band = ref.Band(n, 30)
    x, y = np.meshgrid((np.arange(n)+.5)/n, (np.arange(n)+.5)/n)
    s, r = abs((np.c_[x.ravel(), y.ravel()]-band.origin)@band.frame.T).T
    reach = sum(abs(band.frame[1]))/(2*n)
    central = s < .24-1.e-13
    edge = central & (abs(r-.0625) < reach-1.e-13)
    candidates = np.flatnonzero(central & (r+reach < .0625-1.e-13) & (y.ravel() < .5))
    pairs = candidates[np.argsort(abs(r[candidates]-.0625/3))[:edge.sum()//2]]
    interior = np.zeros_like(edge)
    interior[pairs] = True
    interior |= interior[::-1]
    assert interior.sum() == edge.sum() and np.array_equal(edge, edge[::-1])
    assert not np.any(edge & interior)
    return dict(coarse=np.zeros((n, n), bool), interior=interior.reshape(n, n),
                edge=edge.reshape(n, n), uniform=np.ones((n, n), bool))


def interpolate(n, degree, marked):
    """Fine nodal values from free nodal coefficients, including hanging traces.

    Mark all nodes touched by any unrefined parent as dependent except for
    its coarse nodes. Only the remaining new nodes have free nodal values.
    """
    m = degree*n
    stride = 2*m+1
    master = np.ones((stride, stride), bool)
    y, x = np.where(~marked)
    for i in range(2*degree+1):
        for j in range(2*degree+1):
            master[2*degree*y+i, 2*degree*x+j] = False
    master[::2, ::2] = True
    dofs = master.copy()
    if degree == 2:
        dofs[[0, -1], :] = dofs[:, [0, -1]] = False
    else:
        dofs[0, 0] = False
    index = np.full(master.shape, -1)
    index[dofs] = np.arange(dofs.sum())
    y, x = np.where(~master)
    rows = [np.flatnonzero(dofs)]
    cols = [index[dofs]]
    weights = [np.ones(dofs.sum())]

    def axes(coords):
        cell = np.minimum(coords//(2*degree), n-1)
        a = coords/(2*degree)-cell
        shape = ref.basis(a)[0] if degree == 2 else np.c_[1-a, a]
        return [(2*(cell*degree+i), shape[:, i]) for i in range(degree+1)]

    for iy, vy in axes(y):
        for ix, vx in axes(x):
            ids = index[iy, ix]
            use = (ids >= 0) & (vx*vy != 0)
            rows.append((y*stride+x)[use])
            cols.append(ids[use])
            weights.append((vx*vy)[use])
    P = coo_matrix((np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))),
                   shape=(stride**2, dofs.sum())).tocsr()
    # Independently sample the unrefined parents at all child nodes, including
    # hanging nodes. Test each wall and the lower-left pressure pin.
    field = (P@np.random.default_rng(548).normal(size=P.shape[1])).reshape(master.shape)
    assert not field[0, 0]
    if degree == 2:
        assert not field[[0, -1]].any() and not field[:, [0, -1]].any()
    y, x = np.where(~marked)
    blocks = np.lib.stride_tricks.sliding_window_view(field, (2*degree+1,)*2)[2*degree*y, 2*degree*x]
    t = np.linspace(0, 1, 2*degree+1)
    lagrange = np.polynomial.polynomial.polyvander(t, degree)
    values = lagrange@np.linalg.inv(lagrange[::2])
    np.testing.assert_allclose(blocks, values@blocks[:, ::2, ::2]@values.T, atol=2.e-14, rtol=0)
    return P


class Grid:
    def __init__(self, n, order):
        band = ref.Band(2*n, 30)
        self.n = n
        self.K0, self.load, ids, self.free = mixed_problem(band)
        self.s, self.ds = ref.panels(ref.events(band), order)
        self.ray, _, _, self.dr, self.grad, self.R = normals(band, ids, self.free, self.s)
        self.area = self.dr*self.ds[self.ray]
        assert min(self.area) > 0 and abs(self.area.sum()-.75*.125) < 1.e-13
        grad, R = normals(band, ids, self.free, probes)[-2:]
        self.sampling = F*(R@grad)


class Projected(Square):
    def __init__(self, grid, marked):
        self.s, self.ds, self.dr = grid.s, grid.ds, grid.dr
        v = interpolate(grid.n, 2, marked)
        p = interpolate(grid.n, 1, marked)
        P = block_diag((kron(v, eye(2)), p), format="csr")
        assert P[~grid.free].nnz == 0
        P = P[grid.free]
        self.K0 = (P.T@grid.K0@P).tocsc()
        self.K0.eliminate_zeros()
        self.l = P.T@grid.load
        self.strain = grid.grad@P
        self.B = F*(grid.R@self.strain)
        self.Bp = grid.sampling@P
        self.probes = probes
        self.grid = grid

    def locked(self):
        """Solve the transverse variance form, using intact residual corrections."""
        A = self.K0
        rhs = ref.beta(4*D)*self.l
        factor = splu(A)
        u = factor.solve(rhs)
        intact = (self.Bp@u)/c
        for iteration in range(25):
            gamma = self.strain@u
            fluctuation = gamma-(self.grid.R@gamma)[self.grid.ray]/.125
            correction = self.strain.T@(F*self.grid.area*fluctuation)
            residual = rhs+correction-A@u
            delta = factor.solve(residual)
            if peak(self.Bp@delta)/c < 1.e-10 and peak(residual) < 1.e-8:
                break
            u += delta
        else:
            raise ArithmeticError("Locked residual")
        # Check the original mixed equation including the sign, G and both measures.
        elastic = self.strain.T@(F*self.grid.area*gamma)
        reaction = k*(self.B.T@(self.ds*(self.B@u)/c))
        defect = A@u-elastic+reaction-rhs
        assert peak(defect) < 1.e-8 and peak(reaction) > 1.e-4
        assert peak(elastic-reaction-correction) < 1.e-10
        return intact, (self.Bp@u)/c, peak(defect), iteration+1

    def condense(self):
        """Build S and the passive response with one K factorization."""
        K = (self.K0-self.strain.T@diags(F*self.grid.area)@self.strain).tocsc()
        K.eliminate_zeros()
        factor = splu(K)
        self.unit = factor.solve(self.l)
        self.L, self.Lp = self.B@self.unit, self.Bp@self.unit
        col = k*self.B.T@diags(self.ds)
        self.S = c*np.eye(len(self.s))
        self.feedback = np.empty((len(probes), len(self.s)))
        for start in range(0, len(self.s), 32):
            j = slice(start, start+32)
            response = factor.solve(col[:, j].toarray())
            self.S[:, j] += self.B@response
            self.feedback[:, j] = self.Bp@response
        weighted = self.ds[:, None]*self.S
        assert peak(weighted-weighted.T) < 1.e-13
        self.cholesky = cho_factor(weighted)
        self.elastic = cho_solve(self.cholesky, self.ds*self.L)


def archived(n, name):
    with (archive/"data"/(name+".csv")).open() as f:
        return [r for r in csv.DictReader(f) if int(r["n"]) == n]


def memory():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024


def compare(folder, n, order, history):
    start = time.monotonic()
    grid = Grid(n, order)
    grid_time = time.monotonic()-start
    results = defaultdict(list)
    for name, mask in masks(n).items():
        key = dict(n=n, order=order, space=name)
        start = time.monotonic()
        m = Projected(grid, mask)
        intact, locked, residual, steps = m.locked()
        elapsed = time.monotonic()-start
        target = n if name == "coarse" else 2*n if name == "uniform" else None
        control = archived(target, "profiles") if target else []
        if control:
            for field, calculated in [("intact_MPa", intact), ("locked_MPa", locked)]:
                assert peak(np.array([float(r[field]) for r in control])-calculated) < 1.e-6
        results["locked"].append(dict(**key, marked=mask.sum(), rows=len(m.l), cuts=len(m.s),
                                      steps=steps, residual_um=residual, intact_MPa=intact[center].mean(),
                                      locked_MPa=locked[center].mean(), grid_s=grid_time, lock_s=elapsed, MiB=memory()))
        print(results["locked"][-1], flush=True)
        for x, a, b in zip(probes[center], intact[center], locked[center]):
            results["central"].append(dict(**key, s=x, intact_MPa=a, locked_MPa=b))
        if history:
            start = time.monotonic()
            m.condense()
            independent = (m.Lp-m.feedback@m.elastic)*ref.beta(4*D)/c
            assert peak(independent-locked) < 1.e-8
            setup = time.monotonic()-start
            data = defaultdict(list)
            run(m, np.arange(1, 417)*D/32, key, data)
            row = data["runs"][0]
            if control:
                reference = next(r for r in archived(target, "runs") if r["order"] == "4" and r["clock"] == "32")
                assert abs(row["work"]-float(reference["work"])) < 1.e-6
                for field in ("slip_um", "age_s"):
                    assert max(abs(float(a[field])-b[field]) for a,b in zip(control, data["probes"])) < 1.e-6
            results["history"].append(dict(**key, work=row["work"], slip_um=row["max_slip_um"],
                                           age_s=row["min_age_s"], defect_um=row["residual_um"],
                                           condensed_MPa=peak(independent-locked), setup_s=setup,
                                           solve_s=row["solve_s"], MiB=memory()))
            results["passive"].extend(r for r in data["probes"] if abs(r["s"]) <= .1)
        for table, rows in results.items():
            ref.table(folder/f"{table}.csv", rows)
        del m


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir()
    compare(out, int(sys.argv[2]), int(sys.argv[3]), "--history" in sys.argv)
