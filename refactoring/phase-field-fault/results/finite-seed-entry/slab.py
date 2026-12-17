"""Quarter-slab restriction of the Stage 15F mixed and 16A DGQ2 operators."""
from pathlib import Path
import sys

import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import splu

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent/"first-finite-slip-damage"))
from driver_checks import surface_rows
from damage_reference import G, density, ell, magnitude, peak, surface, wide
from mixed import Axis, gram

seed = .20
radius = 1.25  # in ell


def columns(d, op):
    return d.reshape(op.ny, op.nx, 9).max(axis=(0, 2)) > 0


class Slab:
    """Reflect across both center lines. Operators and rows here are per quadrant."""
    def __init__(self, n, shift=0, width=6, height=4):
        self.op = self  # Stage 16 trace evaluator
        self.nx, self.ny = nx, ny = n*width+shift, n*height
        self.x, self.y = x, y = Axis(nx, width*ell, 8), Axis(ny, height*ell, 4)
        self.s, self.r = x.x, y.x
        self.ds, self.dr = x.w, y.w
        self.w = np.kron(y.w, x.w)
        self.ns = len(x.w)
        self.scale = density*x.h*y.h/9
        self.tol = 1.e-10*x.h/3
        self.N, self.L = surface(self)
        self.surface0 = np.full(self.L.shape[0], self.scale, wide)
        self.shape = (ny, nx, 3, 3)
        self.column_masks = np.broadcast_to(np.eye(nx, dtype=bool)[:, None, :, None, None],
                                            (nx,)+self.shape).reshape(nx, -1)
        allowed = np.ones(self.shape, bool)
        allowed[-1, :, -1, :] = allowed[:, -1, :, -1] = False
        self.allowed = allowed.ravel()
        self.mixed()
        self.core = self.obstacle()
        self.base = self.relax()
        self.initial = columns(self.base, self)
        self.edge = self.initial.sum()*x.h/ell
        self.reference = surface_rows(self, self.base)

    def mixed(self):
        # On the axes the tangential displacement is odd in the normal
        # coordinate and vice versa. Q1 pressure is odd across either axis.
        nodes = np.arange((2*self.ny+1)*(2*self.nx+1)).reshape(2*self.ny+1, -1)
        ux = nodes[1:-1, :-1].ravel()
        uy = nodes[:-1, 1:-1].ravel()
        self.nu = len(ux)+len(uy)

        def gradients(y):
            dx = sp.kron(y.u, self.x.d, format="csr")
            dy = sp.kron(y.d, self.x.u, format="csr")
            return dx[:, ux], dy[:, uy], sp.hstack([dy[:, ux], dx[:, uy]], format="csr")

        self.gamma = gradients(self.y)[2]
        axis = Axis(self.ny, self.ny*self.y.h, 8)
        dx, dy, shear = gradients(axis)
        weights = np.kron(axis.w, self.ds)
        cross = gram(shear, weights, shear)
        assert peak((cross-gram(self.gamma, self.w, self.gamma)).data) < 2.e-13
        div = sp.hstack([dx, dy], format="csr")
        pressure = np.arange((self.nx+1)*(self.ny+1)).reshape(self.ny+1, -1)[1:, 1:].ravel()
        basis = sp.kron(axis.p, self.x.p, format="csr")[:, pressure]
        self.C = -gram(basis, weights, div).tocsr()
        normal = 2*sp.block_diag([gram(dx, weights, dx), gram(dy, weights, dy)])
        self.K0 = (normal+cross-2/3*gram(div, weights, div)).tocsr()
        self.K = sp.bmat([[self.K0, self.C.T], [self.C, None]], format="csr")
        self.B = sp.hstack([self.gamma, sp.csr_matrix((len(self.w), self.C.shape[0]))], format="csr")
        assert peak(self.gamma.T@self.w) < 1.e-15

    def obstacle(self):
        s = (np.arange(self.nx)[:, None]+np.arange(3)/2)*self.x.h
        r = (np.arange(self.ny)[:, None]+np.arange(3)/2)*self.y.h
        radial = (r[:, None, :, None]**2+s[None, :, None, :]**2)/(radius*ell)**2
        return (seed*np.maximum(1-radial, 0.)**2).astype(wide).ravel()

    def relax(self):
        """Strictly convex zero-shear surface obstacle. No seed growth prescribed."""
        d = self.core.copy()
        for iteration in range(100):
            rows = surface_rows(self, d)
            free = self.allowed & ((d > self.core) | (rows < -self.tol/4))
            if peak(rows[free]) < self.tol/2:
                assert self.violation(d, self.core, rows) < self.tol
                d.setflags(write=False)
                return d
            while True:
                fixed = np.where(free, 0., self.core-d)
                block = self.L[free][:, free].tocsc()
                delta = splu(block).solve(np.asarray(-(rows+self.L@fixed)[free], float))
                proposed = self.core.copy()
                proposed[free] = d[free]+delta
                if np.all(proposed >= self.core):
                    d = proposed
                    break
                free[proposed < self.core] = False
        raise ArithmeticError("Seed preparation did not converge")

    def variation(self, d):
        return self.reference+self.L@(d-self.base)

    def violation(self, d, lower, rows):
        assert min(d-lower) >= 0 and max(d) < 1 and not d[~self.allowed].any()
        return max(peak(rows[d > lower]), -min(rows[self.allowed & (d == lower)]))

    def integral(self, values):
        return 2*self.dr@values.reshape(-1, self.ns)

    def local(self, displacement, d, shear, f):
        """Prescribed affine boundary strain shear/G plus mixed correction."""
        phi = self.N@d
        H = magnitude*phi*(1+phi)/(1-phi)**2
        Hp = magnitude*(1+3*phi)/(1-phi)**3
        F = H/(1+H)
        Z = shear/G+self.B@displacement
        tau = ((G*Z).reshape(-1, self.ns)-f).ravel()/(1+H)
        A = H*tau/G
        rd = self.variation(d)-self.N.T@(self.w*Hp*tau*tau/(2*G))
        rm = self.K@displacement-self.B.T@(self.w*A)
        return rm, rd, H, F, tau, A, Hp

    def tangent(self, F, tau, Hp, d, free, active):
        """Joint Jacobian in mixed corrections, d and mobile f/G."""
        repeat = sp.kron(np.ones((len(self.dr), 1)), sp.eye(self.ns), format="csr")[:, active]
        B = sp.hstack((self.B, -repeat), format="csr")
        extended = sp.block_diag((self.K, sp.csr_matrix((active.sum(),)*2)))
        block = extended-gram(B, np.asarray(self.w*F, float), B)
        if not free.any():
            return block.tocsc()
        N = self.N[:, free]
        phi = self.N@d
        Hpp = 6*magnitude*(1+phi)/(1-phi)**4
        cross = Hp*(1-F)*tau/G
        drive = (Hpp-2*Hp*Hp*(1-F))*(tau/G)**2/2
        off = -gram(B, np.asarray(self.w*cross, float), N)
        phase = self.L[free][:, free]/G-gram(N, np.asarray(self.w*drive, float), N)
        return sp.bmat([[block, off], [off.T, phase]], format="csc")


def save(path, rows):
    import csv
    with path.open("w") as stream:
        writer = csv.DictWriter(stream, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
