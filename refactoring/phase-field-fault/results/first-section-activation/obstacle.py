"""Stage 9B DGQ2, with normalized amplitude and an independent traction loss."""
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "entry-and-state"))
import branch
from equilibrium import Section, precision
from experiments import cohesion

G, Gc, ell = 80.e9/3, 1.e4, .0625
Kf = 3*Gc/(8*ell)
m = 2*G*Kf/(1.e6*cohesion)**2
unit = Gc/cohesion  # micrometres


def limit(x):
    return np.where(abs(x) < np.pi/np.sqrt(3),
                    2*(1+np.cos(np.sqrt(3)*x))/(np.pi*np.sqrt(3)), 0.)


@dataclass(frozen=True)
class Phase:
    D: np.ndarray    # physical Bernstein coefficients on the reflected half
    y: np.ndarray    # normalized coefficients, also used for prediction
    p: float
    surface: float   # J/m²
    rows: dict


def defects(residual, gap):
    """Both traces, excluding just the two prescribed walls."""
    free = gap > 0
    bound = ~free
    bound[[0, -1]] = False
    return (float(np.max(abs(residual[free]), initial=0.)),
            float(np.min(residual[bound], initial=np.inf)))


class Obstacle:
    def __init__(self, cells, order=8):
        self.mesh = s = Section(cells, ell, order, m)
        self.dx_weights = s.weights/ell
        self.zero = np.zeros(s.count, dtype=precision)
        self.zero.setflags(write=False)

    def intact(self, T):
        """Least original directional row divided by Kf times test mass."""
        s = self.mesh
        drive = (cohesion-T)*(cohesion+T)/cohesion**2
        return float(np.min((s.N.T@(s.weights*drive)/s.mass)[1:-1]))

    def system(self, u, y, p, tangent=False):
        """Unreplaced scaled rows. Fold symmetry only in the Jacobian and solve."""
        s = self.mesh
        Y = s.P@y
        d = u*Y
        rho = 1-u*p
        volume = 2*p-u*p*p-rho*rho*Y*(6-3*d+d*d)/(1-d)**3
        r = (s.stiffness@y[s.ids])/ell + s.N.T@(self.dx_weights*volume)
        moment = self.dx_weights@(Y*(1+d)/(1-d)**2)
        constraint = .75*rho*moment-1
        if not tangent:
            return r, constraint

        curvature = self.dx_weights*6*rho**2*(1+d)/(1-d)**4
        block = s.K/ell-s.P.T@sparse.diags(curvature.astype(float))@s.P
        slope = np.asarray(s.P.T@(self.dx_weights*rho*(1+3*d)/(1-d)**3), float)
        matrix = sparse.bmat([[block, sparse.csr_matrix(2*slope[:, None])],
                              [sparse.csr_matrix(.75*slope[None, :]),
                               sparse.csr_matrix([[-.75*u*float(moment)]])]], format="csc")
        return r, constraint, matrix

    def solve(self, u, lower, guess=None):
        """u=0 means the one-sided limit test only. The virgin state bypasses this."""
        assert not lower.flags.writeable and u >= 0
        assert u > 0 or not lower.any()
        s = self.mesh
        floor = lower/u if u else self.zero
        if guess is None:
            y, p = limit(s.control_x).astype(precision), 2*np.sqrt(3)/np.pi
        else:
            y, p = guess.y, guess.p
        y = np.maximum(y, floor)
        for iteration in range(30):
            assert y[0] == 0 and u*y.max() < 1 and 1-u*p > 0
            r, q, matrix = self.system(u, y, p, True)
            gap = (y-floor)[s.ids]
            free_error, reaction = defects(r/(s.dx/3), gap)
            if max(free_error, -reaction) < 2.e-10 and abs(q) < 2.e-14:
                # At prescribed rows carry the exact original value through scaling.
                D = np.where(y == floor, lower, u*y)
                assert np.all(D >= lower)
                D.setflags(write=False)
                y.setflags(write=False)
                diagnostics = dict(iterations=iteration, free_scaled=free_error,
                                   min_bound_scaled=reaction, normalization=float(abs(q)))
                return self.physical(u, D, lower, y, p, diagnostics)

            rows = s.fold.T@r
            free = y-rows*s.dx/8 > floor
            free[0] = False
            vary = np.r_[free, True]
            delta = np.r_[np.where(free, 0., floor-y), 0.].astype(float)
            rhs = -np.r_[rows, q].astype(float)-matrix@delta
            delta[vary] = spsolve(matrix[vary][:, vary], rhs[vary], permc_spec="NATURAL")
            # Project a Newton iterate only. Re-test the full equations before return.
            y = np.maximum(floor, y+delta[:-1])
            y[~free] = floor[~free]
            p += delta[-1]
        raise ArithmeticError((s.cells, u, iteration, np.argmax(abs(r)), free_error, reaction, q))

    def physical(self, u, D, lower, y, p, diagnostics):
        """Original SI rows before folding, including the intact-point drive."""
        s = self.mesh
        full = D[s.ids]
        d = s.P@D
        tau = (1-precision(u)*p)*cohesion*1.e6
        grad = s.stiffness@full
        surface = Kf*(s.mass@full + .5*(full@grad))
        drive = s.N.T@(s.weights*m*(1+3*d)/(1-d)**3*tau*tau/(2*G))
        raw = Kf*(s.mass+grad)-drive
        gap = (D-lower)[s.ids]
        free, bound = defects(raw, gap)
        projection = gap-np.clip(gap-raw/(Kf*s.mass), 0., 1-lower[s.ids])
        projected = float(np.max(abs(projection[1:-1])))
        assert max(free, -bound) < 1.e-10 and projected < 5.e-10
        diagnostics.update(free_J_m2=free, min_bound_J_m2=bound, projection=projected,
                           phase_work_J_m2=float(raw@gap))
        return Phase(D, y, float(p), float(surface), diagnostics)
