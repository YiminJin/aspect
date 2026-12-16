"""Independent square in micrometres, MPa and seconds. No FE exports used."""
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent/"inclined-cut-equilibrium"))
import reduced as ref
from reduced import F, k, c, age, midpoint, inverse, beta, scale, peak

# The supplied stationary_refinement.py mixed_problem, kept here because
# the external script runs its entire study on import.
def mixed_problem(band):
    """Q2 pair followed by Q1. The independent variables are µm and 1e6*p/G."""
    n = band.n
    nodes = ref.nodes(band)
    nv = 2*len(nodes)
    total = nv + (n+1)**2
    cells = np.arange(n*n)
    y, x = divmod(cells, n)
    q2 = ref.indices(band, cells)
    q1 = nv + (x + y*(n+1))[:, None] + [0, 1, n+1, n+2]
    ids = np.c_[2*q2, 2*q2+1, q1]
    free = np.ones(total, bool)
    free[:nv] = np.all((nodes > 0) & (nodes < 1), axis=1).repeat(2)
    free[nv] = False  # pressure at the origin
    assert free.sum() == 2*(2*n-1)**2 + (n+1)**2 - 1
    element = np.zeros((22, 22))
    load = np.zeros(total)
    origins = np.c_[x, y]/n
    t, normal = band.frame
    g, weights = ref.gauss(8)
    values, derivs = ref.basis(g)
    for i, a in enumerate(g):
        for j, b in enumerate(g):
            w = weights[i]*weights[j]/n**2
            v = np.kron(values[j], values[i])
            dx = n*np.kron(values[j], derivs[i])
            dy = n*np.kron(derivs[j], values[i])
            ex = np.r_[dx, np.zeros(9)]
            ey = np.r_[np.zeros(9), dy]
            shear, div = np.r_[dy, dx], ex+ey
            p = np.kron([1-b, b], [1-a, a])
            element[:18, :18] += w*(2*np.outer(ex, ex) + 2*np.outer(ey, ey)
                                      + np.outer(shear, shear) - 2*np.outer(div, div)/3)
            element[18:, :18] -= w*np.outer(p, div)
            offset = origins + np.array([a, b])/n - band.origin
            s, r = offset@t, offset@normal
            force = r*np.exp(-.5*((r/.08)**2+(s/.24)**2))
            np.add.at(load, ids[:, :18], ref.k*w*force[:, None]*np.kron(t, v))
    element[:18, 18:] = element[18:, :18].T
    row, col = ids.repeat(22, axis=1), np.tile(ids, (1, 22))
    K = coo_matrix((np.tile(element.ravel(), len(cells)), (row.ravel(), col.ravel())),
                   shape=(total, total)).tocsc()
    return K[free][:, free], load[free], ids[:, :18], free


def normals(band, ids, free, positions):
    ray, cell, xy, dr = ref.normal(band, positions, 4)
    rows = np.arange(len(ray))
    grad = coo_matrix((ref.gamma(band, cell, xy).ravel(), (rows.repeat(18), ids[cell].ravel())),
                      shape=(len(ray), len(free))).tocsr()[:, free]
    integral = coo_matrix((dr, (ray, rows)), shape=(len(positions), len(ray))).tocsr()
    np.testing.assert_allclose(integral@np.ones(len(ray)), .125, atol=1.e-14, rtol=0)
    return ray, cell, xy, dr, grad, integral


class Square(ref.System):
    def __init__(self, n, order, probes=(), fields=False):
        self.band = ref.Band(n, 30)
        self.K0, self.l, self.ids, self.free = mixed_problem(self.band)
        self.s, self.ds = ref.panels(ref.events(self.band), order)
        assert abs(sum(self.ds)-.75) < 1.e-13
        (self.ray, self.cell, self.xy, self.dr, self.strain,
         self.integral) = normals(self.band, self.ids, self.free, self.s)
        self.B = F*(self.integral@self.strain)
        self.shear = self.strain.T@diags(F*self.dr*self.ds[self.ray])@self.strain
        self.K = (self.K0-self.shear).tocsc()
        self.factor = splu(self.K)
        self.unit = self.factor.solve(self.l)
        self.L = self.B@self.unit
        self.column = k*self.B.T@diags(self.ds)

        # Bp samples the actual bulk field. Its rows never contribute
        # columns to the elastic equations or weights to the work.
        self.probes = np.array(probes)
        if len(probes):
            grad, integral = normals(self.band, self.ids, self.free, self.probes)[-2:]
            self.Bp = F*(integral@grad)
            self.Lp = self.Bp@self.unit
        self.feedback = np.empty((len(probes), len(self.s)))
        self.S = c*np.eye(len(self.s))
        if fields:
            self.response = np.empty((len(self.l), len(self.s)))
        for start in range(0, len(self.s), 32):
            block = slice(start, start+32)
            response = self.factor.solve(self.column[:, block].toarray())
            self.S[:, block] += self.B@response
            if fields:
                self.response[:, block] = response
            if len(probes):
                self.feedback[:, block] = self.Bp@response
        weighted = self.ds[:, None]*self.S
        assert peak(weighted-weighted.T) < 1.e-14
        self.cholesky = cho_factor(weighted)
        self.elastic = cho_solve(self.cholesky, self.ds*self.L)

    def advance(self, parent, end):
        """Same condensed Newton equation as 13B. Avoid factoring a dense
        tangent at every step by iterating the diagonally scaled correction.
        Always test the original residual, also after inexact corrections.
        """
        h = (end-parent.t)/2
        assert h > 0 and end <= ref.knots[ref.knots > parent.t][0]+1.e-16
        change = beta(parent.t+h)-beta(parent.t)
        guess = parent.traction+self.elastic*change
        f, v, error = solve(guess, parent, h, self.L*change, self.S)
        delta = 2*h*v
        child = ref.State(end, 2*f-parent.traction, age(v, parent.theta, 2*h), parent.slip+delta,
                          parent.travel+abs(delta), parent.work+self.ds@(delta*f), parent.offset)
        return ref.Return(child, v, f, error)

    def passive(self, parent, active, trial):
        """Given the active return, solve c*(fp-fp_old)+h*Vp = Bp*z."""
        h = (trial.end.t-active.t)/2
        rhs = self.Lp*(beta(active.t+h)-beta(active.t))-self.feedback@(trial.f-active.traction)
        f, v, error = solve(parent.traction+rhs/c, parent, h, rhs, None)
        delta = 2*h*v
        child = ref.State(trial.end.t, 2*f-parent.traction, age(v, parent.theta, 2*h),
                          parent.slip+delta, parent.travel+abs(delta), parent.work+delta*f, None)
        return ref.Return(child, v, f, error)


def solve(guess, parent, h, rhs, matrix):
    x = np.arcsinh(inverse(guess, parent.theta+h)[0]/scale)

    def evaluate(argument):
        f, v, df, dv = midpoint(argument, parent.theta, h)
        change = f-parent.traction
        residual = (c*change if matrix is None else matrix@change)+h*v-rhs
        return f, v, df, dv, residual

    values = evaluate(x)
    for _ in range(70):
        f, v, df, dv, residual = values
        error = peak(residual)
        if error < 1.e-11:
            return f, v, error
        diagonal = c+h*dv/df
        force = residual/diagonal
        if matrix is not None:
            for _ in range(32):
                defect = residual-(matrix@force+h*(dv/df)*force)
                if peak(defect) < 1.e-6*error:
                    break
                force += defect/diagonal
            else:
                raise ArithmeticError("Tangent iteration")
        direction = force/df
        for j in range(30):
            test = x-direction*2.**(-j)
            if peak(test) < 100:
                values = evaluate(test)
                if np.linalg.norm(values[-1]) < np.linalg.norm(residual):
                    x = test
                    break
        else:
            raise ArithmeticError("Descent")
    raise ArithmeticError("Section balance")
