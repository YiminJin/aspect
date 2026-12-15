"""Stage 12C condensed elasticity, signed A and the two discrete station rules.

SI coordinates, time in seconds, traction in MPa and travel in micrometres.
One slip distance is one micrometre. Work is in J/m.
"""
from pathlib import Path
import sys
from dataclasses import dataclass
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse import csc_matrix

results = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(results/"nonuniform-normal-cuts"))
import independent
import reference as r

c = 1.e12*2*r.half_band*r.fraction/r.G
alpha = .0137*70
beta = .01*70
damping = 4.2031734e-6
scale = 2*np.exp(-.75/.0137)


def multiplier(t):
    return 8*np.minimum(t, .5-t)


def maximum(x):
    return np.max(np.abs(x))


def inverse(f, theta):
    """Invert signed A for fixed age. Differentiate the resulting velocity."""
    prefactor = scale*theta**(-beta/alpha)
    # Both the no-radiation and the pure radiation solutions bound |asinh|.
    x = np.sign(f)*np.minimum(abs(f)/alpha, np.arcsinh(abs(f)/damping/prefactor))
    for _ in range(32):
        v = prefactor*np.sinh(x)
        residual = alpha*x+damping*v-f
        k = np.hypot(v, prefactor)
        if maximum(residual)<1.e-12:
            slope = 1/(alpha/k+damping)
            return v, slope, -beta*(v/k)*slope/theta
        x -= residual/(alpha+damping*k)
    raise RuntimeError("Instantaneous radiation inversion")


def age(v, theta, dt):
    z = abs(v)*dt
    return theta*np.exp(-z) + dt*np.divide(-np.expm1(-z), z, where=z!=0, out=np.ones_like(z))


def midpoint(x, theta, h):
    """Midpoint at prescribed speed scale*sinh(x), including implicit age."""
    v = scale*np.sinh(x)
    dv = scale*np.cosh(x)
    mid = age(v, theta, h)
    z = h*abs(v)
    # v*d(theta_mid)/dv, including the absolute speed on both branches.
    change = (theta*(1-z)+h)*np.exp(-z)-mid
    center = scale*mid**(-beta/alpha)
    f = alpha*np.arcsinh(v/center)+damping*v
    df = (damping+(alpha+beta*change/mid)/np.hypot(v, center))*dv
    return f, v, df, dv


@dataclass(frozen=True)
class Parent:
    t: float
    f: np.ndarray
    theta: np.ndarray
    station: np.ndarray


@dataclass(frozen=True)
class Trial:
    end: Parent
    v: np.ndarray
    station_v: np.ndarray
    fmid: np.ndarray
    station_mid: np.ndarray
    cut_residual: float
    label_residual: float
    solves: int


class Model:
    """Eliminate all free displacement and pressure rows before friction."""

    def __init__(self, amplitude, own, n=16, q=4, panels=4):
        self.amplitude = amplitude
        self.own = own
        self.rule = "station" if own else "polynomial"
        ids, fixed, solve, band, xi, weight, shear = independent.elastic(n, q)
        self.x, index = np.unique(xi, return_inverse=True)
        index = index.reshape(xi.shape)
        self.size = len(self.x)
        self.ds = np.tile(r.gauss(q)[1]/n, 3*n//4)
        self.w = np.tile(r.gauss(4)[1]/n, n//8)
        self.labels, self.dl = independent.stations(8, panels)

        # Increment responses to one unit load and to each MPa of opposing
        # traction. Recover the actual engineering shear at all band points.
        rhs = np.zeros((len(fixed), 1+self.size))
        np.add.at(rhs[:, 0], ids[:, :18], independent.load(n, amplitude*1.e6).reshape(-1, 18))
        density = (shear*weight[:, None]).reshape(q, 4, 18).sum(axis=1)*r.fraction/r.G
        np.add.at(rhs, (ids[band, None, :18], index[:, :, None]+1), -1.e6*density)
        response = np.zeros_like(rhs)
        response[~fixed] = solve.solve(rhs[~fixed])
        self.stiffness = r.G*(rhs[:, 0]@response[:, 0])
        gradient = (shear@response[ids[band, :18]]).reshape(-1, 4, 1+self.size)
        gradient = gradient[np.argsort(index.ravel(), kind="stable")].reshape(self.size, -1, 1+self.size)
        self.local = r.fraction*1.e6*gradient
        # a = F(gamma - f/G) in increments, one f for the complete cut.
        diag = np.arange(self.size)
        self.local[diag, :, diag+1] -= r.fraction*1.e12/r.G
        summed = self.w@self.local
        self.L = summed[:, 0]
        self.S = -summed[:, 1:]
        self.DS = self.ds[:, None]*self.S
        np.testing.assert_allclose(self.DS, self.DS.T, atol=1.e-14, rtol=1.e-11)
        self.factor = cho_factor(self.DS)
        self.inverse = self.solve(np.eye(self.size))

        # P interpolates age. J independently evaluates the Gauss polynomial
        # by the product formula, including signed extrapolation weights.
        self.P = np.stack([np.interp(self.x, self.labels, e) for e in np.eye(len(self.labels))], axis=1)
        self.J = np.zeros((len(self.labels), self.size))
        for i, x in enumerate(self.labels):
            first = (int(n*x)-n//8)*q
            nodes = self.x[first:first+q]
            for k, u in enumerate(nodes):
                others = np.delete(nodes, k)
                self.J[i, first+k] = np.prod((x-others)/(u-others))
        for degree in range(q):
            np.testing.assert_allclose(self.J@(self.x**degree), self.labels**degree, atol=2.e-15)

    def solve(self, value):
        return cho_solve(self.factor, (value.T*self.ds).T)

    def initial(self):
        return Parent(0., np.zeros_like(self.x), r.incoming(self.labels), np.zeros_like(self.labels))

    def trial(self, parent, dt):
        """One complete proposal without writing through the parent arrays."""
        h = dt/2
        change = multiplier(parent.t+h)-multiplier(parent.t)
        cut_age = self.P@parent.theta
        elastic = self.solve(self.L*change)+parent.f
        x = np.arcsinh(inverse(elastic, cut_age+h)[0]/scale)
        for solves in range(64):
            f, v, df, dv = midpoint(x, cut_age, h)
            residual = self.S@(f-elastic)+h*v
            if maximum(residual)<1.e-11:
                break
            jac = self.S*df[None, :]+np.diag(h*dv)
            correction = np.linalg.solve(jac, residual)
            for halving in range(36):
                nx = x-correction*(.5**halving)
                if maximum(nx)<100:
                    nf, nv = midpoint(nx, cut_age, h)[:2]
                    if np.linalg.norm(self.S@(nf-elastic)+h*nv)<np.linalg.norm(residual):
                        x = nx
                        break
            else:
                raise RuntimeError("Cut Newton descent")
        else:
            raise RuntimeError("Cut Newton iteration bound")

        # The actual incremental predictor at the label is the degree-two
        # polynomial in x from the fixed-band strain increment. Only the
        # reconstructed old elastic parent differs between these two rules.
        previous = parent.station if self.own else self.J@parent.f
        rhs = c*previous + self.J@(c*(f-parent.f)+h*v)
        x = np.arcsinh(inverse(rhs/c, parent.theta+h)[0]/scale)
        for _ in range(128):
            fl, vl, dfl, dvl = midpoint(x, parent.theta, h)
            local = c*fl+h*vl-rhs
            if maximum(local)<1.e-11:
                break
            correction = local/(c*dfl+h*dvl)
            # Bound Newton's change of coordinate only, never the speed.
            x -= correction/np.maximum(1., abs(correction)/3)
        else:
            raise RuntimeError("Station Newton iteration bound")
        next_f = 2*f-parent.f
        state = Parent(parent.t+dt, next_f, age(vl, parent.theta, dt),
                       2*fl-previous if self.own else self.J@next_f)
        return Trial(state, v, vl, f, fl, maximum(residual), maximum(local), solves)


class ODE:
    """Semidiscrete equations with log age and optional station reaction.

    The station rule advances its total f_l, eliminating any numerical
    subtraction of two nearly equal reactions in the dynamic state.
    """

    def __init__(self, model):
        self.m = model
        self.n, self.l = model.size, len(model.labels)
        n, l = self.n, self.l
        self.initial = np.r_[np.zeros(n), np.log(model.initial().theta), np.zeros(l if model.own else 0)]
        # c d f_l/dt = J (c d f/dt + V) - V_l.
        self.feedback = model.J@(np.eye(n)/c-model.inverse)
        self.slope = 8.

    def unpack(self, y):
        n, l = self.n, self.l
        f = y[:n]
        theta = np.exp(y[n:n+l])
        fl = y[n+l:] if self.m.own else self.m.J@f
        return f, theta, fl

    def evaluate(self, t, y, derivative=False):
        m, n, l = self.m, self.n, self.l
        f, theta, fl = self.unpack(y)
        v, df, dtheta = inverse(f, m.P@theta)
        vl, dl, dltheta = inverse(fl, theta)
        if not derivative:
            force_rate = m.inverse@(self.slope*m.L-v)
            result = np.empty_like(y)
            result[:n] = force_rate
            result[n:n+l] = 1/theta-abs(vl)
            if m.own:
                result[n+l:] = m.J@(force_rate+v/c)-vl/c
            return result

        # Jacobian using logarithmic station ages.
        dv = np.zeros((n, len(y)))
        dv[:, :n] = np.diag(df)
        dv[:, n:n+l] = dtheta[:, None]*m.P*theta
        dvl = np.zeros((l, len(y)))
        k = np.arange(l)
        dvl[k, n+k] = dltheta*theta
        if m.own:
            dvl[k, n+l+k] = dl
        else:
            dvl[:, :n] = dl[:, None]*m.J
        jac = np.empty((len(y), len(y)))
        jac[:n] = -m.inverse@dv
        jac[n:n+l] = -np.sign(vl)[:, None]*dvl
        jac[n+k, n+k] -= 1/theta
        if m.own:
            jac[n+l:] = self.feedback@dv-dvl/c
        return csc_matrix(jac)

    def jacobian(self, t, y):
        return self.evaluate(t, y, True)
