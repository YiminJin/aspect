"""Stage 16 M in a fixed frame, with the station equations eliminated locally."""
from dataclasses import dataclass

import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import splu

from slab import G, columns, ell, magnitude, peak, wide

a, b, eta, Dc = .0137, .0156, 4203173.4, 1.e-6


def age(initial, V, h):
    z = abs(V)*h/Dc
    return initial*np.exp(-z)+h*np.divide(-np.expm1(-z), z, out=np.ones_like(z), where=z != 0)


def scale(theta):
    return 2.e-6*np.exp(-(.75+b*np.log(theta))/a)


def resistance(N, V, theta):
    return N*a*np.arcsinh(V/scale(theta))+eta*V


def balance(N, initial, h, c, drive):
    """Solve h V + c R(V,theta(h)) = drive in asinh coordinates. SI."""
    C, target = np.asarray(c, float), np.asarray(abs(drive), float)
    star = scale(initial+h)
    upper = np.arcsinh((target/(h+eta*C))/star)
    lower = np.zeros_like(upper)
    x = np.minimum(upper, np.divide(target, C*N*a, out=upper.copy(), where=C != 0))
    for iteration in range(50):
        v = star*np.sinh(x)
        theta = age(initial, v, h)
        z = h*v/Dc
        dlog = ((initial*(1-z)+h)*np.exp(-z)-theta)/theta
        slope = eta+N*(a+b*dlog)/np.hypot(v, scale(theta))
        f = resistance(N, v, theta)
        residual = h*v+C*f-target
        done = abs(residual) <= 2.e-14*target
        if np.all(done):
            if min(slope) <= 0:
                raise ArithmeticError("Nonmonotone inverse")
            return np.sign(drive)*v, np.sign(drive)*f, slope
        lower = np.where(residual < 0, x, lower)
        upper = np.where(residual > 0, x, upper)
        trial = x-residual/((h+C*slope)*np.hypot(star, v))
        safe = (trial >= lower) & (trial <= upper)
        x = np.where(done, x, np.where(safe, trial, (lower+upper)/2))
    raise ArithmeticError(("Station inversion", peak(residual), peak(target)))


@dataclass
class State:
    time: float
    shear: float
    u: np.ndarray
    d: np.ndarray
    f: np.ndarray
    V: np.ndarray
    theta: np.ndarray
    slip: np.ndarray
    travel: np.ndarray
    local: np.ndarray
    birth: np.ndarray

    @staticmethod
    def initial(o):
        on = np.repeat(o.initial, 8)
        zero = np.zeros(o.ns, wide)
        return State(0., 0., np.zeros(o.K.shape[0]), o.base, zero, zero, on.astype(float),
                     zero, zero, np.zeros(len(o.w), wide), np.where(on, 0., np.inf))


class System:
    def __init__(self, o, N):
        self.o, self.N = o, N*1.e6
        self.corrections = self.calls = 0
        self.interpolation = sp.kron(np.ones((len(o.dr), 1)), sp.eye(o.ns), format="csr")

    def evaluate(self, parent, u, d, shear, h, prescribed):
        o = self.o
        phi = o.N@d
        H = magnitude*phi*(1+phi)/(1-phi)**2
        Hp = magnitude*(1+3*phi)/(1-phi)**3
        F = H/(1+H)
        Z = shear/G+o.B@u
        c = o.integral(F)/G
        active = c > 0
        inventory = o.integral(F*Z)
        initial = np.where(parent.theta > 0, parent.theta, 1.)
        if h:
            V, f, slope = balance(self.N, initial, h, c, inventory-parent.slip)
            denominator = G*(c+h/slope)
        else:
            assert not prescribed[~active].any()
            f = np.divide(inventory-prescribed, c, out=np.zeros_like(c), where=active)
            V = None
            denominator = G*c
        tau = ((G*Z).reshape(-1, o.ns)-f).ravel()/(1+H)
        A = H*tau/G
        rm = o.K@u-o.B.T@(o.w*A)
        rd = o.variation(d)-o.N.T@(o.w*Hp*tau*tau/(2*G))
        return rm, rd, f, V, (phi, F, tau, Hp, denominator)

    def correction(self, rm, rd, data, free):
        """Eliminate only the station reactions. The rank terms use half strips."""
        o = self.o
        self.corrections += 1
        phi, F, tau, Hp, denominator = data
        cells = ((F > 0).reshape(o.ny, 4, o.nx, 8).any(axis=(1, 3)) |
                 free.reshape(o.ny, o.nx, 9).any(axis=2))
        use = np.broadcast_to(cells[:, None, :, None], (o.ny, 4, o.nx, 8)).ravel()
        B = o.B[use]
        P = o.N[use][:, free]
        w = o.w[use]
        phi, F, tau, Hp = (np.asarray(v[use], float) for v in (phi, F, tau, Hp))
        cross = Hp*(1-F)*tau/G
        Hpp = float(magnitude)*6*(1+phi)/(1-phi)**4
        drive = (Hpp-2*Hp*Hp*(1-F))*(tau/G)**2/2
        active = np.repeat(cells.any(axis=0), 8)
        average = self.interpolation[use][:, active].T
        flux = B.multiply((w*F)[:, None])
        coupling = P.multiply((w*cross)[:, None])
        Q = average@sp.hstack((flux, coupling), format="csr")
        assert min(denominator[active]) > 0
        reaction = 2/np.asarray(o.ds[active]*denominator[active], float)
        bulk = o.K-B.T@flux
        off = -B.T@coupling
        phase = o.L[free][:, free]/G-P.T@P.multiply((w*drive)[:, None])
        matrix = sp.bmat([[bulk, off], [off.T, phase]], format="csc")
        matrix += Q.T@Q.multiply(reaction[:, None])
        # Equilibrate the columns, especially when station capacity first rises.
        scale = np.maximum(1., abs(matrix.diagonal()))
        matrix.data /= np.repeat(scale, np.diff(matrix.indptr))
        rhs = -np.r_[rm, rd[free]/G].astype(float)
        factor = splu(matrix, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=.001)
        delta = factor.solve(rhs)
        delta += factor.solve(rhs-matrix@delta)
        delta /= scale
        return delta[:len(rm)], delta[len(rm):]

    def stage(self, parent, previous, shear, h, prescribed, permitted):
        o = self.o
        self.calls += 1
        allowed = o.allowed & np.broadcast_to(permitted[None, :, None, None], o.shape).ravel()
        lower = previous.d
        d, u = lower.copy(), previous.u.copy()
        if not h:
            # Predict the change of capacity along with the doubled slip.
            # Holding midpoint capacity can double tau on a new section.
            d += previous.d-parent.d
            u += previous.u-parent.u
        for iteration in range(60):
            rm, rd, f, V, data = self.evaluate(parent, u, d, shear, h, prescribed)
            free = allowed & ((d > lower) | (rd < -o.tol*.5))
            if peak(rm) < 2.e-18 and peak(rd[free]) < o.tol:
                return u, d, f, V, rd
            # A very stiff compatibility term can give several nearly
            # parallel search columns. Pivot one violated row at a time
            # there. Never remove these rows from the convergence test.
            stiff = (data[-1].reshape(-1, 8).max(axis=1) < np.sqrt(np.finfo(float).eps)*ell)
            for col in np.flatnonzero(stiff & free.reshape(o.shape).any(axis=(0, 2, 3))):
                index = np.flatnonzero(free & o.column_masks[col])
                moving = index[d[index] > lower[index]]
                waiting = index[d[index] == lower[index]]
                if waiting.size:
                    free[waiting] = False
                    if peak(rd[moving]) < o.tol:
                        free[waiting[np.argmin(rd[waiting])]] = True
            while True:
                fixed = np.where(free, d, lower)
                if np.any(d != fixed):
                    rm, rd, _, _, data = self.evaluate(parent, u, fixed, shear, h, prescribed)
                du, change = self.correction(rm, rd, data, free)
                new = lower.copy()
                new[free] = d[free]+change
                crossing = new < lower
                if not crossing.any():
                    break
                free[crossing] = False
            if max(new) >= 1:
                raise ArithmeticError(("Singular phase", max(new)))
            u, d = u+du, new
        raise ArithmeticError(("Newton", shear, h, peak(rm), peak(rd[free]), np.argmax(abs(rd)*free)))

    def trial(self, parent, time, shear, release=None):
        """Both trial inventories start at parent. Zero age encodes no clock."""
        o = self.o
        h = .5*(time-parent.time)
        permit = columns(parent.d, o)
        if release is not None:
            permit = permit | release
        u, d, f, V, rm = self.stage(parent, parent, .5*(parent.shear+shear), h, None, permit)
        initial = np.where(parent.theta > 0, parent.theta, 1.)
        on = np.repeat(columns(d, o), 8)
        birth = np.where(on & (parent.theta == 0), parent.time, parent.birth)
        assert not V[~on].any()

        def state(elapsed, S, u, d, f, theta, speed, local):
            return State(parent.time+elapsed, S, u, d, f, speed, theta, parent.slip+elapsed*V,
                         parent.travel+elapsed*abs(V), local, birth)

        old_A = o.local(parent.u, parent.d, parent.shear, parent.f)[5]
        mid_S = .5*(parent.shear+shear)
        A = o.local(u, d, mid_S, f)[5]
        mid = state(h, mid_S, u, d, f, np.where(on, age(initial, V, h), 0.),
                    V, parent.local+abs(A-old_A))
        u, d, f, _, re = self.stage(parent, mid, shear, 0., parent.slip+2*h*V, columns(d, o))
        theta = age(initial, V, 2*h)
        speed = balance(self.N, theta, 0., np.ones_like(f), f)[0]
        Ae = o.local(u, d, shear, f)[5]
        end = state(2*h, shear, u, d, f, np.where(on, theta, 0.), speed, mid.local+abs(Ae-A))
        return mid, end, rm, re
