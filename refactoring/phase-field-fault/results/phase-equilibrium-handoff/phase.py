"""Calibrate the Stage 9B DGQ2 solver and check the original physical rows in SI."""
from pathlib import Path
import sys
import numpy as np

results = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(results/"midpoint-history"))
from slip_control import Slab, obstacle, frozen
from equilibrium import Section, basis, compliance, slope, save, precision
from measure import traces, peak, energy
from newton import solve

ell = .0625
Gc = 10000.
G = precision(80.e9)/3
C = 85.e6
Kf = Gc/((8/3)*ell)
m = 2*G*Kf/C**2
target = precision("48.44761593e-6")
higher = precision("73.08197783e-6")


def maximum(values):
    return np.max(abs(values), initial=0.)


class Strain(Slab):
    """Use the Stage 9D shear moments and their derivative without its old material."""
    def __init__(self, section, space):
        self.s = section
        self.space = space
        self.xi, weights = np.polynomial.legendre.leggauss(section.order)
        self.w = weights/2
        self.N = basis((1+self.xi)/2)


class Profile(Section):
    def __init__(self, resolution, space="uniform", order=8, walls=4):
        """Resolution counts cells per ell, walls measures half-length in ell."""
        super().__init__(2*walls*resolution, ell, order, m)
        scale = walls/4
        self.nodes *= scale
        self.dx *= scale
        self.dz *= scale
        self.x *= scale
        self.control_x *= scale
        self.mass *= scale
        self.weights *= scale
        self.stiffness /= scale
        self.K /= scale
        self.Kf = Kf
        self.length = self.cells*self.dz
        self.strain = Strain(self, space)

    def surface_rows(self, D):
        """SIPG action in differences to avoid subtracting large nearly equal penalties."""
        values = traces(self, D)
        left, middle, right = values.T
        rows = 2*(values-values.mean(axis=1, keepdims=True))
        jump = right[:-1]-left[1:]
        flux = (right-middle)[:-1]+(middle-left)[1:]
        rows[:-1, 2] += 89*jump-flux
        rows[1:, 0] -= 89*jump-flux
        rows[:-1, 1] += jump
        rows[1:, 1] -= jump
        return self.Kf*(self.mass+2*ell**2/self.dz*rows.ravel())

    def evaluate(self, D, U, tangent=False):
        """Fixed slip. The zero-load problem permits a completely intact section."""
        d = self.P@D
        assert d.min() >= 0 and d.max() < 1
        H = compliance(d, m)
        p, inverse = self.strain.strain(H)
        J = self.weights@(H*p)
        T = G*U/J if U else precision(0.)
        t = T*p
        drive = slope(d, m)*t**2/(2*G)
        R = self.surface_rows(D)-self.N.T@(self.weights*drive)
        state = dict(D=D, U=U, t=T, stress=t, J=J, R=R, drive=drive, H=H, A=H*t/G)
        if tangent:
            local = self.strain.derivative(d, H, p, inverse)
            b = self.P.T@(self.weights*slope(d, m)*p**2)
            state["fixed"] = self.Kf*self.K-float(T*T/(2*G))*(self.fold.T@local@self.fold)
            state["coupling"] = np.asarray(b*T/np.sqrt(G*J) if U else 0*b, float)
        return state

    def original_rows(self, D, stress, resistance=0.):
        """Reintegrate the broken gradients and both fluxes on every cell and face."""
        x = (1+self.strain.xi)/2
        values = traces(self, D)
        gradients = np.column_stack((2*x-2, 2-4*x, 2*x)).astype(precision)/self.dz
        phase = values@self.strain.N.T
        drive = m*(1+3*phase)/(1-phase)**3*(np.reshape(stress, phase.shape)-resistance)**2/(2*G)
        bulk = (Kf-drive)@((self.strain.w*self.dz)[:, None]*self.strain.N)
        bulk += 2*Kf*ell**2*(values@gradients.T)@((self.strain.w*self.dz)[:, None]*gradients)
        jump = values[:-1, 2]-values[1:, 0]
        minus = np.array([0, -2, 2], precision)/self.dz
        plus = np.array([-2, 2, 0], precision)/self.dz
        average = (values[:-1]@minus+values[1:]@plus)/2
        common = 2*Kf*ell**2*(90*jump/self.dz-average)
        bulk[:-1, 2] += common
        bulk[1:, 0] -= common
        bulk[:-1] -= Kf*ell**2*jump[:, None]*minus
        bulk[1:] -= Kf*ell**2*jump[:, None]*plus
        return bulk.ravel()

    def advance(self, lower, U, guess):
        """Use the unmodified 9B active set and bordered solve. Verify before publication."""
        before = lower.copy()
        state, log = solve(self, U, lower, guess)
        assert np.array_equal(before, lower) and not lower.flags.writeable
        if state is None:
            raise ArithmeticError(log[-1])
        D = state["D"]
        rows = self.original_rows(D, state["stress"])
        check = obstacle(self, dict(D=D, R=rows), lower, np.ones_like(lower))
        assert max(check["wrong"], check["free"]) < 1.e-10 and check["kkt"] < 5.e-10, check
        assert D.max() < 1 and (D >= lower).all()
        assert maximum(rows-state["R"]) < 1.e-10
        assert abs(self.weights@state["A"]-U) < 1.e-16
        assert not state["A"][state["H"] == 0].any()
        frozen(D)
        # Use the polynomial peak and the actual one-step coefficient work below.
        del check["peak"], check["obstacle"]
        check.update(replay=maximum(rows-state["R"]), iterations=len(log)-1,
                     min_increment=np.min(D-lower), reaction_work=rows@(D-lower)[self.ids])
        return state, check


def energies(s, state):
    """Return full surface, SIPG face term, recoverable and bulk storage per area."""
    surface, face, jump, _, _ = energy(s, state["D"])
    H, A, stress = (state[field] for field in ("H", "A", "stress"))
    spring = s.weights@np.divide(G*A*A, 2*H, where=H>0, out=np.zeros_like(A))
    bulk = s.weights@(stress**2/(2*G))
    T = state["t"]
    variance = s.weights@((stress-T)**2/(2*G))
    assert abs(spring+variance-T*state["U"]/2) < 1.e-9
    assert abs(bulk+spring-T*(state["U"]+s.length*T/G)/2) < 1.e-9
    return dict(surface=surface, face=face, spring=spring, bulk=bulk, variance=variance, jump=jump)


def width(s, D, threshold=0.):
    """Outermost positive trace or crossing on the right, in mm. No intercell smoothing."""
    values = traces(s, D)
    for cell in np.flatnonzero(values.max(axis=1)>threshold)[::-1]:
        left, middle, right = values[cell]
        if right >= threshold:
            return 1000*ell*s.nodes[cell+1]
        a = left-2*middle+right
        b = middle-left
        y = np.clip(-b/a, 0., 1.) if a < 0 else precision(0.)
        if left+2*b*y+a*y*y <= threshold:
            continue
        lo, hi = y, precision(1.)
        for _ in range(55):
            y = (lo+hi)/2
            if left+2*b*y+a*y*y > threshold:
                lo = y
            else:
                hi = y
        return 1000*ell*(s.nodes[cell]+s.dx*lo)
    return 0.


def measures(s, state):
    D, H = state["D"], state["H"]
    integral = s.weights@H/G
    return dict(peak=peak(s, D)[0], T_MPa=state["t"]/1.e6, U_um=state["U"]*1.e6,
                support_mm=width(s, D), edge12_mm=width(s, D, 1.e-12),
                edge8_mm=width(s, D, 1.e-8), edge5_mm=width(s, D, 1.e-5),
                c_um_MPa=1.e12*(s.weights@(H/(1+H)))/G, upper_um_MPa=1.e12*integral,
                demand=7.e11*integral, **energies(s, state))


def initial(s, U, radius):
    """Positive iterate only. Scale to the intact threshold as in Stage 9B."""
    D = s.initial(float(U*C/Gc), radius)
    for _ in range(6):
        D *= s.evaluate(D, U)["t"]/C
    return D
