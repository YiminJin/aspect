"""Normal columns in SI. No dependency on the ASPECT build or reference solver."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.integrate import cumulative_trapezoid, quad
from scipy.interpolate import PchipInterpolator
from scipy.linalg import solve_banded

G = 3.204e10
length = 400.
cohesion = 1.e6
fracture_energy = 1.e5
threshold_energy = cohesion**2 / (2 * G)
m_czm = 2 * fracture_energy / (np.pi * length * threshold_energy)
peak = .9
activation = .01


def compliance(damage, m=m_czm, shape=1.):
    return m * damage * (1 + shape * damage) / (1 - damage)**2


def profile_integrand(angle, height):
    """CZM first integral with both turning points cancelled analytically."""
    d = height * np.cos(angle)**2
    # (2-d)(1-d)^2 - C(1+d) = (height-d) P(d)
    c = (2-height) * (1-height)**2 / (1+height)
    polynomial = 5 + c - 4*(d + height) + d*d + d*height + height**2
    return 2 * length * (1-d) / np.sqrt(polynomial)


def profile_integral(height, cutoff=0.):
    limit = np.arccos(np.sqrt(cutoff / height))

    def integrand(angle):
        return compliance(height * np.cos(angle)**2) * profile_integrand(angle, height)

    return 2 * quad(integrand, 0., limit, epsrel=2.e-13)[0]


@lru_cache
def stationary_profile():
    angle = np.linspace(0, np.pi/2, 32769)
    position = cumulative_trapezoid(profile_integrand(angle, peak), angle, initial=0)
    return PchipInterpolator(position, peak*np.cos(angle)**2, extrapolate=False)


@lru_cache
def table():
    """August log I versus logit of peak, with the original 100 x 1000 sampling."""
    logit = np.linspace(np.log(.01/.99), np.log(.99/.01), 100)
    heights = 1 / (1 + np.exp(-logit[:, None]))
    angles = np.linspace(0, np.pi/2, 1000)
    integrand = compliance(heights * np.cos(angles)**2) * profile_integrand(angles, heights)
    return logit, np.log(2 * np.trapezoid(integrand, angles, axis=1))


def lookup(core):
    c = np.clip(core, activation, .99)
    return np.exp(np.interp(np.log(c/(1-c)), *table()))


def obstacle(damage, spacing, anisotropy=1.e6):
    """P1 obstacle, unit reaction, zero exterior flux, square background cells."""
    stiffness = anisotropy * 2 * spacing
    diagonal = np.full(len(damage), 2 * (stiffness + spacing/3))
    diagonal[[0, -1]] *= .5
    coupling = spacing/6 - stiffness
    # Start with all nodes held. Negative reactions release contacts.
    held = np.ones(len(damage), dtype=bool)
    for iteration in range(len(damage)):
        upper = np.where(held[:-1], 0., coupling)
        lower = np.where(held[1:], 0., coupling)
        matrix = np.array([np.r_[0., upper], np.where(held, 1., diagonal), np.r_[lower, 0.]])
        field = solve_banded((1, 1), matrix, np.where(held, damage, 0.))
        reaction = field * diagonal
        reaction[1:] += coupling * field[:-1]
        reaction[:-1] += coupling * field[1:]
        release = held & (reaction < -1.e-7)
        if not release.any():
            assert np.min(field - damage) > -1.e-8
            assert np.max(np.abs(reaction[~held])) < 1.e-6
            assert np.max(np.abs(field[held] - damage[held])) < 1.e-8
            # Enforce reflection symmetry for the even load. Otherwise
            # roundoff in the obstacle solve seeds a second perturbation.
            assert np.max(abs(field-field[::-1])) < 1.e-8
            return (field+field[::-1])/2
        held[release] = False
    raise ArithmeticError("obstacle contacts did not settle")


@dataclass
class Column:
    name: str
    position: np.ndarray       # m
    width: np.ndarray          # quadrature length in m
    density: np.ndarray        # chi in 1/m
    stiffness: np.ndarray      # Pa/m
    gamma: np.ndarray = None   # Fei crack density in 1/m
    g: np.ndarray = None

    @property
    def weights(self):
        return self.width * self.density


def columns(n, offset, extent=10, anisotropy=1.e6):
    """n spacings per 2L. Compare collocated profiles on the same fixed strip."""
    h = 2 * length / n
    total = extent*n
    z = (np.arange(-total, total+1-int(2*offset)) + offset) * h
    d = np.nan_to_num(stationary_profile()(np.abs(z)))
    core = obstacle(d, h, anisotropy)
    active = d > activation
    H = compliance(d[active])
    I = H.sum()*h
    local_I = lookup(core[active])
    width = np.full_like(H, h)
    yield Column("free", z[active], width, H/I, np.zeros_like(H))
    yield Column("exact", z[active], width, H/I, np.full_like(H, G/I))
    yield Column("obstacle", z[active], width, H/local_I, G/local_I)
    yield Column("shared", np.zeros(1), np.array([2*extent*2*length]),
                 np.array([1/(2*extent*2*length)]), np.array([G/I]))

    # Cross-control with exactly the same damage samples and active
    # support as the CZM stack. Compute the gradient from its first integral.
    gradient_squared = d[active]*(2-d[active]) - peak*(2-peak)*H/compliance(peak)
    gamma = 3*(d[active]+gradient_squared)/(8*length)
    yield fei_column("Fei-CZM", z[active], width, d[active], gamma)

    # Unit AT1 profile. At the cusp use the common trace of |d'|².
    inside = np.abs(z) < 2*length
    d = (1 - np.abs(z[inside])/(2*length))**2
    gamma = 3*d/(4*length)
    yield fei_column("Fei", z[inside], np.full_like(d, h), d, gamma)


def fei_column(name, position, width, d, gamma):
    m = 3 * fracture_energy / (8 * length * threshold_energy)
    g = (1-d)**2 / ((1-d)**2 + m*d*(1 + 20*d))
    return Column(name, position, width, (1-g)*gamma, G*g*gamma, gamma, g)
