"""Physical windows on the prespecified plane. All integration weights use metres."""
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import BarycentricInterpolator

from native import Case, ell, peak, State, reconstruct


def bernstein_integrals(axis, count, left, right):
    """Exact integrals on clipped cells and a second rule at three mapped Gauss points."""
    h = axis.h
    edges = np.arange(count)
    a, b = (np.clip(x*ell/h-edges, 0., 1.) for x in (left, right))

    def primitive(t):
        return np.c_[t-t**2+t**3/3, t**2-2*t**3/3, t**3/3]

    nodes, weights = leggauss(3)
    t = a[:, None]+.5*(b-a)[:, None]*(1+nodes)
    basis = np.stack(((1-t)**2, 2*t*(1-t), t*t), axis=2)
    check = .5*h*(b-a)[:, None]*np.einsum("ijk,j->ik", basis, weights)
    exact = h*(primitive(b)-primitive(a))
    assert peak(exact-check) < 1.e-16
    return exact, check


def station_average(s, left, right):
    """Mean of the continuous piecewise linear observer on an exact subinterval."""
    cuts = np.r_[left, s[(left < s) & (s < right)], right]
    assert s[0] < left < right < s[-1]
    width = np.diff(cuts)
    weights = np.zeros_like(s)
    for x in (cuts[:-1], cuts[1:]):
        j = np.searchsorted(s, x)
        w = (x-s[j-1])/(s[j]-s[j-1])
        np.add.at(weights, j, .5*width*w)
        np.add.at(weights, j-1, .5*width*(1-w))
    # Independent integration with split Gauss panels, used for each observed travel.
    nodes, coefficients = leggauss(3)
    points = (cuts[:-1, None]+.5*width[:, None]*(1+nodes)).ravel()
    test = np.outer(.5*width, coefficients).ravel()
    return weights/(right-left), points, test/(right-left)


def cell_average(o, left, right):
    """Alternative sampling using each cell's eight-point interpolant, also on cut cells."""
    z, w = leggauss(8)
    nodes = .5*(1+z)
    basis = BarycentricInterpolator(nodes, np.eye(8), rng=0)
    weights = np.zeros((o.nx, 8))
    for i in range(o.nx):
        a, b = np.clip(np.array([left, right])/o.x.h-i, 0., 1.)
        if b > a:
            weights[i] = o.x.h*.5*(b-a)*w@basis(a+(b-a)*nodes)
    assert abs(weights.sum()-(right-left)) < 1.e-15
    return weights.ravel()/(right-left)


class Strip:
    """2 to 2.5 ℓ on the positive strike side, both normal directions out to 3 ℓ."""
    def __init__(self, o):
        self.op = o
        self.weights, self.points, self.test = station_average(o.s, 2*ell, 2.5*ell)
        self.alternative = cell_average(o, 2*ell, 2.5*ell)
        x = bernstein_integrals(o.x, o.nx, 2., 2.5)
        y = bernstein_integrals(o.y, o.ny, 0., 3.)
        self.area = [2*np.einsum("ia,jb->ijab", r, s).ravel() for r, s in zip(y, x)]
        # A unit field and two slopes catch missing reflection and interchanged axes.
        assert abs(sum(self.area[0])-3*ell**2) < 1.e-14
        s = (np.arange(o.nx)[:, None]+.5*np.arange(3))*o.x.h/ell
        r = (np.arange(o.ny)[:, None]+.5*np.arange(3))*o.y.h/ell
        field = 1+s[None, :, None, :]+2*r[:, None, :, None]
        assert abs(self.area[0]@field.ravel()-3*ell**2*(1+2.25+2*1.5)) < 1.e-14
        for rule in (self.weights, self.alternative):
            assert abs(rule@o.s-2.25*ell) < 1.e-15

    def measures(self, d, travel):
        gain = d-self.op.base
        integrated = self.area[0]@gain
        check = self.area[1]@gain
        mean = self.weights@travel
        average = self.test@np.interp(self.points, self.op.s, travel.astype(float))
        assert abs(integrated-check) < 1.e-16 and abs(mean-average) < 1.e-16
        return dict(travel=mean, cell_travel=self.alternative@travel, gain=integrated,
                    gain_check=abs(integrated-check), travel_check=abs(mean-average))


def preparation(case, o):
    """Compare the common [-3,3]² window with the independently relaxed original box."""
    reference = Case(case.ramp_us, case.grid, shift=case.shift).plane()
    limit = 3*ell
    rows, cols = round(limit/o.y.h), round(limit/o.x.h)
    assert abs(rows*o.y.h-limit) < 1.e-14 and abs(cols*o.x.h-limit) < 1.e-14

    def window(op):
        core, relaxed = [x.reshape(op.shape)[:rows, :cols] for x in (op.core, op.base)]
        assert not relaxed[-1].any() and not relaxed[:, -1].any()
        assert np.count_nonzero(relaxed) == np.count_nonzero(op.base)
        # All nonzero gradients and jumps lie strictly inside this window.
        energy = 4*(op.surface0@op.base+.5*op.base@(op.L@op.base))
        direct = reconstruct(op, State.initial(op))["fracture"]
        assert abs(direct-energy) < 1.e-9
        return core, relaxed, State.initial(op).theta[:8*cols], energy, direct

    core, relaxed, age, energy, direct = window(o)
    base, d, theta, comparison, _ = window(reference)
    errors = dict(obstacle=peak(core-base), prepared=peak(relaxed-d),
                  stations=peak(o.s[:8*cols]-reference.s[:8*cols]),
                  clocks=peak(age-theta), end=abs(o.edge-reference.edge),
                  energy=abs(energy-comparison))
    assert max(errors[k] for k in ("obstacle", "prepared", "stations", "clocks", "end")) < 1.e-13
    assert errors["energy"] < 1.e-9
    return dict(edge=o.edge, phase_max=max(o.base), obstacle_max=max(o.core),
                increment=peak(o.base-o.core), area=4*o.w@(o.N@o.base),
                Gamma=direct, matrix_error=abs(direct-energy), **errors)
