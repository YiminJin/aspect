"""Direct parcel map, continuous station clocks and integral references in SI."""
from math import pi

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate import quad


width = .01
k = 1/width
period = pi/2
length = 2*pi/k
modulus = 80.e9/3
height = 1.5
amplitude = .001
distance = 1.e-6
clocks = 16


def age0(s):
    return 2+.3*np.cos(k*s)+.2*np.sin(2*k*s)


def tilt(t):
    return .25*np.sin(2*pi*t/period)


def source_amplitude(t, strength):
    return strength*np.sin(pi*t/period)**2


def source_rate(t, strength):
    return strength*pi/period*np.sin(2*pi*t/period)


class Layer:
    """One straight period or a periodic tenth of the complete annulus."""

    def __init__(self, shape, order):
        x, weights = leggauss(order)
        self.xi = x
        self.z = width*x
        self.h = (1-x*x)**2
        self.H = height*self.h
        self.J = 1+self.z/.1 if shape == "circle" else np.ones_like(x)
        self.line = width*weights/self.J
        self.area = width*weights*self.J
        self.span = (10 if shape == "circle" else 1)*length


class Reference:
    """Sample current cuts from the inverse material map, with independent clocks."""

    def __init__(self, shape, sign, strength, order=32):
        self.layer = Layer(shape, order)
        self.sign = sign
        self.strength = strength
        self.K = self.layer.line @ self.layer.h
        self.total_h = self.layer.area @ self.layer.h

    def shear(self, s, t, layer=None):
        return self.samples(np.asarray(s)[..., None], t, self.layer if layer is None else layer)

    def samples(self, current_s, t, d):
        """Pull a physical sample back to its rock labels, including tilted lines."""
        S = current_s-tilt(t)*d.z
        return d.h*(self.sign*amplitude*d.J*d.xi*np.sin(k*S)+source_amplitude(t, self.strength))

    def cut(self, s, t):
        """M and E at the cut, then their two independent physical fluxes."""
        d = self.layer
        a = self.shear(s, t)
        energy = modulus*a*a/(2*d.H)
        vm = d.J*d.z*np.cos(2*pi*t/period)
        return (a @ d.line, energy @ d.area,
                (a*(vm/d.J)) @ d.line, (energy*(vm/d.J)) @ d.area)

    def totals(self, t):
        d = self.layer
        b = source_amplitude(t, self.strength)
        factor = d.span*modulus/(2*height)
        work = factor*self.total_h*b*b
        initial = factor*(d.area @ (d.h*(amplitude*d.J*d.xi)**2))/2
        return d.span*self.K*b, d.span*self.total_h*b, initial+work, work

    def travel(self, t):
        b = abs(source_amplitude(t, self.strength))
        return self.K*(b if t <= period/2 else 2*abs(self.strength)-b)

    def station(self, t, s):
        """Integrate the elapsed-time part of the age separately across reversal."""
        total = self.travel(t)
        integral, error = quad(lambda tau: np.exp((self.travel(tau)-total)/distance),
                               0., t, points=[period/2] if t > period/2 else [], epsabs=1.e-13)
        assert error < 1.e-10
        return self.K*source_amplitude(t, self.strength), total, age0(s)*np.exp(-total/distance)+integral

    def false_clock(self):
        """Analytic false travel and continuous wrong age at s=0, no source."""
        assert self.strength == 0

        def moment(g):
            d = self.layer
            return amplitude*((np.sin(g*d.xi)*d.h*d.xi*d.J) @ d.line)

        maximum = moment(.25)

        def travel(t):
            # Total variation of D(Gamma) on each turn of the excursion.
            current = moment(tilt(t))
            if t < period/4:
                return current
            if t < 3*period/4:
                return 2*maximum-current
            return 4*maximum+current

        total = 4*maximum
        integral, error = quad(lambda t: np.exp((travel(t)-total)/distance), 0., period,
                               points=[period/4, 3*period/4], epsabs=1.e-13)
        assert error < 1.e-10
        return total, age0(0.)*np.exp(-total/distance)+integral
