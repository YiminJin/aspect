"""Continuous time, full two-traction compliance system, independent radial moments."""
from math import asinh, exp, log

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq

from problem import (compression, damping, direct, distance, duration, evolution, height,
                     mean_x, modulus, observation, radius, reference_speed, samples, weights, width)


def speed_at_age(resistance, age):
    """Invert signed A in physical velocity, separately from the numerical stage law."""
    v_star = 2*reference_speed*exp(-(.75+evolution*log(age*reference_speed/distance))/direct)

    def residual(v):
        return compression*direct*asinh(v/v_star)+damping*v-resistance

    limit = abs(resistance)/damping
    return brentq(residual, -limit, limit, xtol=1.e-20, rtol=1.e-14)


def quadratic(moments, stress, resistance):
    c, cross, spring = moments
    return .5*(c*stress**2-2*cross*stress*resistance+spring*resistance**2)


class Reference:
    """Integrate U, travel, differential aging and two work rates on a unit clock."""

    def __init__(self, parent, measure, path, tight=True):
        self.Y = parent["motion_m"]
        self.path = path
        x, w = leggauss(32 if tight else 12)
        self.bulk = 2*width/modulus * (w @ (1+2*width*x/radius)**-3)
        J = 1+width*x/radius
        k = J**weights[measure]
        kernels = np.array([J**-3, k/J**2, k*k/J])
        base = w*width*height*(1-x*x)**2/modulus
        shape = {"fixed": 0., "asymmetric": 1+x, "uniform": 1+mean_x}[path]
        self.initial = kernels @ base
        self.change = kernels @ (base*shape)
        tolerance = 2.e-12 if tight else 2.e-9
        initial = [parent["slip_m"]/distance, parent["travel_m"]/distance,
                   parent["age_s"], 0., 0.]
        solution = solve_ivp(self.derivative, (0., 1.), initial, method="DOP853",
                             rtol=tolerance, atol=tolerance*.01, dense_output=True,
                             max_step=1/16 if tight else 1/4)
        assert solution.success
        self.at = solution.sol

    def moments(self, s):
        return self.initial+.05*(3*s*s-2*s**3)*self.change

    def fields(self, s, values):
        c, cross, spring = self.moments(s)
        wall = self.bulk+c
        determinant = wall*spring-cross**2
        assert determinant > 0 and values[2] > 0
        slip = distance*values[0]
        stress = (spring*self.Y-cross*slip)/determinant
        f = (cross*self.Y-wall*slip)/determinant
        return stress, f, speed_at_age(f, values[2])

    def derivative(self, s, values):
        stress, f, speed = self.fields(s, values)
        travel = duration*abs(speed)/distance
        return (duration*speed/distance, travel, duration-values[2]*travel,
                duration*f*speed, .3*s*(1-s)*quadratic(self.change, stress, f))

    def sample(self, s):
        values = self.at(s)
        stress, f, speed = self.fields(s, values)
        moments = self.moments(s)
        ramp = .05*s*s*(3-2*s)
        c = width*ramp/(7*(1+ramp)) if self.path == "asymmetric" else 0.
        return observation(s, values[0]*distance, values[1]*distance, values[2],
                           speed, stress, f, .5*self.bulk*stress**2, quadratic(moments, stress, f),
                           values[3], values[4], moments[0], c)

    def history(self):
        return [self.sample(i/samples) for i in range(samples+1)]


def rotation_rate(row, x, path, epsilon=width/radius):
    """Nonsingular product rule. Also allow a fixed-state curvature limit."""
    s = row["t_s"]/duration
    ramp = .05*s*s*(3-2*s)
    derivative = .3*s*(1-s)/duration

    def moment(j):
        value, _ = quad(lambda z: z**j*(1-z*z)**2/(1+epsilon*z)**3, -1., 1.)
        return value

    total = moment(0)
    mean = moment(1)/total
    scale = {"fixed": 0., "uniform": 1+mean, "asymmetric": 1+x}[path]
    average = 0. if path == "fixed" else 1+mean
    growth = 1+ramp*average
    change = (scale-average)*derivative/growth
    return ((1-x*x)**2/(width*total*growth*(1+epsilon*x)**2)
            * ((1+ramp*scale)*row["V_m_s"]+row["U_m"]*change))


def negative_power(row, path):
    """Split the negative part at the exact interior sign change when present."""
    s = row["t_s"]/duration
    ramp = .05*s*s*(3-2*s)
    speed = row["V_m_s"]
    assert speed > 0
    if path != "asymmetric":
        return 0., -1.
    offset = row["U_m"]*(.3*s*(1-s)/duration)/(1+ramp*(1+mean_x))
    if offset == 0:
        return 0., -1.
    root = max(-1., (mean_x*offset-(1+ramp)*speed)/(ramp*speed+offset))
    x, w = negative_rule
    half = .5*(root+1)
    z = -1+half*(1+x)
    rates = rotation_rate(row, z, path)
    return row["f_Pa"]*width*half*(w @ (rates/(1+width*z/radius))), root


negative_rule = leggauss(16)
