"""Fixed tubes and prescribed velocities. All physical input is in SI."""
from math import pi

import numpy as np
from scipy.special import ellipeinc

width = .01
amplitude = 1.e-5
shear = .23
omega = .2
cases = {"stream": (1., 0.), "walls": (0., shear), "combined": (1., shear)}


def dot(a, b):
    return np.sum(a*b, axis=-1)


def vector(x, y):
    return np.stack(np.broadcast_arrays(x, y), axis=-1)


class Tube:
    """Parameter u is the ellipse angle or straight distance divided by .1 m."""

    def __init__(self, shape):
        self.shape = shape
        self.a, self.b = (.12, .08) if shape == "ellipse" else (.1, .1)
        self.length = self.arc(2*pi)
        self.k = 20*pi/self.length

    def arc(self, u):
        if self.shape != "ellipse":
            return self.a*u
        e = 1-(self.b/self.a)**2
        return self.a*(ellipeinc(pi/2+u, e)-ellipeinc(pi/2, e))

    def frame(self, u):
        # No conjugation or absolute values, to allow complex differentiation.
        if self.shape == "flat":
            theta = .37+0*u
            m = vector(np.cos(theta), np.sin(theta))
            return self.a*u[..., None]*m, m, vector(m[..., 1], -m[..., 0]), self.a+0*u
        c, s = np.cos(u), np.sin(u)
        g = np.sqrt((self.a*s)**2+(self.b*c)**2)
        return (vector(self.a*c, self.b*s), vector(-self.a*s/g, self.b*c/g),
                vector(self.b*c/g, self.a*s/g), g)

    def curvature(self, u):
        if self.shape == "flat":
            return 0*u, 0*u
        a, b = self.a, self.b
        g = np.hypot(a*np.sin(u), b*np.cos(u))
        return -a*b/g**3, 3*a*b*(a*a-b*b)*np.sin(u)*np.cos(u)/g**6

    def points(self, u, z):
        X, _, n, _ = self.frame(u)
        return X+np.asarray(z)[..., None]*n

    def inverse(self, xy):
        if self.shape == "flat":
            _, m, n, _ = self.frame(np.array(0.))
            return dot(xy, m)/self.a, dot(xy, n)
        u = np.arctan2(xy[..., 1]/self.b, xy[..., 0]/self.a)
        for _ in range(6):
            X, m, n, g = self.frame(u)
            z = dot(xy-X, n)
            u += dot(xy-X, m)/(g*(1+self.a*self.b*z/g**3))
        X, m, n, _ = self.frame(u)
        z = dot(xy-X, n)
        assert np.max(abs(z)) < self.b**2/self.a
        assert np.max(abs(dot(xy-X, m))) < 1.e-14
        return u, z

    def velocity(self, u, z, case):
        X, m, n, _ = self.frame(u)
        x = X+np.asarray(z)[..., None]*n
        if case == "translation":
            return np.broadcast_to([.001, 0.], x.shape)
        if case == "rigid":
            return omega*vector(x[..., 1], -x[..., 0])
        if case == "axisymmetric":
            # Angular velocity used in 17A.
            xi = z/width
            return ((self.a+z)*(3.2+.4*xi+.3*xi**2))[..., None]*m
        scale, beta = cases[case]
        phase = self.k*self.arc(u)
        J = 1-self.curvature(u)[0]*z
        P = 1-(z/width)**2
        vm = beta*z-4*scale*amplitude*np.cos(phase)*P*z/width**2
        vn = scale*amplitude*self.k*np.sin(phase)*P**2/J
        return vm[..., None]*m+vn[..., None]*n

    def cartesian(self, xy, case):
        return self.velocity(*self.inverse(xy), case)

    def faces(self, u, w, case):
        m = self.frame(u)[1]
        curvature = self.curvature(u)[0]

        def face(z):
            return dot(m, self.velocity(u, np.asarray(z), case))/(1-curvature*z)

        return face(w)-face(-w)

    def normal_rate(self, u, z, case):
        """Analytic integrand for N, and the error of differentiating the integral."""
        curvature, slope = self.curvature(u)
        J = 1-curvature*z
        if case in ("translation", "rigid"):
            _, m, n, _ = self.frame(u)
            foot = self.velocity(u, np.asarray(0.), case)
            rotation = omega if case == "rigid" else 0.
            return (rotation-curvature*dot(m, foot))/J**2, 2*dot(n, foot)*slope*z/J**3
        if case == "axisymmetric":
            return 0*J, 0*J
        phase = self.k*self.arc(u)
        base = cases[case][0]*amplitude*self.k*(1-(z/width)**2)**2
        metric = base*np.sin(phase)*slope*z/J**4
        return base*self.k*np.cos(phase)/J**3+metric, 2*metric
