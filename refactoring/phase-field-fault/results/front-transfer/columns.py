"""Local work pair for straight Cartesian columns, with SI data."""
from dataclasses import dataclass

import numpy as np

from reference import rule, check, Kf, strength, stress, speed

pressure = 70.e6
direct = .0137
damping = 4203173.4
star = 2*speed*np.exp(-.75/direct)


def resistance(V, age=1., b=.0156):
    scale = star*age**(-b/direct)
    f = pressure*direct*np.arcsinh(V/scale)+damping*V
    return f, pressure*direct/np.hypot(V,scale)+damping


def gauss(edges, order):
    points, weights = rule(order)
    length = np.diff(edges)[:,None]
    x = edges[:-1,None]+length*points
    return x.ravel(), (length*weights).ravel()


def grid(left, right, h, origin):
    # Translate the grid, leaving the physical interval fixed.
    knots = origin+h*np.arange(np.floor((left-origin)/h)+1,np.ceil((right-origin)/h))
    return np.r_[left,knots[(knots>left)&(knots<right)],right]


def paired_sum(values):
    # Pair equal weights on opposite sides first. No dead band at rest.
    half = values.shape[1]//2
    result = (values[:,:half]+values[:,-1:-half-1:-1]).sum(axis=1)
    if values.shape[1]%2:
        result += values[:,half]
    return result


@dataclass
class Columns:
    x: np.ndarray
    length: np.ndarray
    edges: np.ndarray
    y: np.ndarray
    width: np.ndarray

    @classmethod
    def build(cls, knots, order, height=.8):
        x,length = gauss(knots,order)
        # Fixed query intervals have the same measures as the line weights.
        # Anchor every known cell boundary. Summing weights across panels
        # can move a label on a knot to the other side of the discontinuity.
        offsets = np.r_[0.,np.cumsum(rule(order)[1][:-1])]
        starts = knots[:-1,None]+np.diff(knots)[:,None]*offsets
        edges = np.r_[starts.ravel(),knots[-1]]
        xi,w = rule(8)
        return cls(x,length,edges,height*xi,height*w)

    def integrate(self, q):
        return paired_sum(q*self.width)

    def adjoint(self, f):
        return np.broadcast_to(f[:,None],(len(f),len(self.width)))

    def at(self, x, values):
        index = np.searchsorted(self.edges[1:],x,side="left")
        assert np.all((x>=self.edges[0]) & (x<=self.edges[-1]))
        return values[index]

    def field(self, V):
        # Nonuniform transverse distribution with unit integral.
        shape = 1.+.6*(self.y/self.width.sum()-.5)
        return np.outer(V,shape/self.width.sum())

    def evaluate(self, q, age=1.):
        V = self.integrate(q)
        f,slope = resistance(V,age)
        returned = self.adjoint(f)
        dq = speed*np.cos(7*self.x[:,None]+5*self.y)
        line = self.length@(V*f)
        area = self.length[:,None]*self.width
        check(np.sum(area*returned*q),line)
        check(np.sum(area*returned*dq),self.length@(f*self.integrate(dq)))
        return V,f,line

    def phase(self, f, a, b, native=False):
        """Evaluate the raw intact row at native sites or over the query intervals."""
        if native:
            s = (self.x-a)/(b-a)
            weights = np.where((s>0)&(s<1),self.length*2*s*(1-s),0.)
        else:
            # Exact integrals of 2s(1-s) intersected with column intervals.
            s = np.minimum(1.,np.maximum(0.,(self.edges-a)/(b-a)))
            weights = (b-a)*np.diff(s*s*(1-2*s/3))
        if weights.sum()==0.:
            return np.nan,np.nan,np.nan
        mass = self.width.sum()*weights.sum()
        drive = weights@((stress-f)/strength)**2/weights.sum()
        mean = weights@f/weights.sum()
        variance = weights@(f-mean)**2/weights.sum()
        onset = mean+np.sqrt(strength**2-variance)
        return drive,onset,Kf*mass*(1-drive)


def age_trial(age, V, duration=.25):
    x = duration*np.abs(V)/speed
    return age*np.exp(-x)+duration*np.divide(-np.expm1(-x),x,out=np.ones_like(x),where=x!=0.)
